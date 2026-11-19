"""Turn z-stacks into 2D training batches that satisfy contract.check_batch.

Pipeline: (C, Z, Y, X) stack -> normalize per channel over the whole stack -> split into
z-slices (C, Y, X) -> sample a patch of plan.patch_size (foreground-oversampled) ->
augment -> stack plan.batch_size patches into x (B, C, Y, X) float32, y (B, Y, X) int64.

Conventions:
- Stacks in memory are numpy arrays (C, Z, Y, X); labels (Z, Y, X), or (Y, X) for a single
  2D ROI that applies to every slice.
- Label value IGNORE_INDEX marks unlabeled pixels (padding uses it too).
- On disk (section 7): <root>/imagesTr/<case>.tif and <root>/labelsTr/<case>.tif, one TIFF per
  Z-stack, plus <root>/dataset.json with the cavity of each case. <root> is an argument or the
  UNET_DATA_ROOT environment variable.
- Resampling to plan.target_spacing is not done yet: TODO(team) decide whether it lives here
  or in a separate preprocessing step.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import tifffile
import torch

from contract import (IGNORE_INDEX, IMAGE_DTYPE, IN_CHANNELS, LABEL_DTYPE, NUM_CLASSES, Plan,
                      check_batch)

logger = logging.getLogger(__name__)

FOREGROUND_OVERSAMPLE = 0.33      # nnU-Net: a third of patches are forced to contain foreground
GAMMA_RANGE = (0.7, 1.5)          # TODO(team): confirm the augmentations make sense biologically
NOISE_STD_MAX = 0.1
AUGMENT_PROB = 0.15               # chance for each intensity augmentation


@dataclass
class Slice2D:
    """One training sample: a single z-slice of a stack."""
    image: np.ndarray   # (C, Y, X) float32, already normalized
    label: np.ndarray   # (Y, X) int64, values in [0, NUM_CLASSES) or IGNORE_INDEX
    case_id: str
    z: int


# ---------------------------------------------------------------------------
# 1. Normalization (per channel, over the whole stack)
# ---------------------------------------------------------------------------

def normalize_stack(stack: np.ndarray, schemes: list[str], use_mask: list[bool]) -> np.ndarray:
    """Normalize each channel of a (C, Z, Y, X) stack independently.

    Statistics come from the whole stack, not per slice: near-empty slices at the top and
    bottom have a tiny std and would be blown up. With use_mask[c], only nonzero voxels
    are used for the statistics and zero voxels stay zero.
    """
    if stack.ndim != 4 or stack.shape[0] != len(schemes) or len(schemes) != len(use_mask):
        raise ValueError(f"stack {stack.shape} vs {len(schemes)} schemes / {len(use_mask)} masks")
    out = np.empty(stack.shape, dtype=np.float32)
    for c, (scheme, masked) in enumerate(zip(schemes, use_mask)):
        channel = stack[c].astype(np.float32)
        if scheme != "zscore":
            raise ValueError(f"unknown normalization scheme {scheme!r}")
        region = channel != 0 if masked else np.ones(channel.shape, bool)
        values = channel[region]
        mean = float(values.mean()) if values.size else 0.0
        std = float(values.std()) if values.size else 1.0
        out[c] = (channel - mean) / max(std, 1e-8)
        if masked:
            out[c][~region] = 0.0
    return out


# ---------------------------------------------------------------------------
# 2. Stack -> slices
# ---------------------------------------------------------------------------

def stack_to_slices(image: np.ndarray, label: np.ndarray, case_id: str) -> list[Slice2D]:
    """Split a normalized (C, Z, Y, X) stack and its label into one Slice2D per z.

    label is (Z, Y, X), or (Y, X) for a 2D ROI that is then used for every slice.
    """
    if image.ndim != 4 or image.shape[0] != IN_CHANNELS:
        raise ValueError(f"image must be ({IN_CHANNELS}, Z, Y, X), got {image.shape}")
    if label.ndim == 2:
        logger.warning("%s: 2D label, applying the same mask to all %d slices", case_id, image.shape[1])
        label = np.broadcast_to(label, image.shape[1:])
    if label.shape != image.shape[1:]:
        raise ValueError(f"label {label.shape} does not match image {image.shape}")
    return [Slice2D(np.ascontiguousarray(image[:, z], dtype=np.float32),
                    np.asarray(label[z], dtype=np.int64), case_id, z)
            for z in range(image.shape[1])]


def build_slices(cases: dict[str, tuple[np.ndarray, np.ndarray]], plan: Plan) -> list[Slice2D]:
    """Normalize every case and flatten all of them into one list of slices.

    cases: case_id -> (raw image (C, Z, Y, X), label (Z, Y, X) or (Y, X)).
    """
    slices = []
    for case_id, (image, label) in cases.items():
        norm = normalize_stack(image, plan.normalization_scheme, plan.use_mask_for_norm)
        slices.extend(stack_to_slices(norm, label, case_id))
    logger.info("%d cases -> %d slices", len(cases), len(slices))
    return slices


# ---------------------------------------------------------------------------
# 3. Patch sampling
# ---------------------------------------------------------------------------

def pad_to_size(image: np.ndarray, label: np.ndarray, size: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Pad (C, Y, X) / (Y, X) at the end of each axis up to at least size [Y, X].

    Image padding is 0 (the normalized mean), label padding is IGNORE_INDEX.
    """
    pad_y = max(size[0] - label.shape[0], 0)
    pad_x = max(size[1] - label.shape[1], 0)
    if pad_y == 0 and pad_x == 0:
        return image, label
    image = np.pad(image, ((0, 0), (0, pad_y), (0, pad_x)))
    label = np.pad(label, ((0, pad_y), (0, pad_x)), constant_values=IGNORE_INDEX)
    return image, label


def random_crop(image: np.ndarray, label: np.ndarray, patch_size: list[int],
                force_foreground: bool, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Cut a patch_size [Y, X] patch out of one slice.

    With force_foreground, the patch is centered (as far as the borders allow) on a random
    foreground pixel (label > 0). Slices without foreground fall back to a random crop.
    """
    image, label = pad_to_size(image, label, patch_size)
    max_y = label.shape[0] - patch_size[0]
    max_x = label.shape[1] - patch_size[1]
    fg = np.argwhere(label > 0) if force_foreground else np.empty((0, 2), int)
    if len(fg):
        cy, cx = fg[rng.integers(len(fg))]
        y0 = int(np.clip(cy - patch_size[0] // 2, 0, max_y))
        x0 = int(np.clip(cx - patch_size[1] // 2, 0, max_x))
    else:
        y0 = int(rng.integers(max_y + 1))
        x0 = int(rng.integers(max_x + 1))
    return (image[:, y0:y0 + patch_size[0], x0:x0 + patch_size[1]],
            label[y0:y0 + patch_size[0], x0:x0 + patch_size[1]])


# ---------------------------------------------------------------------------
# 4. Augmentation
# ---------------------------------------------------------------------------

def augment(image: np.ndarray, label: np.ndarray,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random flips and 90-degree rotations (image + label), then gamma and noise (image only).

    rot90 is only applied to square patches so the patch shape never changes.
    TODO(team): add scaling / elastic deformation once we agree they are realistic here.
    """
    if rng.random() < 0.5:
        image, label = image[:, :, ::-1], label[:, ::-1]
    if rng.random() < 0.5:
        image, label = image[:, ::-1, :], label[::-1, :]
    if label.shape[0] == label.shape[1]:
        k = int(rng.integers(4))
        image, label = np.rot90(image, k, axes=(1, 2)), np.rot90(label, k)
    image = np.array(image, dtype=np.float32)
    if rng.random() < AUGMENT_PROB:
        image = gamma_transform(image, float(rng.uniform(*GAMMA_RANGE)))
    if rng.random() < AUGMENT_PROB:
        image = image + rng.normal(0, rng.uniform(0, NOISE_STD_MAX), image.shape).astype(np.float32)
    return image, np.ascontiguousarray(label)


def gamma_transform(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma per channel on the [min, max] range, then restore the original range."""
    out = np.empty_like(image)
    for c in range(image.shape[0]):
        lo, hi = float(image[c].min()), float(image[c].max())
        scale = max(hi - lo, 1e-8)
        out[c] = ((image[c] - lo) / scale) ** gamma * scale + lo
    return out


# ---------------------------------------------------------------------------
# 5. Batches
# ---------------------------------------------------------------------------

def sample_batch(slices: list[Slice2D], plan: Plan, rng: np.random.Generator,
                 do_augment: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw plan.batch_size random patches. Returns x (B, C, Y, X), y (B, Y, X).

    At least one patch per batch (and FOREGROUND_OVERSAMPLE of them overall) is forced to
    contain foreground, as in nnU-Net.
    """
    n_fg = max(1, round(FOREGROUND_OVERSAMPLE * plan.batch_size))
    images, labels = [], []
    for i in range(plan.batch_size):
        s = slices[rng.integers(len(slices))]
        image, label = random_crop(s.image, s.label, plan.patch_size, i >= plan.batch_size - n_fg, rng)
        if do_augment:
            image, label = augment(image, label, rng)
        images.append(image)
        labels.append(label)
    x = torch.from_numpy(np.stack(images)).to(IMAGE_DTYPE)
    y = torch.from_numpy(np.stack(labels)).to(LABEL_DTYPE)
    check_batch(x, y)
    return x, y


def batch_iterator(slices: list[Slice2D], plan: Plan, seed: int,
                   do_augment: bool = True) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Endless stream of training batches; reproducible for a given seed."""
    if not slices:
        raise ValueError("no slices to sample from")
    rng = np.random.default_rng(seed)
    while True:
        yield sample_batch(slices, plan, rng, do_augment)


# ---------------------------------------------------------------------------
# 6. Cross-validation splits
# ---------------------------------------------------------------------------

def group_kfold_splits(case_groups: dict[str, str]) -> list[dict[str, list[str]]]:
    """One fold per group: validate on all cases of that group, train on the rest.

    case_groups: case_id -> group (e.g. the cavity a stack was imaged from), so stacks of
    the same cavity never end up on both sides of a split.
    """
    groups = sorted(set(case_groups.values()))
    if len(groups) < 2:
        raise ValueError("need at least 2 groups for cross-validation")
    return [{"train": sorted(c for c, g in case_groups.items() if g != group),
             "val": sorted(c for c, g in case_groups.items() if g == group)} for group in groups]


# ---------------------------------------------------------------------------
# 7. Loading the dataset from disk
# ---------------------------------------------------------------------------

def data_root(root: str | Path | None = None) -> Path:
    """The dataset folder: `root` if given, else the UNET_DATA_ROOT environment variable."""
    root = root or os.environ.get("UNET_DATA_ROOT")
    if not root:
        raise ValueError("no dataset folder: pass root or set UNET_DATA_ROOT")
    return Path(root)


def read_tiff(path: str | Path, target_axes: str) -> np.ndarray:
    """Read a TIFF and reorder its axes to target_axes, e.g. "CZYX" or "ZYX".

    The file's own axis labels (ImageJ hyperstack metadata) decide the order, so files saved
    as ZCYX (ImageJ's order) or CZYX both work. Missing C / Z axes are added with length 1.
    """
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        data, axes = series.asarray(), series.axes
    # tifffile calls a plain image sequence I or Q, and interleaved channels S
    axes = axes.replace("S", "C").replace("I", "Z").replace("Q", "Z")
    if len(set(axes)) != len(axes):
        raise ValueError(f"{path}: ambiguous axes {series.axes!r}")
    for extra in set(axes) - set(target_axes):
        if data.shape[axes.index(extra)] != 1:
            raise ValueError(f"{path}: unexpected axis {extra!r} in {series.axes!r}")
        data = data.squeeze(axes.index(extra))
        axes = axes.replace(extra, "")
    for missing in target_axes:
        if missing not in axes:
            data, axes = data[None], missing + axes
    return np.transpose(data, [axes.index(a) for a in target_axes])


def load_case(image_path: str | Path, label_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """One Z-stack: raw image (C, Z, Y, X) in its stored dtype, label (Z, Y, X) int64.

    The image is not normalized, so the same arrays can be used for intensity analysis.
    """
    image = read_tiff(image_path, "CZYX")
    label = read_tiff(label_path, "ZYX").astype(np.int64)
    if image.shape[0] != IN_CHANNELS:
        raise ValueError(f"{image_path}: {image.shape[0]} channels, contract expects {IN_CHANNELS}")
    if image.shape[1:] != label.shape:
        raise ValueError(f"image {image.shape} does not match label {label.shape} ({image_path})")
    bad = np.setdiff1d(np.unique(label), [*range(NUM_CLASSES), IGNORE_INDEX])
    if bad.size:
        raise ValueError(f"{label_path}: label values {bad.tolist()} outside 0..{NUM_CLASSES - 1}")
    return image, label


def load_dataset(root: str | Path | None = None, case_ids: list[str] | None = None
                 ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, str]]:
    """Load imagesTr/labelsTr. Returns (cases, groups).

    cases:  case_id -> (image (C, Z, Y, X), label (Z, Y, X)), ready for build_slices.
    groups: case_id -> cavity from dataset.json, for group_kfold_splits. Without that entry a
            case is its own group (and a warning is logged, since splits may then leak).
    case_ids limits loading to those cases, e.g. one fold's training cases.
    """
    root = data_root(root)
    meta_path = root / "dataset.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    names = sorted(p.stem for p in (root / "imagesTr").glob("*.tif"))
    if case_ids is not None:
        missing = set(case_ids) - set(names)
        if missing:
            raise ValueError(f"cases not in {root / 'imagesTr'}: {sorted(missing)}")
        names = [n for n in names if n in case_ids]
    if not names:
        raise ValueError(f"no .tif files in {root / 'imagesTr'}")

    cases, groups = {}, {}
    for name in names:
        label_path = root / "labelsTr" / f"{name}.tif"
        if not label_path.exists():
            raise ValueError(f"{name}: no label file {label_path}")
        cases[name] = load_case(root / "imagesTr" / f"{name}.tif", label_path)
        cavity = meta.get("cases", {}).get(name, {}).get("cavity")
        if cavity is None:
            logger.warning("%s: no cavity in dataset.json, using the case itself as its group", name)
        groups[name] = cavity or name
    logger.info("loaded %d cases from %s (%d groups)", len(cases), root, len(set(groups.values())))
    return cases, groups
