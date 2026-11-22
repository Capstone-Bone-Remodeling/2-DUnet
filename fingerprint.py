"""Dataset fingerprint: measure the raw z-stacks so rule_based.create_plan can plan from them.

Pipeline position:
    raw z-stacks -> fingerprint.py -> rule_based.py -> plan.json -> data.py, train.py, ...

Input format matches data.build_slices:
    cases:    case_id -> (raw image (C, Z, Y, X), label (Z, Y, X) or (Y, X))
    spacings: case_id -> [z, y, x] pixel size in µm
Spacing is a separate dict so the cases format used by data.py does not have to change.

Intensity statistics are computed on RAW intensities (before normalization), using only
labeled cavity pixels: label > 0, so background (0) and IGNORE_INDEX (-1) are excluded.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

import numpy as np

from contract import IN_CHANNELS, ChannelIntensityStats, DatasetFingerprint

logger = logging.getLogger(__name__)

MAX_SAMPLES_PER_CASE = 100_000   # foreground pixels sampled per stack and channel (saves memory)


# ---------------------------------------------------------------------------
# 1. Checking one case
# ---------------------------------------------------------------------------

def check_case(case_id: str, image: np.ndarray, label: np.ndarray,
               spacing: list[float]) -> np.ndarray:
    """Check one stack and return its label as (Z, Y, X).

    A (Y, X) label is a 2D ROI applied to every slice, as in data.stack_to_slices.
    """
    if image.ndim != 4 or image.shape[0] != IN_CHANNELS:
        raise ValueError(f"{case_id}: image must be ({IN_CHANNELS}, Z, Y, X), got {image.shape}")
    if label.ndim == 2:
        label = np.broadcast_to(label, image.shape[1:])
    if label.shape != image.shape[1:]:
        raise ValueError(f"{case_id}: label {label.shape} does not match image {image.shape}")
    if len(spacing) != 3 or any(s <= 0 for s in spacing):
        raise ValueError(f"{case_id}: spacing must be 3 positive values [z, y, x], got {spacing}")
    return label


# ---------------------------------------------------------------------------
# 2. Intensities
# ---------------------------------------------------------------------------

def sample_foreground_values(image: np.ndarray, label: np.ndarray, rng: np.random.Generator,
                             max_samples: int = MAX_SAMPLES_PER_CASE) -> list[np.ndarray]:
    """Raw intensities of foreground pixels (label > 0), one array per channel.

    The same pixels are sampled for every channel. Returns empty arrays if the
    stack has no foreground.
    """
    foreground = np.flatnonzero(label > 0)
    if foreground.size > max_samples:
        foreground = rng.choice(foreground, size=max_samples, replace=False)
    return [image[c].reshape(-1)[foreground].astype(np.float64) for c in range(image.shape[0])]


def compute_intensity_stats(values: np.ndarray) -> ChannelIntensityStats:
    """Mean, std, median and 0.5 / 99.5 percentiles of one channel's foreground values."""
    if values.size == 0:
        raise ValueError("no foreground values to compute statistics from")
    return ChannelIntensityStats(
        mean=float(values.mean()),
        std=float(values.std()),
        median=float(np.median(values)),
        percentile_00_5=float(np.percentile(values, 0.5)),
        percentile_99_5=float(np.percentile(values, 99.5)),
    )


# ---------------------------------------------------------------------------
# 3. Top level
# ---------------------------------------------------------------------------

def compute_fingerprint(cases: dict[str, tuple[np.ndarray, np.ndarray]],
                        spacings: dict[str, list[float]], seed: int = 0) -> DatasetFingerprint:
    """Measure every stack and return the DatasetFingerprint for rule_based.create_plan.

    Stacks are processed in sorted case_id order so the result does not depend on
    dictionary order. Stacks without foreground still count for shapes and spacings.
    """
    if not cases:
        raise ValueError("no cases given")
    missing = sorted(set(cases) - set(spacings))
    if missing:
        raise ValueError(f"no spacing given for: {missing}")

    rng = np.random.default_rng(seed)
    shapes, spacing_list = [], []
    samples: list[list[np.ndarray]] = [[] for _ in range(IN_CHANNELS)]

    for case_id in sorted(cases):
        image, label = cases[case_id]
        spacing = [float(s) for s in spacings[case_id]]
        label = check_case(case_id, image, label, spacing)
        shapes.append([int(n) for n in image.shape[1:]])
        spacing_list.append(spacing)
        values = sample_foreground_values(image, label, rng)
        if values[0].size == 0:
            logger.warning("%s: no foreground pixels, skipped for intensity statistics", case_id)
        for c in range(IN_CHANNELS):
            samples[c].append(values[c])

    stats = []
    for c in range(IN_CHANNELS):
        all_values = np.concatenate(samples[c])
        if all_values.size == 0:
            raise ValueError("no foreground pixels in any stack; check the labels")
        stats.append(compute_intensity_stats(all_values))

    fingerprint = DatasetFingerprint(
        num_stacks=len(shapes),
        shapes=shapes,
        spacings=spacing_list,
        foreground_intensity_stats=stats,
    )
    logger.info("fingerprint of %d stacks computed", fingerprint.num_stacks)
    return fingerprint


# ---------------------------------------------------------------------------
# 4. Saving and loading
# ---------------------------------------------------------------------------

def save_fingerprint(fingerprint: DatasetFingerprint, path) -> None:
    with open(path, "w") as f:
        json.dump(asdict(fingerprint), f, indent=2)


def load_fingerprint(path) -> DatasetFingerprint:
    with open(path) as f:
        data = json.load(f)
    data["foreground_intensity_stats"] = [
        ChannelIntensityStats(**s) for s in data["foreground_intensity_stats"]
    ]
    return DatasetFingerprint(**data)
