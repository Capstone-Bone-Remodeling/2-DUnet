"""2D sliding-window inference for the cavity-segmentation U-Net.

Pipeline for one case:
    preprocess (resample + normalize) -> sliding window with Gaussian importance
    weighting -> optional mirroring TTA -> softmax average -> resize back to the
    original grid -> argmax.

Conventions:
    * Image: (C, H, W) float32. Channel 0 = Dye 1 (day 0), channel 1 = Dye 2 (day 2).
    * Spacing: [y, x] in micrometers.
    * Output label map: (H, W) uint8 at the ORIGINAL image grid (0 = background, 1 = cavity).
    * Network input (B, C, H, W); network output logits (B, num_classes, H, W),
      optionally a list/tuple of outputs when deep supervision is on.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# TODO(team): confirm overlap / sigma / mirror axes once the 2D contract is agreed.
DEFAULT_OVERLAP: float = 0.5                 # nnU-Net default: 50% overlap
GAUSSIAN_SIGMA_SCALE: float = 1.0 / 8.0      # nnU-Net default: sigma = patch / 8
# Flip dims are in (B, C, H, W) indexing. () = no flip.
# TODO(team): confirm that flipping along both axes is biologically sensible.
DEFAULT_MIRROR_AXES: tuple[tuple[int, ...], ...] = ((), (2,), (3,), (2, 3))


def gaussian_importance_map(patch_size: Sequence[int],
                            sigma_scale: float = GAUSSIAN_SIGMA_SCALE) -> torch.Tensor:
    """Build a Gaussian weight map that emphasizes the center of a patch.

    Args:
        patch_size: [H, W] of the network patch, in pixels.
        sigma_scale: Sigma as a fraction of the patch size on each axis.

    Returns:
        (H, W) float32 tensor with max 1.0 and strictly positive values.
    """
    h, w = int(patch_size[0]), int(patch_size[1])

    def _g(n: int) -> torch.Tensor:
        coords = torch.arange(n, dtype=torch.float32) - (n - 1) / 2.0
        sigma = max(n * sigma_scale, 1e-3)
        return torch.exp(-0.5 * (coords / sigma) ** 2)

    weights = torch.outer(_g(h), _g(w))
    weights = weights / weights.max()
    # Avoid zeros so every pixel gets a nonzero total weight.
    return weights.clamp(min=1e-4)


def _window_starts(length: int, patch: int, step: int) -> list[int]:
    """Start offsets along one axis so windows cover [0, length) incl. the last edge.

    Args:
        length: Axis length in pixels (must be >= patch).
        patch: Patch length in pixels.
        step: Stride between window starts, in pixels (>= 1).
    """
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, step))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def _forward_probs(model: torch.nn.Module, x: torch.Tensor,
                   mirror_axes: Sequence[tuple[int, ...]]) -> torch.Tensor:
    """Softmax probabilities for a batch of patches, averaged over mirroring TTA.

    Args:
        model: Network returning logits (B, K, H, W), or a list/tuple whose first
            element is the full-resolution logits (deep supervision).
        x: (B, C, H, W) float32 patch batch.
        mirror_axes: Flip-dim tuples to average over; () means no flip.

    Returns:
        (B, K, H, W) float32 probabilities.
    """
    total: Optional[torch.Tensor] = None
    for axes in mirror_axes:
        x_in = torch.flip(x, axes) if axes else x
        out = model(x_in)
        if isinstance(out, (list, tuple)):  # TODO(team): confirm [0] is full resolution.
            out = out[0]
        probs = torch.softmax(out.float(), dim=1)
        if axes:
            probs = torch.flip(probs, axes)
        total = probs if total is None else total + probs
    assert total is not None, "mirror_axes must contain at least one entry"
    return total / len(mirror_axes)


@torch.no_grad()
def sliding_window_probs(model: torch.nn.Module, image: torch.Tensor,
                         patch_size: Sequence[int],
                         overlap: float = DEFAULT_OVERLAP,
                         mirror_axes: Sequence[tuple[int, ...]] = DEFAULT_MIRROR_AXES,
                         batch_size: int = 1) -> torch.Tensor:
    """Predict class probabilities for a full image with Gaussian-weighted windows.

    Args:
        model: Network in eval mode, on the same device as ``image``.
        image: (C, H, W) float32, already preprocessed (target spacing, normalized).
        patch_size: [H, W] network patch size in pixels.
        overlap: Fraction of each patch shared with its neighbor, in [0, 1).
        mirror_axes: Mirroring TTA flip dims (B, C, H, W indexing); use ((),) to disable.
        batch_size: Number of windows per forward pass.

    Returns:
        (K, H, W) float32 probabilities summing to 1 over K at each pixel.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if image.ndim != 3:
        raise ValueError(f"image must be (C, H, W), got shape {tuple(image.shape)}")

    ph, pw = int(patch_size[0]), int(patch_size[1])
    _, h, w = image.shape

    # Pad bottom/right with zeros (the mean after z-score) if smaller than one patch.
    pad_h, pad_w = max(0, ph - h), max(0, pw - w)
    padded = F.pad(image, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else image
    _, hp, wp = padded.shape

    step_h = max(1, int(round(ph * (1.0 - overlap))))
    step_w = max(1, int(round(pw * (1.0 - overlap))))
    coords = [(y, x) for y in _window_starts(hp, ph, step_h)
              for x in _window_starts(wp, pw, step_w)]

    importance = gaussian_importance_map((ph, pw)).to(image.device)
    prob_sum: Optional[torch.Tensor] = None
    weight_sum = torch.zeros((hp, wp), dtype=torch.float32, device=image.device)

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = torch.stack([padded[:, y:y + ph, x:x + pw] for y, x in chunk])
        probs = _forward_probs(model, batch, mirror_axes)  # (b, K, ph, pw)
        if prob_sum is None:
            prob_sum = torch.zeros((probs.shape[1], hp, wp),
                                   dtype=torch.float32, device=image.device)
        for (y, x), p in zip(chunk, probs):
            prob_sum[:, y:y + ph, x:x + pw] += p * importance
            weight_sum[y:y + ph, x:x + pw] += importance

    assert prob_sum is not None
    out = prob_sum / weight_sum
    return out[:, :h, :w]


def predict_case(model: torch.nn.Module, image: np.ndarray, spacing: Sequence[float],
                 plan: Any, fingerprint: Any,
                 preprocess_fn: Optional[Callable[..., tuple[np.ndarray, Any]]] = None,
                 device: Optional[torch.device] = None,
                 overlap: float = DEFAULT_OVERLAP,
                 mirror_axes: Sequence[tuple[int, ...]] = DEFAULT_MIRROR_AXES,
                 batch_size: int = 1) -> np.ndarray:
    """Segment one case and return a label map on the ORIGINAL image grid.

    Args:
        model: Trained network. Put into eval mode here.
        image: (C, H, W) float32 RAW image. Channel 0 = Dye 1, channel 1 = Dye 2.
        spacing: [y, x] pixel size in micrometers.
        plan: Plan (CLAUDE.md 4.2). Only ``plan.patch_size`` ([H, W]) is read here;
            ``plan.target_spacing`` is used by preprocessing.
        fingerprint: DatasetFingerprint, forwarded to preprocessing.
        preprocess_fn: ``preprocess_case``-compatible callable
            (image, spacing, plan, fingerprint) -> (image, None). Defaults to
            ``src.preprocessing.preprocess_case``.
            TODO(team): confirm the 2D signature with the preprocessing owner.
        device: Torch device. Defaults to the model's device.
        overlap: Window overlap fraction.
        mirror_axes: Mirroring TTA flip dims; ((),) disables TTA.
        batch_size: Windows per forward pass (TODO(team): tune to GPU VRAM).

    Returns:
        (H, W) uint8 label map at the original resolution (0 = background, 1 = cavity).
        Note: the raw dye image is NOT modified; ratio analysis must use it separately.
    """
    if image.ndim != 3:
        raise ValueError(f"image must be (C, H, W), got shape {image.shape}")
    if len(spacing) != 2:
        raise ValueError(f"spacing must be [y, x], got {list(spacing)}")

    if preprocess_fn is None:
        from src.preprocessing import preprocess_case as preprocess_fn  # type: ignore

    if device is None:
        device = next(model.parameters()).device if any(True for _ in model.parameters()) \
            else torch.device("cpu")
    model.eval()

    original_hw = tuple(image.shape[1:])
    processed, _ = preprocess_fn(image, list(spacing), plan, fingerprint)
    # TODO(team): assumes preprocessing does NOT crop to a non-zero bounding box (or
    # that the crop is undone). If it crops, output must be pasted back into the
    # original frame; that needs the crop bbox from the preprocessing owner.

    x = torch.from_numpy(np.ascontiguousarray(processed, dtype=np.float32)).to(device)
    probs = sliding_window_probs(model, x, plan.patch_size, overlap=overlap,
                                 mirror_axes=mirror_axes, batch_size=batch_size)

    if tuple(probs.shape[1:]) != original_hw:
        logger.info("Resizing probabilities %s -> %s", tuple(probs.shape[1:]), original_hw)
        probs = F.interpolate(probs[None], size=original_hw, mode="bilinear",
                              align_corners=False)[0]

    label = torch.argmax(probs, dim=0).to(torch.uint8)
    return label.cpu().numpy()

if __name__ == "__main__":
    model = torch.nn.Conv2d(2, 2, kernel_size=3, padding=1).eval()
    image = torch.randn(2, 300, 410)
    probs = sliding_window_probs(model, image, patch_size=(128, 128))
    print("output shape:", tuple(probs.shape))
    print("sums to 1:", torch.allclose(probs.sum(0), torch.ones(300, 410)))

#test_infer copy and pasted here:
test_infer

"""Unit tests for infer.py (repo root). Synthetic data only; no other modules needed."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from infer import (  # noqa: E402
    gaussian_importance_map,
    predict_case,
    sliding_window_probs,
)


class BrightnessNet(torch.nn.Module):
    """Stub network: class 1 wherever channel 0 is > 0 (logits are +/- 10)."""

    def __init__(self, deep_supervision: bool = False) -> None:
        super().__init__()
        self.deep_supervision = deep_supervision
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        signal = x[:, :1] * 10.0
        logits = torch.cat([-signal, signal], dim=1)  # (B, 2, H, W)
        if self.deep_supervision:
            return [logits, logits[:, :, ::2, ::2]]
        return logits


def _fake_cavity(h: int = 70, w: int = 90) -> tuple[np.ndarray, np.ndarray]:
    """2-channel image with a bright square cavity; returns (image, truth)."""
    image = -np.ones((2, h, w), dtype=np.float32)
    truth = np.zeros((h, w), dtype=np.uint8)
    image[:, 20:50, 30:70] = 1.0
    truth[20:50, 30:70] = 1
    return image, truth


def _identity_preprocess(image, spacing, plan, fingerprint, label=None):
    return image.astype(np.float32), None


def _plan(patch=(32, 32)):
    return SimpleNamespace(patch_size=list(patch), target_spacing=[1.0, 1.0])


def test_gaussian_map_shape_and_peak():
    g = gaussian_importance_map((32, 48))
    assert g.shape == (32, 48)
    assert g.max() == pytest.approx(1.0)
    assert g[16, 24] > g[0, 0]
    assert (g > 0).all()


def test_sliding_window_probs_sum_to_one_and_cover_image():
    image, _ = _fake_cavity()
    probs = sliding_window_probs(BrightnessNet(), torch.from_numpy(image), (32, 32))
    assert probs.shape == (2, 70, 90)
    assert torch.allclose(probs.sum(dim=0), torch.ones(70, 90), atol=1e-5)
    assert torch.isfinite(probs).all()


def test_image_smaller_than_patch_is_padded_and_cropped():
    image = np.ones((2, 10, 12), dtype=np.float32)
    probs = sliding_window_probs(BrightnessNet(), torch.from_numpy(image), (32, 32))
    assert probs.shape == (2, 10, 12)


def test_predict_case_recovers_cavity():
    image, truth = _fake_cavity()
    label = predict_case(BrightnessNet(), image, [1.0, 1.0], _plan(), None,
                         preprocess_fn=_identity_preprocess)
    assert label.dtype == np.uint8
    assert label.shape == truth.shape
    assert set(np.unique(label)) <= {0, 1}
    dice = 2 * (label & truth).sum() / (label.sum() + truth.sum())
    assert dice > 0.99


def test_deep_supervision_output_is_handled():
    image, truth = _fake_cavity()
    label = predict_case(BrightnessNet(deep_supervision=True), image, [1.0, 1.0],
                         _plan(), None, preprocess_fn=_identity_preprocess)
    assert (label == truth).mean() > 0.99


def test_mirroring_tta_matches_no_tta_for_symmetric_net():
    image, _ = _fake_cavity()
    x = torch.from_numpy(image)
    a = sliding_window_probs(BrightnessNet(), x, (32, 32), mirror_axes=((),))
    b = sliding_window_probs(BrightnessNet(), x, (32, 32))
    assert torch.allclose(a, b, atol=1e-5)


def test_resizes_back_to_original_grid_when_preprocessing_resamples():
    image, truth = _fake_cavity()

    def downsample(img, spacing, plan, fp, label=None):
        return img[:, ::2, ::2].copy(), None  # pretend target spacing is 2x coarser

    label = predict_case(BrightnessNet(), image, [1.0, 1.0], _plan(), None,
                         preprocess_fn=downsample)
    assert label.shape == truth.shape  # original grid, not the resampled grid


def test_invalid_inputs_raise():
    image, _ = _fake_cavity()
    with pytest.raises(ValueError):
        sliding_window_probs(BrightnessNet(), torch.from_numpy(image), (32, 32), overlap=1.0)
    with pytest.raises(ValueError):
        predict_case(BrightnessNet(), image[0], [1.0, 1.0], _plan(), None,
                     preprocess_fn=_identity_preprocess)
    with pytest.raises(ValueError):
        predict_case(BrightnessNet(), image, [1.0, 1.0, 1.0], _plan(), None,
                     preprocess_fn=_identity_preprocess)


def test_default_preprocess_normalizes_and_predicts():
    image, truth = _fake_cavity()
    image = image * 50.0 + 200.0  # raw-looking intensities
    label = predict_case(BrightnessNet(), image, [1.0, 1.0], _plan(), None)
    assert label.shape == truth.shape
    assert (label == truth).mean() > 0.95
