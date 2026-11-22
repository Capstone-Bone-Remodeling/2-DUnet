"""Unit tests for infer.py (repo root). Synthetic data only.

Run from the repo root:  pytest tests/
"""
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
    """Needs preprocessing.py in the repo root."""
    image, truth = _fake_cavity()
    image = image * 50.0 + 200.0  # raw-looking intensities
    label = predict_case(BrightnessNet(), image, [1.0, 1.0], _plan(), None)
    assert label.shape == truth.shape
    assert (label == truth).mean() > 0.95
