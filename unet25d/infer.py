"""infer.py: sliding-window prediction with Gaussian weighting and mirroring TTA.

Input is one prepared network input (k*C, H, W) float32 (already normalized and
stacked by data.prepare_input). Output is the softmax (2, H, W) float32; argmax gives
the (H, W) uint8 mask.

Design choices (nnU-Net Methods, "Inference")
----------------------------------------------
* Sliding window with half-patch overlap. With patch = whole image this is a single
  window, but the code stays general (images larger or smaller than the patch).
* Gaussian importance map, sigma = patch/8, centre-weighted, multiplied with the
  softmax of each window before aggregation (the spec's choice: softmax, not logits).
* Test-time augmentation: mirror along x, y and both; softmax averaged over the 4
  flips. Never along the slice or channel axis.
* Images smaller than the patch are zero-padded (0 = mean after z-scoring) and the
  prediction cropped back.
* Post-processing (nnU-Net Methods, "Postprocessing"): keep only the largest connected
  cavity component. evaluate.py applies it only if it improves cross-validation Dice.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

import contract as C


def gaussian_importance_map(patch_size, sigma_scale: float = C.GAUSSIAN_SIGMA_SCALE
                            ) -> torch.Tensor:
    """(h, w) float32 Gaussian, max 1 at the centre, sigma = sigma_scale * patch, all > 0."""
    axes = []
    for p in patch_size:
        c, s = (p - 1) / 2, max(p * sigma_scale, 1e-6)
        axes.append(torch.exp(-((torch.arange(p) - c) ** 2) / (2 * s ** 2)))
    g = axes[0][:, None] * axes[1][None, :]
    g = g / g.max()
    g[g == 0] = g[g > 0].min()            # nnU-Net: no zero weights
    return g.float()


def window_starts(size: int, patch: int, overlap: float = C.SW_OVERLAP) -> list[int]:
    """Start positions along one axis so windows cover [0, size) with at least the given
    overlap (nnU-Net compute_steps_for_sliding_window). size >= patch."""
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if size <= patch:
        return [0]
    n = math.ceil((size - patch) / (patch * (1 - overlap))) + 1
    step = (size - patch) / (n - 1)
    return [int(round(step * i)) for i in range(n)]


def _forward_softmax(model, x: torch.Tensor) -> torch.Tensor:
    """Softmax of the full-resolution output. x (B, k*C, h, w) -> (B, 2, h, w) float32."""
    out = model(x)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return torch.softmax(out.float(), dim=1)


@torch.no_grad()
def predict_probs(model: torch.nn.Module, image, patch_size, mirror: bool = True,
                  overlap: float = C.SW_OVERLAP, device=None) -> np.ndarray:
    """Softmax probabilities for one image.

    image: (k*C, H, W) float32 array or tensor. patch_size: (h, w).
    Returns (2, H, W) float32 numpy array summing to 1 over axis 0.
    """
    device = torch.device(device) if device else next(model.parameters()).device
    x = torch.as_tensor(np.asarray(image) if not isinstance(image, torch.Tensor) else image)
    if x.ndim != 3:
        raise ValueError(f"image must be (k*C, H, W), got {tuple(x.shape)}")
    x = x.float().to(device)
    H, W = x.shape[-2:]
    ph, pw = patch_size
    pad_h, pad_w = max(ph - H, 0), max(pw - W, 0)
    pads = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
    x = torch.nn.functional.pad(x, pads)
    Hp, Wp = x.shape[-2:]

    was_training = model.training
    model.eval()
    gauss = gaussian_importance_map(patch_size).to(device)
    acc = torch.zeros((C.NUM_CLASSES, Hp, Wp), device=device)
    weight = torch.zeros((Hp, Wp), device=device)
    flips = C.TTA_MIRROR_AXES if mirror else ((),)
    amp = device.type == "cuda"
    for y0 in window_starts(Hp, ph, overlap):
        for x0 in window_starts(Wp, pw, overlap):
            win = x[None, :, y0:y0 + ph, x0:x0 + pw]
            probs = torch.zeros((1, C.NUM_CLASSES, ph, pw), device=device)
            with torch.autocast(device.type, dtype=C.AMP_DTYPE, enabled=amp):
                for dims in flips:
                    xin = torch.flip(win, dims) if dims else win
                    p = _forward_softmax(model, xin)
                    probs += torch.flip(p, dims) if dims else p
            probs = probs[0] / len(flips)
            acc[:, y0:y0 + ph, x0:x0 + pw] += probs * gauss
            weight[y0:y0 + ph, x0:x0 + pw] += gauss
    model.train(was_training)
    out = acc / weight
    out = out[:, pads[2]:pads[2] + H, pads[0]:pads[0] + W]
    return out.cpu().numpy().astype(np.float32)


def probs_to_mask(probs: np.ndarray) -> np.ndarray:
    """Argmax over classes. probs (2, H, W) -> mask (H, W) uint8 in {0, 1}."""
    return np.argmax(probs, axis=0).astype(C.LABEL_DTYPE)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected cavity component. mask (H, W) -> (H, W) uint8."""
    lab, n = ndimage.label(mask > 0, structure=np.ones((3, 3), int))
    if n <= 1:
        return (mask > 0).astype(C.LABEL_DTYPE)
    sizes = ndimage.sum_labels(np.ones_like(lab), lab, index=range(1, n + 1))
    return (lab == 1 + int(np.argmax(sizes))).astype(C.LABEL_DTYPE)
