"""losses.py: cross-entropy + soft Dice, with deep supervision.

Design choices (nnU-Net Methods, "Loss function" and "Deep supervision")
-------------------------------------------------------------------------
* Per output: L = CE + soft Dice. CE over both classes, no class weights, no ignore
  index (every target pixel is labeled).
* Soft Dice on the cavity class only, per sample then averaged over the batch,
  smoothing eps = 1e-5. This form is our choice (the nnU-Net paper does not fix it).
  Loss = 1 - Dice so a perfect prediction gives 0.
* Deep supervision: the target is downsampled to each output's resolution by nearest
  neighbour; output i gets weight proportional to 0.5**i (i = 0 at full resolution),
  normalised to sum to 1.
* Losses are computed in float32 even under AMP, for a stable softmax.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import contract as C


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor,
                   eps: float = C.DICE_SMOOTH) -> torch.Tensor:
    """1 - soft Dice of the cavity class, per sample, averaged over the batch.

    logits (B, 2, H, W) float; target (B, H, W) int64 in {0, 1}. Returns a scalar.
    """
    probs = torch.softmax(logits.float(), dim=1)[:, 1]          # (B, H, W)
    t = (target == 1).float()
    inter = (probs * t).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def ce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CE (both classes, unweighted) + soft Dice. logits (B, 2, H, W), target (B, H, W)."""
    return F.cross_entropy(logits.float(), target) + soft_dice_loss(logits, target)


def deep_supervision_weights(n: int) -> list[float]:
    """[1, 1/2, 1/4, ...] for n outputs, normalised to sum to 1."""
    w = [C.DS_WEIGHT_DECAY ** i for i in range(n)]
    s = sum(w)
    return [v / s for v in w]


def downsample_target(target: torch.Tensor, size) -> torch.Tensor:
    """Nearest-neighbour downsampling. target (B, H, W) int64 -> (B, h, w) int64."""
    if tuple(target.shape[-2:]) == tuple(size):
        return target
    return F.interpolate(target[:, None].float(), size=tuple(size),
                         mode="nearest")[:, 0].long()


def deep_supervision_loss(outputs, target: torch.Tensor) -> torch.Tensor:
    """Weighted sum of CE + Dice over outputs.

    outputs: list of logits (B, 2, H_i, W_i), full resolution first, or a single tensor.
    target: (B, H, W) int64 at full resolution. Returns a scalar.
    """
    if isinstance(outputs, torch.Tensor):
        return ce_dice_loss(outputs, target)
    weights = deep_supervision_weights(len(outputs))
    return sum(w * ce_dice_loss(o, downsample_target(target, o.shape[-2:]))
               for w, o in zip(weights, outputs))
