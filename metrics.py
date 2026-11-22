"""metrics.py: per-image Dice and IoU on the cavity class.

Design choices
--------------
* Computed per image on the cavity class (1) only; background is not scored.
* If prediction and truth are both empty, Dice = IoU = 1 (a correct "no cavity").
* Summaries are mean and SD (population SD, ddof = 0, over the values given, e.g. one
  value per fold for "mean +/- SD across folds").
"""
from __future__ import annotations

import numpy as np


def dice_iou(pred, truth) -> tuple[float, float]:
    """Dice and IoU of the cavity class. pred, truth: (H, W) arrays, nonzero = cavity."""
    p, t = np.asarray(pred) > 0, np.asarray(truth) > 0
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: pred {p.shape}, truth {t.shape}")
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    if tp + fp + fn == 0:
        return 1.0, 1.0
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def mean_sd(values) -> tuple[float, float]:
    """(mean, SD) of a list of numbers; SD = 0 for a single value."""
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        raise ValueError("no values")
    return float(v.mean()), float(v.std())
