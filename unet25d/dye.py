"""dye.py: classify each pixel of each dye channel as dye / not dye, inside the cavity ROI.

Thresholding, not learning: a pixel is dye in channel d if its raw intensity is strictly
above threshold[d] AND it lies inside the bone-cavity mask.

Shapes:
    slice_  (C, H, W) raw intensities of one slice (normally slice 0, the surface)
    roi     (H, W) cavity mask, nonzero = cavity
    output  (C, H, W) uint8, 1 = dye in that channel, 0 = not dye or outside the cavity

Design choices
--------------
* Raw (un-normalized) intensities, so one threshold per dye means the same in every
  image. A per-image z-score would move the threshold with each image's contrast.
* Only the slice the cavity mask describes (slice 0); deeper slices have no ROI.
* Channels are independent: a pixel can be dye in both channels.
"""
from __future__ import annotations

import numpy as np

import contract as C


def threshold_dyes(slice_: np.ndarray, thresholds, roi: np.ndarray) -> np.ndarray:
    """(C, H, W) raw slice, C thresholds, (H, W) ROI -> (C, H, W) uint8 dye masks."""
    slice_ = np.asarray(slice_)
    t = np.asarray(thresholds, dtype=np.float64)
    if slice_.ndim != 3 or slice_.shape[0] != C.N_DYES:
        raise ValueError(f"slice must be (C={C.N_DYES}, H, W), got {slice_.shape}")
    if t.shape != (C.N_DYES,):
        raise ValueError(f"need {C.N_DYES} thresholds, got {t.tolist()}")
    if roi.shape != slice_.shape[1:]:
        raise ValueError(f"ROI {roi.shape} does not match slice {slice_.shape[1:]}")
    return ((slice_ > t[:, None, None]) & (roi > 0)[None]).astype(C.LABEL_DTYPE)


def dye_stats(dye_masks: np.ndarray, roi: np.ndarray) -> list[dict]:
    """Per dye: cavity pixels, dye pixels and dye fraction of the cavity (0 if no cavity).

    dye_masks (C, H, W), roi (H, W) -> list of C dicts.
    """
    n_roi = int(np.count_nonzero(roi))
    out = []
    for d in range(dye_masks.shape[0]):
        n = int(np.count_nonzero(dye_masks[d]))
        out.append({"dye": d, "cavity_px": n_roi, "dye_px": n,
                    "dye_fraction_of_cavity": n / n_roi if n_roi else 0.0})
    return out


def _dice_iou(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Binary Dice and IoU; both empty -> (1, 1)."""
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    if tp + fp + fn == 0:
        return 1.0, 1.0
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def dye_scores(dye_masks: np.ndarray, dye_truth: np.ndarray, roi: np.ndarray) -> list[dict]:
    """Per dye, Dice and IoU of predicted vs true dye pixels, inside the ROI only.

    dye_masks, dye_truth (C, H, W) 0/1; roi (H, W). Returns C dicts {dye, dice, iou}.
    """
    inside = roi > 0
    out = []
    for d in range(dye_masks.shape[0]):
        dsc, iou = _dice_iou(dye_masks[d][inside] > 0, dye_truth[d][inside] > 0)
        out.append({"dye": d, "dice": dsc, "iou": iou})
    return out


def fit_threshold(values: list[np.ndarray], truths: list[np.ndarray],
                  max_candidates: int = 1024) -> tuple[float, float]:
    """Threshold t maximising mean Dice of (values > t) vs truth over images, for one dye.

    values, truths: one 1-D array per image (the pixels inside that image's ROI; truths
    are 0/1). Candidates are the observed intensities (or max_candidates quantiles of
    them) plus one value below the minimum. Returns (t, mean Dice at t).
    """
    if not values or len(values) != len(truths):
        raise ValueError("need one truth array per value array, at least one image")
    pooled = np.concatenate(values).astype(np.float64)
    cand = np.unique(pooled)
    if cand.size > max_candidates:
        cand = np.unique(np.quantile(pooled, np.linspace(0, 1, max_candidates)))
    cand = np.concatenate([[cand[0] - 1], cand])
    truths = [np.asarray(t) > 0 for t in truths]
    best_t, best = float(cand[0]), -1.0
    for t in cand:
        score = float(np.mean([_dice_iou(v > t, g)[0] for v, g in zip(values, truths)]))
        if score > best:
            best_t, best = float(t), score
    return best_t, best


def roi_percentiles(slice_: np.ndarray, roi: np.ndarray, q=(50, 90, 95, 99)) -> list[dict]:
    """Per dye, intensity percentiles inside the ROI, to help choose thresholds.

    Returns C dicts {percentile: value}; empty dicts if the ROI is empty.
    """
    inside = roi > 0
    if not inside.any():
        return [{} for _ in range(slice_.shape[0])]
    return [{p: float(v) for p, v in zip(q, np.percentile(slice_[d][inside], q))}
            for d in range(slice_.shape[0])]
