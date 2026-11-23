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


def roi_percentiles(slice_: np.ndarray, roi: np.ndarray, q=(50, 90, 95, 99)) -> list[dict]:
    """Per dye, intensity percentiles inside the ROI, to help choose thresholds.

    Returns C dicts {percentile: value}; empty dicts if the ROI is empty.
    """
    inside = roi > 0
    if not inside.any():
        return [{} for _ in range(slice_.shape[0])]
    return [{p: float(v) for p, v in zip(q, np.percentile(slice_[d][inside], q))}
            for d in range(slice_.shape[0])]
