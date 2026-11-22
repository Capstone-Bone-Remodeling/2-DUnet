"""fingerprint.py: dataset statistics that plan.py turns into rule-based parameters.

nnU-Net Methods, "Dataset fingerprint": image shapes, voxel spacings and intensity
statistics. We add the cavity pixel fraction (to see the class balance).

Design choices
--------------
* Intensity statistics are per dye over every voxel of every prepared slice, not only
  foreground voxels as nnU-Net does for CT: here they are descriptive only, because
  normalization is a per-image z-score (nnU-Net's scheme for non-CT data) and does not
  use dataset-wide statistics.
* Statistics are on raw (un-normalized) intensities.
* Spacings are kept per stack, so verify.py can check they are identical.
"""
from __future__ import annotations

import json
from collections.abc import Iterable

import numpy as np

import contract as C

PERCENTILES = (0.5, 99.5)


def compute_fingerprint(cases: Iterable[tuple[str, np.ndarray, np.ndarray, tuple]]) -> dict:
    """Fingerprint of prepared stacks.

    cases: iterable of (case_id, image (K_MAX, C, H, W) float32, label (H, W) uint8,
    spacing (z, y, x) µm); it is consumed once, so a generator keeps memory low.

    Returns a JSON-serialisable dict:
        intensity: list (one per dye) of {mean, sd, p0_5, p99_5}
        spacings: {case: [z, y, x]}, shapes: {case: [K, C, H, W]}
        cavity_fraction: {case: float}, cavity_fraction_overall: float
    """
    per_dye = [[] for _ in range(C.N_DYES)]
    spacings, shapes, frac = {}, {}, {}
    fg = total = 0
    for case, image, label, spacing in cases:
        if image.ndim != 4 or image.shape[1] != C.N_DYES:
            raise ValueError(f"{case}: image must be (K, C={C.N_DYES}, H, W), got {image.shape}")
        if label.shape != image.shape[2:]:
            raise ValueError(f"{case}: label {label.shape} vs image {image.shape}")
        for d in range(C.N_DYES):
            per_dye[d].append(image[:, d].ravel())
        spacings[case] = [float(s) for s in spacing]
        shapes[case] = [int(n) for n in image.shape]
        n_fg = int(np.count_nonzero(label))
        frac[case] = n_fg / label.size
        fg, total = fg + n_fg, total + label.size
    if not shapes:
        raise ValueError("no cases given")
    intensity = []
    for vals in per_dye:
        v = np.concatenate(vals).astype(np.float64)
        lo, hi = np.percentile(v, PERCENTILES)
        intensity.append({"mean": float(v.mean()), "sd": float(v.std()),
                          "p0_5": float(lo), "p99_5": float(hi)})
    return {"n_cases": len(shapes), "intensity": intensity, "spacings": spacings,
            "shapes": shapes, "cavity_fraction": frac,
            "cavity_fraction_overall": fg / total}


def save_fingerprint(fp: dict, path) -> None:
    """Write the fingerprint dict as JSON."""
    with open(path, "w") as f:
        json.dump(fp, f, indent=2)


def load_fingerprint(path) -> dict:
    """Read a fingerprint written by save_fingerprint."""
    with open(path) as f:
        return json.load(f)
