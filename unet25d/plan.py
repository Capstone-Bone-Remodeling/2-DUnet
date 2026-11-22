"""plan.py (step 2): fingerprint + splits + rules -> plan.json.

    python plan.py                      # uses $UNET_DATA_ROOT, writes plan.json

Commit plan.json so every team member trains on identical splits and settings.

Design choices (nnU-Net Methods, "Rule-based parameters")
----------------------------------------------------------
* Target spacing: if every stack has the same xy spacing, no resampling. Otherwise the
  median xy spacing, and data.py resamples xy only. z is never resampled.
* Patch size: the median image shape (full image), rounded up so it halves cleanly at
  every downsampling. Fits a V100 at 512 x 512, so no reduction.
* Topology: downsample (stride 2, both axes) until a further step would make the
  feature map smaller than 4 px. 512 -> 7 downsamplings, 8 stages, features
  32, 64, 128, 256, 512, 512, 512, 512. Strides are isotropic because xy spacing is.
* Batch size: at least 2, capped so one batch holds <= 5% of all training voxels.
* Splits: grouped by specimen (contract.SPECIMEN_OF), so no specimen is in two sets.
  The locked test set is contract.TEST_CASES. The rest is split into 5 folds by
  assigning specimens, largest first, to the fold with the fewest cases.
* Fingerprint over train/val cases only, so nothing about the test set enters the plan.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import random
from pathlib import Path
from collections import defaultdict

import numpy as np

import wiring as W

C = W.C


def plan_topology(median_hw) -> tuple[list[int], int]:
    """(patch_size [h, w], n_downsamplings) from the median image shape.

    n = number of halvings before a feature map would drop below MIN_FEATURE_MAP; the
    patch is padded up to a multiple of 2**n (iterated because padding can allow one
    more halving).
    """
    patch = [int(s) for s in median_hw]
    for _ in range(16):
        n = min(max(0, int(math.floor(math.log2(s / C.MIN_FEATURE_MAP)))) for s in patch)
        step = 2 ** n
        padded = [int(math.ceil(s / step) * step) for s in patch]
        if padded == patch:
            return patch, n
        patch = padded
    raise RuntimeError("patch size did not converge")


def features_and_strides(n_pool: int) -> tuple[list[int], list[int]]:
    """Features per stage (32 doubling, capped at 512) and strides [1, 2, 2, ...]."""
    n_stages = n_pool + 1
    feats = [min(C.BASE_FEATURES * C.FEATURE_MULTIPLIER ** i, C.MAX_FEATURES)
             for i in range(n_stages)]
    return feats, [1] + [C.DOWNSAMPLE_STRIDE] * n_pool


def batch_size_for(total_voxels: int, patch_voxels: int) -> int:
    """max(MIN_BATCH_SIZE, floor(MAX_BATCH_FRACTION * total_voxels / patch_voxels))."""
    return max(C.MIN_BATCH_SIZE, int(C.MAX_BATCH_FRACTION * total_voxels // patch_voxels))


def make_splits(cases: list[str], specimen_of: dict[str, str], test_cases: list[str],
                n_folds: int = C.N_FOLDS, seed: int = 0):
    """Test set plus specimen-grouped folds.

    Returns (train_val, test, folds) with folds = [{"train": [...], "val": [...]}, ...].
    Raises ValueError if a case has no specimen, a test case is unknown, a specimen is
    split between test and train/val, or there are fewer specimens than folds.
    """
    cases = sorted(cases)
    missing = [c for c in cases if c not in specimen_of]
    if missing:
        raise ValueError(f"contract.SPECIMEN_OF has no entry for {missing}")
    unknown = sorted(set(test_cases) - set(cases))
    if unknown:
        raise ValueError(f"contract.TEST_CASES not found in the data: {unknown}")
    test = sorted(test_cases)
    test_specimens = {specimen_of[c] for c in test}
    train_val = [c for c in cases if c not in set(test)]
    leaked = sorted(c for c in train_val if specimen_of[c] in test_specimens)
    if leaked:
        raise ValueError(f"specimens of the test set also appear in train/val: {leaked}")

    groups = defaultdict(list)
    for c in train_val:
        groups[specimen_of[c]].append(c)
    if len(groups) < n_folds:
        raise ValueError(f"{len(groups)} train/val specimens are too few for {n_folds} folds")
    specimens = sorted(groups)
    random.Random(seed).shuffle(specimens)
    specimens.sort(key=lambda s: -len(groups[s]))       # stable: shuffled order breaks ties
    fold_cases = [[] for _ in range(n_folds)]
    for s in specimens:
        i = min(range(n_folds), key=lambda f: (len(fold_cases[f]), f))
        fold_cases[i].extend(groups[s])
    folds = [{"train": sorted(set(train_val) - set(v)), "val": sorted(v)} for v in fold_cases]
    return train_val, test, folds


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default=None, help="defaults to $UNET_DATA_ROOT")
    ap.add_argument("--out", default="plan.json")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    root = Path(args.data_root) if args.data_root else W.data_root()

    cases = W.list_cases(root)
    if not cases:
        raise SystemExit(f"no cases under {root}/imagesTr and labelsTr; run prepare_slices.py")
    train_val, test, folds = make_splits(cases, C.require("SPECIMEN_OF"),
                                         C.require("TEST_CASES"), C.N_FOLDS, args.seed)

    spacings = {c: list(W.read_spacing(root / "imagesTr" / f"{c}.tif")) for c in cases}
    xy = np.array([spacings[c][1:] for c in cases])
    z = np.array([spacings[c][0] for c in cases])
    same_xy = bool(np.allclose(xy, xy[0], rtol=C.SPACING_RTOL, atol=0))
    same_z = bool(np.allclose(z, z[0], rtol=C.SPACING_RTOL, atol=0))
    target_xy = [float(v) for v in (xy[0] if same_xy else np.median(xy, axis=0))]
    if not same_z:
        print("WARNING: z spacing differs between stacks; k slices would span different "
              "depths. verify.py will fail until this is resolved.")

    fp = W.compute_fingerprint(root, train_val)
    hw = np.array([fp["shapes"][c][2:] for c in train_val], dtype=float)
    if not same_xy:
        hw = np.array([[n * s / t for n, s, t in zip(h, spacings[c][1:], target_xy)]
                       for h, c in zip(hw, train_val)])
    median_hw = [int(round(v)) for v in np.median(hw, axis=0)]
    patch, n_pool = plan_topology(median_hw)
    feats, strides = features_and_strides(n_pool)
    total_voxels = int(hw.prod(axis=1).sum())
    bs = batch_size_for(total_voxels, patch[0] * patch[1])

    plan = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "data_root": str(root),
        "seed": args.seed,
        "fold_seeds": [args.seed + f for f in range(C.N_FOLDS)],
        "n_dyes": C.N_DYES, "k_max": C.K_MAX, "k_choices": list(C.K_CHOICES),
        "num_classes": C.NUM_CLASSES,
        "spacings": spacings,
        "xy_spacing_identical": same_xy, "z_spacing_identical": same_z,
        "target_spacing_xy": target_xy,
        "resample_xy": not same_xy,
        "median_shape_hw": median_hw,
        "patch_size": patch,
        "n_downsamplings": n_pool,
        "features": feats,
        "strides": strides,
        "n_deep_supervision_outputs": max(1, len(feats) - C.DS_EXCLUDE_LOWEST),
        "batch_size": bs,
        "specimen_of": {c: C.SPECIMEN_OF[c] for c in cases},
        "cases": {"train_val": train_val, "test": test},
        "folds": folds,
        "fingerprint": fp,
    }
    with open(args.out, "w") as f:
        json.dump(plan, f, indent=2)
    print(f"{len(cases)} cases -> {len(train_val)} train/val in {C.N_FOLDS} folds, "
          f"{len(test)} test")
    print(f"median {median_hw} -> patch {patch}, {n_pool} downsamplings, features {feats}, "
          f"batch {bs}, resample_xy={not same_xy}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
