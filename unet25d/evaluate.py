"""evaluate.py (step 5): score validation (cross-validation) or test images.

    # cross-validation: each fold's best.pt on that fold's validation images
    python evaluate.py --plan plan.json --k 5 --split val --save-masks

    # locked test set, run once at the end: ensemble of the 5 fold models
    python evaluate.py --plan plan.json --k 5 --split test --save-masks --save-probs

Writes eval/k<k>/<split>/per_case.csv, summary.json, and optionally masks/volNNN.tif
((H, W) uint8 {0, 1}) and probs/volNNN.npy (cavity softmax, (H, W) float32).

Design choices (nnU-Net Methods, "Inference", "Postprocessing", "Ensembling")
-----------------------------------------------------------------------------
* Prediction: sliding window + mirroring TTA (infer.py) at the plan's target spacing;
  softmax resampled back to the original grid (linear) before argmax if xy was resampled.
* Post-processing: largest-component suppression is scored on every CV image. It is
  adopted (summary.json "postprocessing": true) only if it raises mean CV Dice; the
  test run reads that decision from the val summary.
* Metrics: per-image Dice and IoU on the cavity class, both-empty = 1. CV is reported
  as mean +/- SD across folds of the per-fold mean; test as mean +/- SD across images.
* Test-set ensemble: softmax averaged over the fold models (nnU-Net's 5-fold ensemble).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import wiring as W

C = W.C


def load_model(plan, k, path, dev):
    """Fold model without deep supervision, weights from a train.py checkpoint."""
    model = W.build_model(plan, k, deep_supervision=False)
    ck = torch.load(path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    return model.to(dev).eval()


def predict_case(models, plan, case, k, tta=True):
    """Averaged softmax over models at the original grid.

    Returns probs (2, H, W) float32 and the original label (H, W) uint8.
    """
    image, _, label = W.load_case_for_plan(plan, case)
    x = W.prepare_input(image, k)
    probs = sum(W.predict_probs(m, x, plan, mirror=tta) for m in models) / len(models)
    if probs.shape[-2:] != label.shape:
        probs = W.resample_probs_xy(probs, label.shape)
    return probs.astype(np.float32), label


def score(probs, label):
    """Dice/IoU without and with largest-component suppression, plus both masks."""
    mask = W.probs_to_mask(probs)
    mask_pp = W.keep_largest_component(mask)
    d, i = W.dice_iou(mask, label)
    dp, ip = W.dice_iou(mask_pp, label)
    return {"dice": d, "iou": i, "dice_pp": dp, "iou_pp": ip}, mask, mask_pp


def write_outputs(out: Path, case, mask, probs, save_masks, save_probs):
    if save_masks:
        import tifffile
        (out / "masks").mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(out / "masks" / f"{case}.tif", mask.astype(C.LABEL_DTYPE))
    if save_probs:
        (out / "probs").mkdir(parents=True, exist_ok=True)
        np.save(out / "probs" / f"{case}.npy", probs[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", default="plan.json")
    ap.add_argument("--k", type=int, default=C.K_MAX, choices=range(1, C.K_MAX + 1))
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(C.N_FOLDS)))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--ckpt", default="best.pt", help="checkpoint file name in each fold dir")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--save-masks", action="store_true")
    ap.add_argument("--save-probs", action="store_true")
    args = ap.parse_args()

    plan = json.load(open(args.plan))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out) / f"k{args.k}" / args.split
    out.mkdir(parents=True, exist_ok=True)
    ckpts = {f: Path(args.runs) / f"k{args.k}" / f"fold{f}" / args.ckpt for f in args.folds}
    missing = [str(p) for p in ckpts.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")

    rows, results = [], []   # results: (case, mask, mask_pp, probs) for writing outputs
    if args.split == "val":
        for f, path in ckpts.items():
            model = load_model(plan, args.k, path, dev)
            for case in plan["folds"][f]["val"]:
                probs, label = predict_case([model], plan, case, args.k, not args.no_tta)
                s, mask, mask_pp = score(probs, label)
                rows.append({"fold": f, "case": case, **s})
                results.append((case, mask, mask_pp, probs))
                print(f"fold {f} {case}: Dice {s['dice']:.4f} IoU {s['iou']:.4f} "
                      f"(largest component: Dice {s['dice_pp']:.4f})")
        use_pp = float(np.mean([r["dice_pp"] for r in rows])) > float(
            np.mean([r["dice"] for r in rows]))
    else:
        models = [load_model(plan, args.k, p, dev) for p in ckpts.values()]
        val_summary = Path(args.out) / f"k{args.k}" / "val" / "summary.json"
        if val_summary.exists():
            use_pp = json.load(open(val_summary))["postprocessing"]
        else:
            use_pp = False
            print(f"WARNING: {val_summary} not found; post-processing off. "
                  "Run --split val first.")
        for case in plan["cases"]["test"]:
            probs, label = predict_case(models, plan, case, args.k, not args.no_tta)
            s, mask, mask_pp = score(probs, label)
            rows.append({"fold": "ensemble", "case": case, **s})
            results.append((case, mask, mask_pp, probs))
            print(f"{case}: Dice {s['dice']:.4f} IoU {s['iou']:.4f}")

    for case, mask, mask_pp, probs in results:
        write_outputs(out, case, mask_pp if use_pp else mask, probs,
                      args.save_masks, args.save_probs)

    key_d, key_i = ("dice_pp", "iou_pp") if use_pp else ("dice", "iou")
    for r in rows:
        r["dice_final"], r["iou_final"] = r[key_d], r[key_i]
    with open(out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["fold", "case", "dice", "iou", "dice_pp", "iou_pp",
                               "dice_final", "iou_final"])
        w.writeheader()
        w.writerows({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in rows)

    summary = {"split": args.split, "k": args.k, "n_cases": len(rows),
               "checkpoints": [str(p) for p in ckpts.values()], "tta": not args.no_tta,
               "postprocessing": bool(use_pp),
               "mean_dice_no_pp": float(np.mean([r["dice"] for r in rows])),
               "mean_dice_pp": float(np.mean([r["dice_pp"] for r in rows]))}
    if args.split == "val":
        per_fold = {}
        for f in args.folds:
            fr = [r for r in rows if r["fold"] == f]
            per_fold[f] = {"dice": float(np.mean([r["dice_final"] for r in fr])),
                           "iou": float(np.mean([r["iou_final"] for r in fr]))}
        summary["per_fold"] = per_fold
        dm, ds = W.mean_sd(v["dice"] for v in per_fold.values())
        im, is_ = W.mean_sd(v["iou"] for v in per_fold.values())
        summary["across_folds"] = {"dice_mean": dm, "dice_sd": ds, "iou_mean": im, "iou_sd": is_}
    else:
        dm, ds = W.mean_sd(r["dice_final"] for r in rows)
        im, is_ = W.mean_sd(r["iou_final"] for r in rows)
        summary["across_images"] = {"dice_mean": dm, "dice_sd": ds, "iou_mean": im, "iou_sd": is_}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
