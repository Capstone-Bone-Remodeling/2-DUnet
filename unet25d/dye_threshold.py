"""dye_threshold.py (step 6): dye / not-dye per pixel and per dye, inside the cavity ROI.

    # help choose thresholds: intensity percentiles inside the cavity, per dye
    python dye_threshold.py --inspect

    # fit one threshold per dye to the dye ground truth (dyeTr/), then apply it
    python dye_threshold.py --fit

    # apply given thresholds; ROI = true cavity masks (labelsTr)
    python dye_threshold.py --thresholds 12 9

    # ROI = the U-Net's predicted cavity masks (from evaluate.py --save-masks)
    python dye_threshold.py --thresholds 12 9 --roi-dir eval/k5/val/masks --out eval/dye_val

Thresholds are raw intensities, one per dye in channel order (dye1, dye2); a pixel is dye
if its value is strictly above the threshold and inside the cavity. Uses slice 0.

If dye ground truth exists (<root>/dyeTr/<case>.tif, (C, H, W) 0/1, written by
prepare_split_dyes.py, or --gt-dir), Dice and IoU against it are reported inside the ROI.
--fit picks, per dye, the threshold with the best mean Dice over all images. It is fitted
and scored on the same images, so that Dice is optimistic.

Writes <out>/masks/volNNN.tif ((C, H, W) uint8, 1 = dye) and <out>/dye_summary.csv
(one row per image and dye: threshold, cavity pixels, dye pixels, dye fraction of the
cavity, and Dice/IoU if ground truth exists).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import wiring as W

C = W.C


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default=None, help="defaults to $UNET_DATA_ROOT")
    ap.add_argument("--thresholds", type=float, nargs=C.N_DYES, metavar="T",
                    help=f"{C.N_DYES} raw-intensity thresholds, one per dye")
    ap.add_argument("--fit", action="store_true",
                    help="choose thresholds that best match the dye ground truth")
    ap.add_argument("--roi-dir", default=None,
                    help="cavity masks (H, W) named <case>.tif; default <root>/labelsTr")
    ap.add_argument("--gt-dir", default=None,
                    help="dye ground truth (C, H, W); default <root>/dyeTr if it exists")
    ap.add_argument("--out", default="eval/dye")
    ap.add_argument("--inspect", action="store_true",
                    help="print per-dye intensity percentiles inside the cavity and stop")
    args = ap.parse_args()
    root = Path(args.data_root) if args.data_root else W.data_root()
    roi_dir = Path(args.roi_dir) if args.roi_dir else root / "labelsTr"
    gt_dir = Path(args.gt_dir) if args.gt_dir else root / "dyeTr"
    if not gt_dir.exists():
        if args.gt_dir or args.fit:
            raise SystemExit(f"no dye ground truth folder {gt_dir}")
        gt_dir = None
    if not (args.inspect or args.fit) and args.thresholds is None:
        raise SystemExit("give --thresholds or --fit (or run --inspect first)")

    cases = sorted(p.stem for p in roi_dir.glob("*.tif")
                   if (root / "imagesTr" / p.name).exists())
    if not cases:
        raise SystemExit(f"no ROI masks in {roi_dir} with a matching image in {root}/imagesTr")

    loaded = []      # (case, raw slice (C, H, W), roi (H, W), truth (C, H, W) or None)
    for case in cases:
        image, _, _ = W.load_case(root, case)
        truth = None
        if gt_dir is not None and (gt_dir / f"{case}.tif").exists():
            truth = W.read_tiff(gt_dir / f"{case}.tif")
        loaded.append((case, image[C.SURFACE_INDEX], W.read_tiff(roi_dir / f"{case}.tif"), truth))

    if args.inspect:
        for case, slice_, roi, truth in loaded:
            pct = W.roi_percentiles(slice_, roi)
            gt = ""
            if truth is not None and roi.any():
                gt = "; true dye fraction " + ", ".join(
                    f"dye {d} {truth[d][roi > 0].mean():.1%}" for d in range(C.N_DYES))
            print(f"{case}: cavity {int(np.count_nonzero(roi))} px; "
                  + "; ".join(f"dye {d} " + " ".join(f"p{q}={v:.0f}" for q, v in p.items())
                              for d, p in enumerate(pct)) + gt)
        return

    thresholds = args.thresholds
    if args.fit:
        usable = [(s, r, t) for _, s, r, t in loaded if t is not None and r.any()]
        if not usable:
            raise SystemExit("no image has both dye ground truth and a non-empty ROI")
        thresholds = []
        for d in range(C.N_DYES):
            t, score = W.fit_threshold([s[d][r > 0] for s, r, _ in usable],
                                       [g[d][r > 0] for _, r, g in usable])
            thresholds.append(t)
            print(f"dye {d}: best threshold {t:g} (mean Dice {score:.3f} over "
                  f"{len(usable)} images, fitted on the same images)")

    import tifffile
    (Path(args.out) / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for case, slice_, roi, truth in loaded:
        masks = W.threshold_dyes(slice_, thresholds, roi)
        tifffile.imwrite(Path(args.out) / "masks" / f"{case}.tif", masks)
        scores = W.dye_scores(masks, truth, roi) if truth is not None else None
        for s in W.dye_stats(masks, roi):
            row = {"case": case, **s, "threshold": thresholds[s["dye"]]}
            if scores:
                row.update(dice=scores[s["dye"]]["dice"], iou=scores[s["dye"]]["iou"])
            rows.append(row)
            print(f"{case} dye {s['dye']}: {s['dye_px']} / {s['cavity_px']} cavity px "
                  f"({s['dye_fraction_of_cavity']:.1%})"
                  + (f", Dice {row['dice']:.3f} IoU {row['iou']:.3f}" if scores else ""))
    fields = ["case", "dye", "threshold", "cavity_px", "dye_px", "dye_fraction_of_cavity"]
    if any("dice" in r for r in rows):
        fields += ["dice", "iou"]
    with open(Path(args.out) / "dye_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {Path(args.out) / 'dye_summary.csv'} and {len(cases)} masks")


if __name__ == "__main__":
    main()
