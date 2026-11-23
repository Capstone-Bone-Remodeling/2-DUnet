"""dye_threshold.py (step 6): dye / not-dye per pixel and per dye, inside the cavity ROI.

    # help choose thresholds: intensity percentiles inside the cavity, per dye
    python dye_threshold.py --inspect

    # ROI = ground-truth cavity labels (labelsTr)
    python dye_threshold.py --thresholds 1200 800

    # ROI = the U-Net's predicted cavity masks (from evaluate.py --save-masks)
    python dye_threshold.py --thresholds 1200 800 --roi-dir eval/k5/test/masks --out eval/dye_test

Thresholds are raw intensities, one per dye in channel order (dye 0, dye 1); a pixel is
dye if its value is strictly above the threshold and inside the cavity. Uses slice 0.

Writes <out>/masks/volNNN.tif ((C, H, W) uint8, 1 = dye) and <out>/dye_summary.csv
(one row per image and dye: cavity pixels, dye pixels, dye fraction of the cavity).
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
    ap.add_argument("--roi-dir", default=None,
                    help="cavity masks (H, W) named volNNN.tif; default <root>/labelsTr")
    ap.add_argument("--out", default="eval/dye")
    ap.add_argument("--inspect", action="store_true",
                    help="print per-dye intensity percentiles inside the cavity and stop")
    args = ap.parse_args()
    root = Path(args.data_root) if args.data_root else W.data_root()
    roi_dir = Path(args.roi_dir) if args.roi_dir else root / "labelsTr"
    if not args.inspect and args.thresholds is None:
        raise SystemExit("give --thresholds (or run --inspect first to choose them)")

    cases = sorted(p.stem for p in roi_dir.glob("*.tif")
                   if (root / "imagesTr" / p.name).exists())
    if not cases:
        raise SystemExit(f"no ROI masks in {roi_dir} with a matching image in {root}/imagesTr")

    out = Path(args.out)
    rows = []
    for case in cases:
        image, _, _ = W.load_case(root, case)
        slice_ = image[C.SURFACE_INDEX]                     # (C, H, W) raw
        roi = W.read_tiff(roi_dir / f"{case}.tif")
        if args.inspect:
            pct = W.roi_percentiles(slice_, roi)
            print(f"{case}: cavity {int(np.count_nonzero(roi))} px; "
                  + "; ".join(f"dye {d} " + " ".join(f"p{q}={v:.0f}" for q, v in p.items())
                              for d, p in enumerate(pct)))
            continue
        masks = W.threshold_dyes(slice_, args.thresholds, roi)
        import tifffile
        (out / "masks").mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(out / "masks" / f"{case}.tif", masks)
        for s in W.dye_stats(masks, roi):
            rows.append({"case": case, **s, "threshold": args.thresholds[s["dye"]]})
            print(f"{case} dye {s['dye']}: {s['dye_px']} / {s['cavity_px']} cavity px "
                  f"({s['dye_fraction_of_cavity']:.1%})")
    if rows:
        with open(out / "dye_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["case", "dye", "threshold", "cavity_px", "dye_px",
                                   "dye_fraction_of_cavity"])
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out / 'dye_summary.csv'} and {len(cases)} masks")


if __name__ == "__main__":
    main()
