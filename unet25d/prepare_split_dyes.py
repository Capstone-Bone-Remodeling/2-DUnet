"""prepare_split_dyes.py (step 1 for this lab's data): one file per dye -> imagesTr/labelsTr.

    export UNET_DATA_ROOT=/projects/HaaseLab/capstone/capstone_data/unet25d_prepared
    python prepare_split_dyes.py --src /projects/HaaseLab/capstone/capstone_data/dataset \
                                 --z-spacing-unknown

Reads (from --src, never written to)
    imagesTr/<STACK>_dye1_0000.tif, <STACK>_dye2_0000.tif   (Z, H, W), one dye each; the
                                                             ImageJ ROI saved in the file
                                                             outlines the bone cavity
    labelsTr/<STACK>_dye1.tif, <STACK>_dye2.tif             (Z, H, W) 0/1 dye ground truth
Writes (to $UNET_DATA_ROOT)
    imagesTr/<STACK>.tif   (K_MAX, 2, H, W) float32 raw intensities, slice 0 = surface
    labelsTr/<STACK>.tif   (H, W) uint8 cavity mask, rasterised from the ROI
    dyeTr/<STACK>.tif      (2, H, W) uint8 dye ground truth of slice 0 (for dye_threshold.py)

<STACK> is e.g. BC08_D0 (bone BC08, day 0). Channel 0 = dye1, channel 1 = dye2.

Design choices
--------------
* Surface: contract.SURFACE_RULE. "first" (this lab) keeps slice 0 as acquired;
  "brighter" flips image and dye labels together if the bottom end is brighter.
* Cavity mask: the ROI from the dye1 file. The dye2 file's ROI must match it.
* Spacing: xy from the TIFF resolution tags; z from metadata, else contract.Z_SPACING_UM,
  else 1.0 as an explicit placeholder with --z-spacing-unknown.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

import wiring as W

C = W.C
IMAGE_RE = re.compile(r"^(?P<stack>.+)_dye(?P<dye>[12])_0000\.tif$")
Z_PLACEHOLDER = 1.0


def group_files(src: Path) -> dict[str, dict[int, Path]]:
    """{stack: {1: dye1 image path, 2: dye2 image path}} from src/imagesTr.

    Raises ValueError if a stack lacks one of the two dyes.
    """
    groups: dict[str, dict[int, Path]] = {}
    for p in sorted((src / "imagesTr").glob("*.tif")):
        m = IMAGE_RE.match(p.name)
        if m:
            groups.setdefault(m["stack"], {})[int(m["dye"])] = p
    incomplete = {s: sorted(d) for s, d in groups.items() if sorted(d) != [1, 2]}
    if incomplete:
        raise ValueError(f"stacks missing a dye file (have dyes): {incomplete}")
    return groups


def orient(volumes: list[np.ndarray]) -> tuple[list[np.ndarray], bool]:
    """Apply contract.SURFACE_RULE to the dye volumes [(Z, H, W), ...] together."""
    if C.SURFACE_RULE == "first":
        return volumes, False
    n = max(1, min(C.K_MAX, volumes[0].shape[0] // 2))
    top = np.mean([v[:n].mean() for v in volumes])
    bottom = np.mean([v[-n:].mean() for v in volumes])
    return ([v[::-1] for v in volumes], True) if bottom > top else (volumes, False)


def build_case(images: list[np.ndarray], labels: list[np.ndarray], roi: dict):
    """Assemble one stack.

    images, labels: [dye1, dye2], each (Z, H, W). roi: decoded ImageJ ROI.
    Returns image (K_MAX, 2, H, W) float32, cavity (H, W) uint8, dye_gt (2, H, W) uint8,
    flipped (bool).
    """
    shapes = {v.shape for v in images + labels}
    if len(shapes) != 1:
        raise ValueError(f"dye images and labels differ in shape: {sorted(shapes)}")
    Z, H, Wd = images[0].shape
    if Z < C.K_MAX:
        raise ValueError(f"stack has {Z} slices, need at least {C.K_MAX}")
    images_o, flipped = orient(images)
    labels_o = [v[::-1] for v in labels] if flipped else labels
    image = np.stack([v[:C.K_MAX] for v in images_o], axis=1).astype(C.IMAGE_DTYPE)
    cavity = W.roi_to_mask(roi, (H, Wd))
    dye_gt = np.stack([(v[C.SURFACE_INDEX] > 0) for v in labels_o]).astype(C.LABEL_DTYPE)
    return image, cavity, dye_gt, flipped


def same_roi(a: dict, b: dict) -> bool:
    keys = ("type", "top", "left", "bottom", "right")
    return all(a[k] == b[k] for k in keys) and np.array_equal(a["x"], b["x"]) \
        and np.array_equal(a["y"], b["y"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="folder holding imagesTr/ and labelsTr/ as delivered")
    ap.add_argument("--data-root", default=None, help="output; defaults to $UNET_DATA_ROOT")
    ap.add_argument("--z-spacing-unknown", action="store_true",
                    help=f"record z spacing {Z_PLACEHOLDER} as a placeholder when the TIFFs "
                         "and contract.Z_SPACING_UM give none")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    src = Path(args.src)
    root = Path(args.data_root) if args.data_root else W.data_root()
    if root.resolve() == src.resolve():
        raise SystemExit("output root must differ from --src; the source files are never modified")
    z_default = Z_PLACEHOLDER if args.z_spacing_unknown else None

    import tifffile
    for stack, paths in group_files(src).items():
        if (root / "imagesTr" / f"{stack}.tif").exists() and not args.overwrite:
            print(f"{stack}: exists, skipped (use --overwrite)")
            continue
        images = [W.read_tiff(paths[d]) for d in (1, 2)]
        label_paths = [src / "labelsTr" / f"{stack}_dye{d}.tif" for d in (1, 2)]
        missing = [str(p) for p in label_paths if not p.exists()]
        if missing:
            raise SystemExit(f"{stack}: missing dye labels {missing}")
        labels = [W.read_tiff(p) for p in label_paths]
        rois = [W.read_imagej_roi(paths[d]) for d in (1, 2)]
        if rois[0] is None:
            raise SystemExit(f"{stack}: no ImageJ ROI saved in {paths[1].name}")
        if rois[1] is not None and not same_roi(rois[0], rois[1]):
            print(f"{stack}: WARNING dye1 and dye2 ROIs differ; using the dye1 ROI")
        spacing = W.read_spacing(paths[1], z_default=z_default)
        sp2 = W.read_spacing(paths[2], z_default=z_default)
        if not np.allclose(spacing, sp2, rtol=C.SPACING_RTOL, atol=0):
            raise SystemExit(f"{stack}: dye1 spacing {spacing} != dye2 spacing {sp2}")

        image, cavity, dye_gt, flipped = build_case(images, labels, rois[0])
        W.write_prepared(root, stack, image, cavity, spacing)
        (root / "dyeTr").mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(root / "dyeTr" / f"{stack}.tif", dye_gt)
        inside = cavity > 0
        dye_frac = [f"{dye_gt[d][inside].mean():.1%}" if inside.any() else "n/a" for d in (0, 1)]
        print(f"{stack}: {images[0].shape[0]} slices{' (flipped)' if flipped else ''} -> "
              f"{image.shape}; ROI {rois[0]['type']} ({len(rois[0]['x'])} vertices), "
              f"cavity {cavity.mean():.1%} of image; dye in cavity {dye_frac}; "
              f"spacing (z, y, x) {tuple(round(s, 4) for s in spacing)} um"
              + (" [z placeholder]" if spacing[0] == z_default and C.Z_SPACING_UM is None else ""))


if __name__ == "__main__":
    main()
