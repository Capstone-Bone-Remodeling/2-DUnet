"""prepare_slices.py (step 1): raw stacks -> top K_MAX slices + labels, surface at index 0.

    python prepare_slices.py --inspect          # print one raw file's shape and metadata
    python prepare_slices.py                    # write imagesTr/ and labelsTr/

Reads   $UNET_DATA_ROOT/raw/volNNN.tif          full stacks, axis order contract.RAW_AXIS_ORDER
        $UNET_DATA_ROOT/raw_labels/volNNN.tif   (H, W) mask of the surface slice, nonzero = cavity
Writes  $UNET_DATA_ROOT/imagesTr/volNNN.tif     (K_MAX, C, H, W) float32, index 0 = surface
        $UNET_DATA_ROOT/labelsTr/volNNN.tif     (H, W) uint8 in {0, 1}

Design choices
--------------
* Orientation: signal attenuates with depth, so the brighter end of the stack is the
  surface. We compare the mean of the first and last K_MAX slices (all dyes) and flip z
  if the last end is brighter. verify.py then checks that mean intensity falls with
  slice index.
* No resampling, no cropping and no normalization here: the prepared files keep raw
  intensities and the original grid; spacing is copied into the TIFF metadata.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import wiring as W

C = W.C


def to_zcyx(arr: np.ndarray, axis_order: str) -> np.ndarray:
    """Transpose a raw stack from axis_order (a permutation of 'ZCYX') to (Z, C, Y, X)."""
    order = axis_order.upper()
    if sorted(order) != sorted("ZCYX") or arr.ndim != 4:
        raise ValueError(f"axis order {axis_order!r} must be a permutation of 'ZCYX' and match "
                         f"a 4D array; array has shape {arr.shape}")
    return np.transpose(arr, [order.index(a) for a in "ZCYX"])


def surface_first(stack: np.ndarray, n: int = C.K_MAX) -> tuple[np.ndarray, bool]:
    """Put the surface at index 0. stack (Z, C, Y, X) -> (stack, flipped).

    contract.SURFACE_RULE "first": slice 0 is already the surface, never flip.
    "brighter": flip z if the last n slices are brighter than the first n.
    """
    if C.SURFACE_RULE == "first":
        return stack, False
    n = max(1, min(n, stack.shape[0] // 2))
    top = float(stack[:n].mean(dtype=np.float64))
    bottom = float(stack[-n:].mean(dtype=np.float64))
    if bottom > top:
        return stack[::-1], True
    return stack, False


def top_slices(stack: np.ndarray, k_max: int = C.K_MAX) -> np.ndarray:
    """First k_max slices as float32 (K_MAX, C, Y, X). Fails if the stack is too shallow."""
    if stack.shape[0] < k_max:
        raise ValueError(f"stack has {stack.shape[0]} slices, need at least {k_max}")
    if stack.shape[1] != C.N_DYES:
        raise ValueError(f"stack has {stack.shape[1]} dyes, contract says {C.N_DYES}")
    return np.ascontiguousarray(stack[:k_max]).astype(C.IMAGE_DTYPE)


def binarize_label(label: np.ndarray) -> np.ndarray:
    """(H, W) mask, nonzero = cavity -> uint8 {0, 1}."""
    label = np.squeeze(label)
    if label.ndim != 2:
        raise ValueError(f"label must be (H, W), got {label.shape}")
    return (label > 0).astype(C.LABEL_DTYPE)


def inspect(raw_dir: Path) -> None:
    """Print shape, tifffile's axis guess and spacing metadata of the first raw file."""
    import tifffile
    files = sorted(raw_dir.glob("*.tif"))
    if not files:
        raise SystemExit(f"no .tif files in {raw_dir}")
    with tifffile.TiffFile(files[0]) as tif:
        s = tif.series[0]
        print(f"{files[0].name}: shape {s.shape}, dtype {s.dtype}, tifffile axes {s.axes!r}")
        print(f"  imagej metadata: {tif.imagej_metadata}")
        print(f"  OME metadata present: {bool(tif.ome_metadata)}")
    try:
        print(f"  spacing (z, y, x) um: {W.read_spacing(files[0])}")
    except ValueError as e:
        print(f"  spacing: {e}")
    print("Record the axis order in contract.RAW_AXIS_ORDER, e.g. 'ZCYX'.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default=None, help="defaults to $UNET_DATA_ROOT")
    ap.add_argument("--raw-dir", default=None, help="default <root>/raw")
    ap.add_argument("--label-dir", default=None, help="default <root>/raw_labels")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    root = Path(args.data_root) if args.data_root else W.data_root()
    raw_dir = Path(args.raw_dir) if args.raw_dir else root / "raw"
    label_dir = Path(args.label_dir) if args.label_dir else root / "raw_labels"

    if args.inspect:
        inspect(raw_dir)
        return

    order = C.require("RAW_AXIS_ORDER")
    files = sorted(raw_dir.glob("*.tif"))
    if not files:
        raise SystemExit(f"no .tif files in {raw_dir}")
    for f in files:
        case = f.stem
        out = root / "imagesTr" / f"{case}.tif"
        if out.exists() and not args.overwrite:
            print(f"{case}: exists, skipped (use --overwrite)")
            continue
        lf = label_dir / f"{case}.tif"
        if not lf.exists():
            raise SystemExit(f"{case}: no label {lf}")
        stack, flipped = surface_first(to_zcyx(W.read_tiff(f), order))
        image = top_slices(stack)
        raw_label = W.read_tiff(lf)
        label = binarize_label(raw_label)
        if not set(np.unique(raw_label).tolist()) <= {0, 1}:
            print(f"{case}: label values {np.unique(raw_label).tolist()[:5]} binarized as >0")
        spacing = W.read_spacing(f)
        W.write_prepared(root, case, image, label, spacing)
        print(f"{case}: {stack.shape[0]} slices{' (flipped)' if flipped else ''} -> "
              f"{image.shape}, cavity {label.mean():.1%}, spacing {spacing}")


if __name__ == "__main__":
    main()
