"""data.py: loading, k-slice stacking, normalization, resampling, augmentation, batching.

Shapes (letters as in contract.py):
    prepared image  (K_MAX, C, H, W) float32, index 0 = surface
    prepared label  (H, W) uint8 in {0, 1}
    network input   (k*C, H, W) float32, slice-major: [s0d0, s0d1, s1d0, s1d1, ...]
    batch           x (B, k*C, h, w) float32, y (B, h, w) int64

Design choices
--------------
* Normalization (nnU-Net Methods, "Intensity normalization", z-scoring for non-CT data):
  per image and per dye, over all k input slices together. A per-slice z-score would
  erase the depth attenuation that the deeper slices encode.
* Normalize first, then stack: stats are computed on (k, C, H, W) over axes (K, H, W).
* Resampling (nnU-Net Methods, "Resampling"): xy only, third-order spline for images,
  linear interpolation of one-hot labels then argmax for masks. z is never resampled.
* Patch sampling (nnU-Net Methods, "Training procedure"): the last third of each batch
  is centred on a random cavity pixel (foreground oversampling); the rest are uniform
  random crops. When the patch is the whole image both reduce to the whole image.
* Augmentation (nnU-Net Methods, "Data augmentation"): rotation, scaling, Gaussian
  noise, Gaussian blur, brightness, contrast, low-resolution simulation, gamma (also
  inverted), mirroring in x and y, with nnU-Net's probabilities and ranges. Spatial
  transforms use one sampling grid for every slice, dye and the mask. Intensity
  transforms are drawn per dye and applied identically to that dye's k slices, so the
  depth profile is kept (our choice; nnU-Net draws them per channel, but here a channel
  is one depth of one dye). The slice axis is never flipped, shuffled or interpolated.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

import contract as C

# ======================================================================== files

def _tifffile():
    import tifffile  # imported lazily so the pure-array code works without it
    return tifffile


def read_tiff(path) -> np.ndarray:
    """Read a TIFF into a numpy array (axis order as stored)."""
    return _tifffile().imread(str(path))


def read_spacing(path, z_default: float | None = None) -> tuple[float, float, float]:
    """Voxel spacing (z, y, x) in micrometres from TIFF metadata.

    Looks, in order, at OME-XML PhysicalSize{Z,Y,X}, then ImageJ 'spacing' (z) plus the
    XResolution/YResolution tags (y, x). If only z is missing, uses contract.Z_SPACING_UM,
    else z_default. Otherwise falls back to contract.SPACING_OVERRIDE_UM, and raises
    ValueError if nothing gives all three values.
    """
    tf = _tifffile()
    with tf.TiffFile(str(path)) as tif:
        z = y = x = None
        if tif.ome_metadata:
            def ome(axis):
                m = re.search(rf'PhysicalSize{axis}="([0-9.eE+-]+)"', tif.ome_metadata)
                u = re.search(rf'PhysicalSize{axis}Unit="([^"]+)"', tif.ome_metadata)
                if not m:
                    return None
                return float(m.group(1)) * _unit_to_um(u.group(1) if u else "µm")
            z, y, x = ome("Z"), ome("Y"), ome("X")
        if None in (z, y, x):
            ij = tif.imagej_metadata or {}
            page = tif.pages[0]
            unit = ij.get("unit", "")
            res_unit = page.tags.get("ResolutionUnit")
            res_unit = int(res_unit.value) if res_unit is not None else 1

            def from_res(tag):
                t = page.tags.get(tag)
                if t is None:
                    return None
                num, den = t.value
                if num == 0:
                    return None
                per_unit = den / num
                if res_unit == 2:        # inch
                    return per_unit * 25400.0
                if res_unit == 3:        # centimetre
                    return per_unit * 1e4
                return per_unit * _unit_to_um(unit) if unit else None
            y = y if y is not None else from_res("YResolution")
            x = x if x is not None else from_res("XResolution")
            if z is None and "spacing" in ij and unit:
                z = float(ij["spacing"]) * _unit_to_um(unit)
    if z is None and y is not None and x is not None:
        z = C.Z_SPACING_UM if C.Z_SPACING_UM is not None else z_default
    if None in (z, y, x):
        if C.SPACING_OVERRIDE_UM is not None:
            return tuple(float(s) for s in C.SPACING_OVERRIDE_UM)
        raise ValueError(f"{path}: no voxel spacing in TIFF metadata (got z={z}, y={y}, x={x}). "
                         "Open item: fix the metadata or set contract.SPACING_OVERRIDE_UM.")
    return float(z), float(y), float(x)


def _unit_to_um(unit: str) -> float:
    u = unit.strip().lower().replace("\\u00b5", "µ")
    if u in ("µm", "um", "micron", "microns", "micrometer", "micrometre", "μm"):
        return 1.0
    if u in ("nm", "nanometer", "nanometre"):
        return 1e-3
    if u in ("mm", "millimeter", "millimetre"):
        return 1e3
    raise ValueError(f"unknown length unit {unit!r} in TIFF metadata")


# ImageJ ROI binary format ("Iout" header), as ImageJ embeds it in TIFF metadata
# (tifffile: TiffFile.imagej_metadata["ROI"]). Only area ROIs become masks.
_ROI_TYPES = {0: "polygon", 1: "rect", 2: "oval", 3: "line", 4: "freeline", 5: "polyline",
              6: "noroi", 7: "freehand", 8: "traced", 9: "angle", 10: "point"}
_ROI_POLYGONS = ("polygon", "freehand", "traced")


def decode_imagej_roi(roi: bytes) -> dict:
    """Decode an ImageJ ROI.

    Returns {"type", "top", "left", "bottom", "right", "x", "y"}: bounding box in pixels and,
    for polygon-like ROIs, integer vertex coordinates (absolute). "composite" ROIs (made by
    combining selections, ImageJ ShapeRoi) also get "paths": a list of (x, y) float arrays,
    one closed outline per subpath, with curves flattened; "x" and "y" then hold all their
    vertices concatenated.
    """
    b = bytes(roi)
    if len(b) < 64 or b[:4] != b"Iout":
        raise ValueError("not an ImageJ ROI (no 'Iout' header)")
    rtype = _ROI_TYPES.get(b[6], f"type{b[6]}")
    top, left, bottom, right = struct.unpack(">4h", b[8:16])
    n = struct.unpack(">H", b[16:18])[0]
    shape_size = struct.unpack(">i", b[36:40])[0]
    out = {"type": rtype, "top": top, "left": left, "bottom": bottom, "right": right,
           "x": np.empty(0, dtype=np.int64), "y": np.empty(0, dtype=np.int64)}
    if shape_size > 0:
        out["type"] = "composite"
        out["paths"] = _decode_shape_paths(b, shape_size, top, left)
        out["x"] = np.concatenate([p[0] for p in out["paths"]])
        out["y"] = np.concatenate([p[1] for p in out["paths"]])
    elif rtype in _ROI_POLYGONS and n:
        out["x"] = np.array(struct.unpack(f">{n}h", b[64:64 + 2 * n]), dtype=np.int64) + left
        out["y"] = np.array(struct.unpack(f">{n}h", b[64 + 2 * n:64 + 4 * n]),
                            dtype=np.int64) + top
    return out


# ShapeRoi path segment codes (java.awt.geom.PathIterator) and their coordinate counts.
_SEG_MOVETO, _SEG_LINETO, _SEG_QUADTO, _SEG_CUBICTO, _SEG_CLOSE = 0, 1, 2, 3, 4
_SEG_NCOORDS = {_SEG_MOVETO: 2, _SEG_LINETO: 2, _SEG_QUADTO: 4, _SEG_CUBICTO: 6, _SEG_CLOSE: 0}
_CURVE_STEPS = 16            # line segments per flattened Bezier curve


def _decode_shape_paths(b: bytes, size: int, top: int, left: int) -> list:
    """Subpaths of a composite ROI: [(x, y) float arrays], curves flattened to lines.

    The shape is `size` big-endian float32 values after the 64-byte header: a segment code
    followed by its coordinates, repeated. ImageJ stores image (absolute) coordinates; if
    they instead sit at the origin of the header's bounding box they are shifted by
    (left, top).
    """
    if len(b) < 64 + 4 * size:
        raise ValueError(f"composite ROI truncated: needs {size} values, file has "
                         f"{(len(b) - 64) // 4}")
    vals = struct.unpack(f">{size}f", b[64:64 + 4 * size])
    paths, cur, i = [], [], 0
    while i < size:
        code = int(vals[i])
        if code not in _SEG_NCOORDS or i + 1 + _SEG_NCOORDS[code] > size:
            raise ValueError(f"composite ROI: bad path segment {vals[i]!r} at value {i}")
        c = vals[i + 1:i + 1 + _SEG_NCOORDS[code]]
        i += 1 + _SEG_NCOORDS[code]
        if code == _SEG_MOVETO:
            if len(cur) >= 3:
                paths.append(cur)
            cur = [(c[0], c[1])]
        elif code == _SEG_LINETO:
            cur.append((c[0], c[1]))
        elif code in (_SEG_QUADTO, _SEG_CUBICTO):
            p0 = np.array(cur[-1] if cur else (c[0], c[1]))
            ctrl = [p0] + [np.array(c[j:j + 2]) for j in range(0, len(c), 2)]
            for t in np.linspace(0, 1, _CURVE_STEPS + 1)[1:]:
                pts = ctrl                       # de Casteljau
                while len(pts) > 1:
                    pts = [(1 - t) * a + t * q for a, q in zip(pts, pts[1:])]
                cur.append(tuple(pts[0]))
        else:                                    # close
            if len(cur) >= 3:
                paths.append(cur)
            cur = []
    if len(cur) >= 3:
        paths.append(cur)
    if not paths:
        raise ValueError("composite ROI has no closed outline with >= 3 vertices")
    xy = [np.array(p, dtype=np.float64).T for p in paths]
    xmin = min(p[0].min() for p in xy)
    ymin = min(p[1].min() for p in xy)
    if (left or top) and abs(xmin - left) > 1 and abs(ymin - top) > 1 \
            and abs(xmin) <= 1 and abs(ymin) <= 1:
        xy = [np.stack([p[0] + left, p[1] + top]) for p in xy]
    return [(p[0], p[1]) for p in xy]


def _fill_even_odd(polygons, H: int, W: int) -> np.ndarray:
    """Scanline fill of one or more closed polygons [(x, y), ...], even-odd rule, so
    nested outlines become holes. Pixel centres in [a, b) are inside, as ImageJ fills."""
    xs, ys, x2s, y2s = [], [], [], []
    for x, y in polygons:
        x, y = np.asarray(x, float), np.asarray(y, float)
        xs.append(x), ys.append(y), x2s.append(np.roll(x, -1)), y2s.append(np.roll(y, -1))
    x, y, x2, y2 = (np.concatenate(a) for a in (xs, ys, x2s, y2s))
    mask = np.zeros((H, W), dtype=bool)
    for r in range(H):
        yc = r + 0.5
        cross = (y <= yc) != (y2 <= yc)
        if not cross.any():
            continue
        xi = np.sort(x[cross] + (yc - y[cross]) * (x2[cross] - x[cross])
                     / (y2[cross] - y[cross]))
        for a, b in zip(xi[0::2], xi[1::2]):
            c0, c1 = max(int(np.ceil(a - 0.5)), 0), min(int(np.ceil(b - 0.5)) - 1, W - 1)
            if c1 >= c0:
                mask[r, c0:c1 + 1] = True
    return mask


def roi_to_mask(roi: dict, shape) -> np.ndarray:
    """Area ROI (from decode_imagej_roi) -> (H, W) uint8 mask, 1 = pixel centre inside.

    Supports polygon / freehand / traced, rectangle, oval and composite (all subpaths filled
    together with the even-odd rule, so an outline inside another is a hole); raises
    ValueError otherwise.
    """
    H, W = shape
    t = roi["type"]
    mask = np.zeros((H, W), dtype=bool)
    if t == "rect":
        mask[max(roi["top"], 0):roi["bottom"], max(roi["left"], 0):roi["right"]] = True
    elif t == "oval":
        cy, cx = (roi["top"] + roi["bottom"]) / 2, (roi["left"] + roi["right"]) / 2
        ry, rx = (roi["bottom"] - roi["top"]) / 2, (roi["right"] - roi["left"]) / 2
        yy, xx = np.arange(H)[:, None] + 0.5, np.arange(W)[None, :] + 0.5
        mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
    elif t in _ROI_POLYGONS:
        if len(roi["x"]) < 3:
            raise ValueError(f"{t} ROI has {len(roi['x'])} vertices; need >= 3")
        mask = _fill_even_odd([(roi["x"], roi["y"])], H, W)
    elif t == "composite" and roi.get("paths"):
        mask = _fill_even_odd(roi["paths"], H, W)
    else:
        raise ValueError(f"ImageJ ROI of type {t!r} cannot be turned into a mask. In ImageJ, "
                         "redraw it as a polygon/freehand/oval selection, or use Edit > "
                         "Selection > Create Mask and save the mask instead.")
    return mask.astype(C.LABEL_DTYPE)


def read_imagej_roi(path) -> dict | None:
    """The ImageJ ROI embedded in a TIFF, decoded, or None if the file has none."""
    with _tifffile().TiffFile(str(path)) as tif:
        raw = (tif.imagej_metadata or {}).get("ROI")
    return decode_imagej_roi(raw) if raw is not None else None


def write_prepared(root, case: str, image: np.ndarray, label: np.ndarray,
                   spacing: tuple[float, float, float]) -> None:
    """Write imagesTr/<case>.tif (K_MAX, C, H, W) float32 and labelsTr/<case>.tif (H, W)
    uint8, both as ImageJ TIFFs carrying the voxel spacing (z, y, x) in µm."""
    tf = _tifffile()
    root = Path(root)
    check_prepared(case, image, label)
    z, y, x = spacing
    for sub in ("imagesTr", "labelsTr"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    tf.imwrite(root / "imagesTr" / f"{case}.tif", image.astype(C.IMAGE_DTYPE), imagej=True,
               resolution=(1 / x, 1 / y), metadata={"axes": "ZCYX", "spacing": z, "unit": "um"})
    tf.imwrite(root / "labelsTr" / f"{case}.tif", label.astype(C.LABEL_DTYPE), imagej=True,
               resolution=(1 / x, 1 / y), metadata={"axes": "YX", "spacing": z, "unit": "um"})


def list_cases(root) -> list[str]:
    """Sorted case ids present in both imagesTr/ and labelsTr/ under root."""
    root = Path(root)
    imgs = {p.stem for p in (root / "imagesTr").glob("*.tif")}
    lbls = {p.stem for p in (root / "labelsTr").glob("*.tif")}
    if imgs != lbls:
        raise ValueError(f"imagesTr and labelsTr differ: only images {sorted(imgs - lbls)}, "
                         f"only labels {sorted(lbls - imgs)}")
    return sorted(imgs)


def check_prepared(case: str, image: np.ndarray, label: np.ndarray) -> None:
    """Raise ValueError unless image is (K_MAX, C, H, W) and label (H, W) in {0, 1}."""
    if image.ndim != 4 or image.shape[:2] != (C.K_MAX, C.N_DYES):
        raise ValueError(f"{case}: image must be (K_MAX={C.K_MAX}, C={C.N_DYES}, H, W), "
                         f"got {image.shape}")
    if label.shape != image.shape[2:]:
        raise ValueError(f"{case}: label {label.shape} does not match image H, W {image.shape[2:]}")
    vals = np.unique(label)
    if not set(vals.tolist()) <= {0, 1}:
        raise ValueError(f"{case}: label values {vals.tolist()} not in {{0, 1}}")


def load_case(root, case: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Load one prepared case.

    Returns image (K_MAX, C, H, W) float32 (raw intensities, not normalized),
    label (H, W) uint8, spacing (z, y, x) µm.
    """
    root = Path(root)
    path = root / "imagesTr" / f"{case}.tif"
    image = read_tiff(path).astype(C.IMAGE_DTYPE)
    label = read_tiff(root / "labelsTr" / f"{case}.tif").astype(C.LABEL_DTYPE)
    check_prepared(case, image, label)
    return image, label, read_spacing(path)


# ======================================================================== preprocessing

def normalize(image: np.ndarray) -> np.ndarray:
    """Z-score per dye over all slices together.

    image: (k, C, H, W) -> (k, C, H, W) float32. Mean and SD per dye over axes (K, H, W).
    """
    if image.ndim != 4:
        raise ValueError(f"expected (k, C, H, W), got {image.shape}")
    x = image.astype(np.float32, copy=True)
    mean = x.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64)
    std = x.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64)
    return ((x - mean) / np.maximum(std, C.NORM_EPS)).astype(np.float32)


def stack_slices(image: np.ndarray) -> np.ndarray:
    """(k, C, H, W) -> (k*C, H, W), slice-major: [s0d0, s0d1, s1d0, s1d1, ...]."""
    k, c, h, w = image.shape
    return np.ascontiguousarray(image.reshape(k * c, h, w))


def prepare_input(image: np.ndarray, k: int) -> np.ndarray:
    """Network input from a prepared image: first k slices, normalized, stacked.

    image: (K_MAX, C, H, W) -> (k*C, H, W) float32.
    """
    C.check_k(k)
    return stack_slices(normalize(image[:k]))


def needs_resampling(spacing_xy, target_xy) -> bool:
    """True if (y, x) spacing differs from the target by more than contract.SPACING_RTOL."""
    return not np.allclose(spacing_xy, target_xy, rtol=C.SPACING_RTOL, atol=0)


def resampled_shape(hw, spacing_xy, target_xy) -> tuple[int, int]:
    """(H, W) after resampling from spacing (y, x) to target (y, x)."""
    return tuple(max(1, int(round(n * s / t))) for n, s, t in zip(hw, spacing_xy, target_xy))


def resample_image_xy(image: np.ndarray, out_hw) -> np.ndarray:
    """Third-order spline resampling of every (H, W) plane.

    image: (..., H, W) float -> (..., out_h, out_w) float32. Leading axes (K, C) untouched.
    """
    lead, (h, w) = image.shape[:-2], image.shape[-2:]
    flat = image.reshape(-1, h, w)
    zoom = (out_hw[0] / h, out_hw[1] / w)
    out = np.stack([ndimage.zoom(p.astype(np.float32), zoom, order=3, mode="nearest")
                    for p in flat])
    return out.reshape(*lead, *out.shape[-2:]).astype(np.float32)


def resample_label_xy(label: np.ndarray, out_hw) -> np.ndarray:
    """One-hot, linear interpolation, argmax. label: (H, W) int -> (out_h, out_w) uint8."""
    h, w = label.shape
    zoom = (out_hw[0] / h, out_hw[1] / w)
    onehot = [ndimage.zoom((label == c).astype(np.float32), zoom, order=1, mode="nearest")
              for c in range(C.NUM_CLASSES)]
    return np.argmax(np.stack(onehot), axis=0).astype(C.LABEL_DTYPE)


def resample_probs_xy(probs: np.ndarray, out_hw) -> np.ndarray:
    """Linear resampling of class probabilities (K, H, W) back to (K, out_h, out_w)."""
    h, w = probs.shape[-2:]
    zoom = (out_hw[0] / h, out_hw[1] / w)
    return np.stack([ndimage.zoom(p, zoom, order=1, mode="nearest") for p in probs])


def to_target_spacing(image, label, spacing, target_xy):
    """Resample image (K, C, H, W) and label (H, W) in xy to target_xy if needed."""
    spacing_xy = tuple(spacing[1:])
    if target_xy is None or not needs_resampling(spacing_xy, target_xy):
        return image, label
    out_hw = resampled_shape(image.shape[-2:], spacing_xy, target_xy)
    return resample_image_xy(image, out_hw), resample_label_xy(label, out_hw)


# ======================================================================== patches

def crop(arr: np.ndarray, start, size) -> np.ndarray:
    """Crop the last two axes at start (y, x) to size (h, w), zero-padding outside."""
    h, w = arr.shape[-2:]
    out = np.zeros(arr.shape[:-2] + tuple(size), dtype=arr.dtype)
    y0, x0 = start
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y0 + size[0], h), min(x0 + size[1], w)
    if sy1 > sy0 and sx1 > sx0:
        out[..., sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[..., sy0:sy1, sx0:sx1]
    return out


def sample_patch_start(label: np.ndarray, patch_size, force_fg: bool,
                       rng: np.random.Generator) -> tuple[int, int]:
    """Top-left corner (y, x) of a patch of patch_size in an image of label.shape.

    force_fg centres the patch on a random cavity pixel (clamped so the patch stays in
    the image where possible). If the image is smaller than the patch along an axis the
    patch is centred and padded.
    """
    start = []
    fg = np.argwhere(label > 0) if force_fg else np.empty((0, 2), int)
    pick = fg[rng.integers(len(fg))] if len(fg) else None
    for ax, (n, p) in enumerate(zip(label.shape, patch_size)):
        if p >= n:
            start.append((n - p) // 2)
        elif pick is not None:
            start.append(int(np.clip(pick[ax] - p // 2, 0, n - p)))
        else:
            start.append(int(rng.integers(0, n - p + 1)))
    return tuple(start)


# ======================================================================== augmentation

# nnU-Net default probabilities and ranges (nnU-Net v2 get_training_transforms, 2D).
P_ROTATION, ROTATION_RANGE = 0.2, (-np.pi, np.pi)
P_SCALE, SCALE_RANGE = 0.2, (0.7, 1.4)
P_NOISE, NOISE_VARIANCE = 0.1, (0.0, 0.1)
P_BLUR, P_BLUR_PER_DYE, BLUR_SIGMA = 0.2, 0.5, (0.5, 1.0)
P_BRIGHTNESS, BRIGHTNESS_RANGE = 0.15, (0.75, 1.25)
P_CONTRAST, CONTRAST_RANGE = 0.15, (0.75, 1.25)
P_LOWRES, P_LOWRES_PER_DYE, LOWRES_ZOOM = 0.25, 0.5, (0.5, 1.0)
P_GAMMA_INVERTED, P_GAMMA, GAMMA_RANGE = 0.1, 0.3, (0.7, 1.5)
P_MIRROR = 0.5               # per axis, x and y


def _bg_range(rng: np.random.Generator, lo: float, hi: float) -> float:
    """nnU-Net's contrast-style sampling: half the time from (lo, 1), else from (1, hi)."""
    if rng.random() < 0.5 and lo < 1:
        return float(rng.uniform(lo, 1))
    return float(rng.uniform(max(lo, 1), hi))


def spatial_transform(image: np.ndarray, label: np.ndarray, start, patch_size,
                      angle: float, scale: float):
    """Rotate and scale about the patch centre and sample the patch, in one grid.

    image (k, C, H, W) float32, label (H, W) -> image (k, C, h, w), label (h, w) uint8,
    with (h, w) = patch_size. The same grid is used for every slice, dye and the mask, so
    they stay aligned. Images: bicubic; mask: linear on the float mask, then >= 0.5 (the
    two-class form of one-hot + linear + argmax). Outside the image: 0.
    """
    k, c, H, W = image.shape
    ph, pw = patch_size
    cy, cx = start[0] + (ph - 1) / 2, start[1] + (pw - 1) / 2
    dy, dx = torch.meshgrid(torch.arange(ph) - (ph - 1) / 2,
                            torch.arange(pw) - (pw - 1) / 2, indexing="ij")
    cos, sin = np.cos(angle), np.sin(angle)
    src_y = cy + scale * (cos * dy - sin * dx)
    src_x = cx + scale * (sin * dy + cos * dx)
    grid = torch.stack([2 * src_x / max(W - 1, 1) - 1, 2 * src_y / max(H - 1, 1) - 1], -1)
    grid = grid[None].float()
    img = torch.from_numpy(np.ascontiguousarray(image.reshape(1, k * c, H, W)))
    out = F.grid_sample(img, grid, mode="bicubic", padding_mode="zeros", align_corners=True)
    lbl = torch.from_numpy(label.astype(np.float32))[None, None]
    lout = F.grid_sample(lbl, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return (out[0].reshape(k, c, ph, pw).numpy(),
            (lout[0, 0] >= 0.5).numpy().astype(C.LABEL_DTYPE))


def _lowres(plane_stack: np.ndarray, zoom: float) -> np.ndarray:
    """Downsample (n, H, W) by zoom with nearest neighbour, upsample back bicubically."""
    n, h, w = plane_stack.shape
    t = torch.from_numpy(np.ascontiguousarray(plane_stack))[None]
    small = F.interpolate(t, size=(max(1, round(h * zoom)), max(1, round(w * zoom))),
                          mode="nearest")
    return F.interpolate(small, size=(h, w), mode="bicubic", align_corners=False)[0].numpy()


def _gamma(x: np.ndarray, gamma: float, invert: bool) -> np.ndarray:
    """nnU-Net gamma transform with retained mean and SD, on one dye's (k, H, W) values."""
    if invert:
        x = -x
    mean, std = x.mean(), x.std()
    lo, rng_ = x.min(), x.max() - x.min()
    x = np.power((x - lo) / (rng_ + 1e-7), gamma) * (rng_ + 1e-7) + lo
    x = (x - x.mean()) / (x.std() + 1e-8) * std + mean
    return -x if invert else x


def augment_intensity(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """nnU-Net intensity augmentations on a normalized (k, C, H, W) image.

    Each transform's parameters are drawn per dye and applied identically to all k
    slices of that dye. Returns a new float32 array of the same shape.
    """
    x = image.astype(np.float32, copy=True)
    k, c = x.shape[:2]
    if rng.random() < P_NOISE:
        var = rng.uniform(*NOISE_VARIANCE)
        x += rng.normal(0.0, np.sqrt(var), x.shape).astype(np.float32)
    if rng.random() < P_BLUR:
        for d in range(c):
            if rng.random() < P_BLUR_PER_DYE:
                s = rng.uniform(*BLUR_SIGMA)
                for z in range(k):
                    x[z, d] = ndimage.gaussian_filter(x[z, d], s)
    if rng.random() < P_BRIGHTNESS:
        for d in range(c):
            x[:, d] *= _bg_range(rng, *BRIGHTNESS_RANGE)
    if rng.random() < P_CONTRAST:
        for d in range(c):
            f = _bg_range(rng, *CONTRAST_RANGE)
            v = x[:, d]
            lo, hi, m = v.min(), v.max(), v.mean()
            x[:, d] = np.clip((v - m) * f + m, lo, hi)   # preserve_range=True
    if rng.random() < P_LOWRES:
        for d in range(c):
            if rng.random() < P_LOWRES_PER_DYE:
                x[:, d] = _lowres(x[:, d], rng.uniform(*LOWRES_ZOOM))
    for p, invert in ((P_GAMMA_INVERTED, True), (P_GAMMA, False)):
        if rng.random() < p:
            for d in range(c):
                x[:, d] = _gamma(x[:, d], _bg_range(rng, *GAMMA_RANGE), invert)
    return x.astype(np.float32)


def mirror(image: np.ndarray, label: np.ndarray, rng: np.random.Generator):
    """Flip x and y each with p = 0.5, identically for image (k, C, H, W) and label (H, W)."""
    for img_ax, lbl_ax in ((-1, -1), (-2, -2)):
        if rng.random() < P_MIRROR:
            image, label = np.flip(image, img_ax), np.flip(label, lbl_ax)
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


def sample_training_patch(image: np.ndarray, label: np.ndarray, patch_size, force_fg: bool,
                          rng: np.random.Generator, augment: bool = True):
    """One training sample from a normalized image.

    image (k, C, H, W) float32 normalized, label (H, W) ->
    x (k*C, h, w) float32, y (h, w) uint8, with (h, w) = patch_size.
    """
    start = sample_patch_start(label, patch_size, force_fg, rng)
    do_rot = augment and rng.random() < P_ROTATION
    do_scale = augment and rng.random() < P_SCALE
    if do_rot or do_scale:
        angle = rng.uniform(*ROTATION_RANGE) if do_rot else 0.0
        scale = rng.uniform(*SCALE_RANGE) if do_scale else 1.0
        x, y = spatial_transform(image, label, start, patch_size, angle, scale)
    else:
        x, y = crop(image, start, patch_size), crop(label, start, patch_size)
    if augment:
        x = augment_intensity(x, rng)
        x, y = mirror(x, y, rng)
    return stack_slices(x), y.astype(C.LABEL_DTYPE)


# ======================================================================== batching

class TrainBatches(torch.utils.data.IterableDataset):
    """Infinite-style stream of augmented training batches (one item = one batch).

    cases: list of (image (K_MAX, C, H, W) float32, label (H, W) uint8), already at the
    target spacing. Yields n_batches batches per pass, split across DataLoader workers:
    x (B, k*C, h, w) float32, y (B, h, w) int64. Use DataLoader(..., batch_size=None).
    """

    def __init__(self, cases, k: int, batch_size: int, patch_size, n_batches: int,
                 seed: int, augment: bool = True,
                 oversample: float = C.FOREGROUND_OVERSAMPLE):
        super().__init__()
        C.check_k(k)
        if not cases:
            raise ValueError("no training cases")
        # Normalize once, over the k input slices (never per slice).
        self.cases = [(normalize(img[:k]), lbl) for img, lbl in cases]
        self.k, self.batch_size, self.patch_size = k, batch_size, tuple(patch_size)
        self.n_batches, self.seed, self.augment = n_batches, seed, augment
        # nnU-Net: the last round(B * oversample) samples of each batch are forced foreground.
        self.n_random = round(batch_size * (1 - oversample))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Change the random stream per epoch (call before iterating)."""
        self.epoch = epoch

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([self.seed, self.epoch, wid])
        n = self.n_batches // nw + (1 if wid < self.n_batches % nw else 0)
        for _ in range(n):
            xs, ys = [], []
            for i in range(self.batch_size):
                img, lbl = self.cases[rng.integers(len(self.cases))]
                x, y = sample_training_patch(img, lbl, self.patch_size,
                                             force_fg=i >= self.n_random, rng=rng,
                                             augment=self.augment)
                xs.append(x)
                ys.append(y)
            yield (torch.from_numpy(np.stack(xs)),
                   torch.from_numpy(np.stack(ys).astype(np.int64)))


def make_train_loader(cases, k: int, batch_size: int, patch_size, n_batches: int, seed: int,
                      num_workers: int = 0) -> torch.utils.data.DataLoader:
    """DataLoader over TrainBatches; each item is one (x, y) batch."""
    ds = TrainBatches(cases, k, batch_size, patch_size, n_batches, seed)
    return torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers,
                                       pin_memory=torch.cuda.is_available(),
                                       persistent_workers=False)
