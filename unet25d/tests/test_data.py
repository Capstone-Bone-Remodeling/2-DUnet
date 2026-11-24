import numpy as np
import pytest
import torch

import contract as C
import data


def _stack(h=64, w=64, seed=0):
    """Fake prepared image (K_MAX, C, H, W) that attenuates with depth, and a square cavity."""
    rng = np.random.default_rng(seed)
    depth = np.exp(-np.arange(C.K_MAX))[:, None, None, None]
    img = (100 * depth * (1 + 0.1 * rng.standard_normal((C.K_MAX, C.N_DYES, h, w))))
    lbl = np.zeros((h, w), np.uint8)
    lbl[20:40, 10:30] = 1
    return img.astype(np.float32), lbl


# ------------------------------------------------------------------ stacking / norm
def test_stack_is_slice_major():
    img = np.zeros((3, 2, 4, 4), np.float32)
    for s in range(3):
        for d in range(2):
            img[s, d] = 10 * s + d
    out = data.stack_slices(img)
    assert out.shape == (6, 4, 4)
    assert [out[i, 0, 0] for i in range(6)] == [0, 1, 10, 11, 20, 21]  # s0d0, s0d1, s1d0, ...


def test_normalize_per_dye_over_all_slices():
    img, _ = _stack()
    x = data.normalize(img)
    assert x.dtype == np.float32 and x.shape == img.shape
    np.testing.assert_allclose(x.mean(axis=(0, 2, 3)), 0, atol=1e-5)
    np.testing.assert_allclose(x.std(axis=(0, 2, 3)), 1, atol=1e-4)
    # depth attenuation survives: slice means still decrease
    m = x.mean(axis=(1, 2, 3))
    assert np.all(np.diff(m) < 0)


def test_normalize_constant_image_is_finite():
    x = data.normalize(np.ones((2, 2, 8, 8), np.float32))
    assert np.isfinite(x).all() and np.all(x == 0)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_prepare_input_shape(k):
    img, _ = _stack()
    x = data.prepare_input(img, k)
    assert x.shape == (k * C.N_DYES, 64, 64) and x.dtype == np.float32


# ------------------------------------------------------------------ resampling
def test_resampling_shapes_and_label_values():
    img, lbl = _stack()
    out_hw = data.resampled_shape((64, 64), (1.0, 1.0), (2.0, 2.0))
    assert out_hw == (32, 32)
    r_img = data.resample_image_xy(img, out_hw)
    r_lbl = data.resample_label_xy(lbl, out_hw)
    assert r_img.shape == (C.K_MAX, C.N_DYES, 32, 32)   # slice axis untouched
    assert r_lbl.shape == (32, 32) and set(np.unique(r_lbl)) <= {0, 1}
    assert abs(r_lbl.mean() - lbl.mean()) < 0.02


def test_no_resampling_when_spacing_matches():
    img, lbl = _stack()
    a, b = data.to_target_spacing(img, lbl, (2.0, 0.5, 0.5), (0.5, 0.5))
    assert a is img and b is lbl


# ------------------------------------------------------------------ patches
def test_crop_pads_outside():
    arr = np.ones((2, 4, 4))
    out = data.crop(arr, (-1, 2), (4, 4))
    assert out.shape == (2, 4, 4)
    assert out[:, 0].sum() == 0 and out[:, 1:, :2].sum() == 2 * 3 * 2


def test_patch_equal_to_image_is_whole_image():
    _, lbl = _stack()
    rng = np.random.default_rng(0)
    for fg in (False, True):
        assert data.sample_patch_start(lbl, (64, 64), fg, rng) == (0, 0)


def test_foreground_patch_contains_cavity():
    _, lbl = _stack()
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = data.sample_patch_start(lbl, (16, 16), True, rng)
        assert data.crop(lbl, s, (16, 16)).any()


# ------------------------------------------------------------------ augmentation
def test_spatial_identity_equals_crop():
    img, lbl = _stack()
    x, y = data.spatial_transform(img, lbl, (8, 4), (32, 32), angle=0.0, scale=1.0)
    np.testing.assert_allclose(x, data.crop(img, (8, 4), (32, 32)), atol=1e-3)
    np.testing.assert_array_equal(y, data.crop(lbl, (8, 4), (32, 32)))


def test_spatial_rotation_90_known_answer():
    img = np.zeros((1, 1, 5, 5), np.float32)
    img[0, 0, 0, 2] = 1.0       # top-centre pixel
    lbl = (img[0, 0] > 0).astype(np.uint8)
    x, y = data.spatial_transform(img, lbl, (0, 0), (5, 5), angle=np.pi / 2, scale=1.0)
    # rotating the sampling grid by +90 deg moves the pixel from (0, 2) to (2, 4)
    assert np.unravel_index(np.argmax(x[0, 0]), (5, 5)) == (2, 4)
    assert y[2, 4] == 1 and y.sum() == 1


def test_spatial_transform_keeps_image_and_mask_aligned():
    _, lbl = _stack()
    img = np.broadcast_to(lbl.astype(np.float32), (C.K_MAX, C.N_DYES, 64, 64)).copy()
    rng = np.random.default_rng(1)
    for _ in range(10):
        x, y = data.spatial_transform(img, lbl, (0, 0), (64, 64),
                                      rng.uniform(-np.pi, np.pi), rng.uniform(0.7, 1.4))
        for ch in x.reshape(-1, 64, 64):
            p = ch > 0.5
            assert 2 * (p & (y > 0)).sum() / (p.sum() + y.sum() + 1e-9) > 0.95


def test_mirror_flips_image_and_mask_together_not_slices():
    _, lbl = _stack()
    # channel (s, d) = mask + 10*s + d: alignment and slice order are both checkable
    marks = (10 * np.arange(C.K_MAX)[:, None] + np.arange(C.N_DYES)[None, :])[..., None, None]
    img = (lbl[None, None] + marks).astype(np.float32)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(20):
        x, y = data.mirror(img, lbl, rng)
        np.testing.assert_array_equal(x, y[None, None] + marks)
        seen.add((bool(y[20, 10] == 0), bool(y[20, 63 - 10] == 1)))
    assert len(seen) > 1                         # flips actually happened


def test_intensity_aug_keeps_shape_and_is_finite():
    img, _ = _stack()
    x = data.normalize(img)
    rng = np.random.default_rng(0)
    for _ in range(30):
        out = data.augment_intensity(x, rng)
        assert out.shape == x.shape and out.dtype == np.float32 and np.isfinite(out).all()


def test_gamma_retains_mean_and_sd():
    x = np.random.default_rng(0).standard_normal((3, 16, 16)).astype(np.float32)
    for inv in (False, True):
        g = data._gamma(x, 1.4, inv)
        assert abs(g.mean() - x.mean()) < 1e-4 and abs(g.std() - x.std()) < 1e-3


def test_training_patch_shapes_and_values():
    img, lbl = _stack()
    rng = np.random.default_rng(0)
    for k in (1, 3, 5):
        x, y = data.sample_training_patch(data.normalize(img[:k]), lbl, (32, 32), True, rng)
        assert x.shape == (k * C.N_DYES, 32, 32) and x.dtype == np.float32
        assert y.shape == (32, 32) and set(np.unique(y)) <= {0, 1}


def test_train_batches_contract_and_oversampling():
    cases = [_stack(seed=s) for s in range(3)]
    ds = data.TrainBatches(cases, k=3, batch_size=3, patch_size=(16, 16), n_batches=4, seed=0)
    batches = list(ds)
    assert len(batches) == 4
    for x, y in batches:
        C.check_batch(x, y, 3)
        assert y[-1].any()           # last third of the batch is forced to contain cavity


def test_train_batches_reproducible():
    cases = [_stack()]
    a = list(data.TrainBatches(cases, 1, 2, (32, 32), 2, seed=7))
    b = list(data.TrainBatches(cases, 1, 2, (32, 32), 2, seed=7))
    for (xa, ya), (xb, yb) in zip(a, b):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


# ------------------------------------------------------------------ files
def test_write_and_load_roundtrip_with_spacing(tmp_path):
    pytest.importorskip("tifffile")
    img, lbl = _stack()
    data.write_prepared(tmp_path, "vol001", img, lbl, (2.0, 0.5, 0.25))
    assert data.list_cases(tmp_path) == ["vol001"]
    img2, lbl2, sp = data.load_case(tmp_path, "vol001")
    np.testing.assert_array_equal(img2, img)
    np.testing.assert_array_equal(lbl2, lbl)
    np.testing.assert_allclose(sp, (2.0, 0.5, 0.25), rtol=1e-5)


def test_bad_prepared_label_rejected():
    img, lbl = _stack()
    lbl[0, 0] = 2
    with pytest.raises(ValueError):
        data.check_prepared("x", img, lbl)


# ------------------------------------------------------------------ ImageJ ROIs
import struct


def encode_roi(rtype: int, top, left, bottom, right, xs=(), ys=(), composite=False) -> bytes:
    """Minimal ImageJ .roi bytes (header + integer coordinates relative to left/top)."""
    h = bytearray(64)
    h[0:4] = b"Iout"
    h[4:6] = struct.pack(">h", 228)
    h[6] = rtype
    h[8:16] = struct.pack(">4h", top, left, bottom, right)
    h[16:18] = struct.pack(">H", len(xs))
    if composite:
        h[36:40] = struct.pack(">i", 10)
    coords = struct.pack(f">{len(xs)}h", *[x - left for x in xs]) + \
        struct.pack(f">{len(ys)}h", *[y - top for y in ys])
    return bytes(h) + coords


def test_decode_and_rasterise_polygon_square():
    b = encode_roi(0, 2, 2, 6, 6, xs=[2, 6, 6, 2], ys=[2, 2, 6, 6])
    roi = data.decode_imagej_roi(b)
    assert roi["type"] == "polygon" and roi["x"].tolist() == [2, 6, 6, 2]
    m = data.roi_to_mask(roi, (8, 8))
    expected = np.zeros((8, 8), np.uint8)
    expected[2:6, 2:6] = 1
    np.testing.assert_array_equal(m, expected)


def test_rasterise_triangle_and_clipping():
    # right triangle (0,0)-(10,0)-(0,10): pixel centres with x + y < 10 are inside
    roi = data.decode_imagej_roi(encode_roi(7, 0, 0, 10, 10, xs=[0, 10, 0], ys=[0, 0, 10]))
    m = data.roi_to_mask(roi, (10, 10))
    yy, xx = np.mgrid[:10, :10] + 0.5
    np.testing.assert_array_equal(m, (xx + yy < 10).astype(np.uint8))
    # polygon larger than the image is clipped, not an error
    big = data.decode_imagej_roi(encode_roi(0, -5, -5, 20, 20, xs=[-5, 20, 20, -5],
                                            ys=[-5, -5, 20, 20]))
    assert data.roi_to_mask(big, (8, 8)).all()


def test_rect_and_oval():
    m = data.roi_to_mask(data.decode_imagej_roi(encode_roi(1, 1, 2, 4, 7)), (8, 8))
    assert m.sum() == 3 * 5 and m[1, 2] == 1 and m[4, 2] == 0
    o = data.roi_to_mask(data.decode_imagej_roi(encode_roi(2, 0, 0, 20, 20)), (20, 20))
    assert abs(o.sum() - np.pi * 100) < 15 and o[10, 10] == 1 and o[0, 0] == 0


def encode_composite(segments, top, left, bottom, right) -> bytes:
    """ImageJ ShapeRoi bytes: rect header, shape size at 36, then float32 path values.
    segments: [(code, *coords)], codes 0 move, 1 line, 2 quad, 3 cubic, 4 close."""
    vals = [float(v) for seg in segments for v in seg]
    h = bytearray(encode_roi(1, top, left, bottom, right))
    h[36:40] = struct.pack(">i", len(vals))
    return bytes(h) + struct.pack(f">{len(vals)}f", *vals)


def _square(x0, y0, x1, y1):
    return [(0, x0, y0), (1, x1, y0), (1, x1, y1), (1, x0, y1), (4,)]


def test_composite_two_squares_and_hole():
    # union of two disjoint squares
    b = encode_composite(_square(1, 1, 4, 4) + _square(6, 2, 9, 5), 1, 1, 5, 9)
    roi = data.decode_imagej_roi(b)
    assert roi["type"] == "composite" and len(roi["paths"]) == 2
    expected = np.zeros((10, 10), np.uint8)
    expected[1:4, 1:4] = 1
    expected[2:5, 6:9] = 1
    np.testing.assert_array_equal(data.roi_to_mask(roi, (10, 10)), expected)
    # square with a square hole (ImageJ: Edit > Selection > XOR / subtract)
    ring = data.decode_imagej_roi(encode_composite(_square(0, 0, 8, 8) + _square(2, 2, 6, 6),
                                                   0, 0, 8, 8))
    expected = np.zeros((8, 8), np.uint8)
    expected[:, :] = 1
    expected[2:6, 2:6] = 0
    np.testing.assert_array_equal(data.roi_to_mask(ring, (8, 8)), expected)


def test_composite_curves_relative_coords_and_errors():
    # circle of radius 10 at (12, 12) from 4 cubic Beziers (standard k = 0.5523)
    k, r, c = 0.5523 * 10, 10, 12
    segs = [(0, c + r, c),
            (3, c + r, c + k, c + k, c + r, c, c + r),
            (3, c - k, c + r, c - r, c + k, c - r, c),
            (3, c - r, c - k, c - k, c - r, c, c - r),
            (3, c + k, c - r, c + r, c - k, c + r, c), (4,)]
    m = data.roi_to_mask(data.decode_imagej_roi(encode_composite(segs, 2, 2, 22, 22)), (24, 24))
    assert abs(m.sum() - np.pi * r * r) < 12 and m[12, 12] == 1 and m[0, 0] == 0
    # coordinates stored relative to the bounding box are shifted to image coordinates
    rel = data.decode_imagej_roi(encode_composite(_square(0, 0, 3, 3), 4, 5, 7, 8))
    expected = np.zeros((10, 10), np.uint8)
    expected[4:7, 5:8] = 1
    np.testing.assert_array_equal(data.roi_to_mask(rel, (10, 10)), expected)
    with pytest.raises(ValueError, match="truncated"):
        data.decode_imagej_roi(encode_roi(1, 0, 0, 5, 5, composite=True))


def test_unsupported_rois_rejected():
    with pytest.raises(ValueError, match="cannot be turned into a mask"):
        data.roi_to_mask(data.decode_imagej_roi(encode_roi(3, 0, 0, 5, 5)), (8, 8))
    with pytest.raises(ValueError, match="Iout"):
        data.decode_imagej_roi(b"nope" * 20)


def test_z_spacing_fallback(tmp_path, monkeypatch):
    tifffile = pytest.importorskip("tifffile")
    p = tmp_path / "a.tif"
    tifffile.imwrite(p, np.zeros((3, 4, 4), np.uint8), imagej=True,
                     resolution=(1 / 0.7, 1 / 0.7), metadata={"axes": "ZYX", "unit": "micron"})
    monkeypatch.setattr(C, "Z_SPACING_UM", None)
    with pytest.raises(ValueError, match="no voxel spacing"):
        data.read_spacing(p)
    assert data.read_spacing(p, z_default=1.0) == pytest.approx((1.0, 0.7, 0.7), rel=1e-5)
    monkeypatch.setattr(C, "Z_SPACING_UM", 2.5)
    assert data.read_spacing(p, z_default=1.0)[0] == 2.5
