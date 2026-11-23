import sys

import numpy as np
import pytest

import contract as C
import data
import prepare_split_dyes as P
from test_data import encode_roi

tifffile = pytest.importorskip("tifffile")

H, W, Z = 40, 36, 8
SQUARE = encode_roi(0, 5, 4, 30, 28, xs=[4, 28, 28, 4], ys=[5, 5, 30, 30])


def _write_dataset(src, stacks=("BC01_D0", "BC01_D2"), roi=SQUARE):
    """Files laid out like the lab data: one (Z, H, W) uint8 file per dye, ROI in the file."""
    rng = np.random.default_rng(0)
    (src / "imagesTr").mkdir(parents=True)
    (src / "labelsTr").mkdir()
    for s in stacks:
        for d in (1, 2):
            vol = rng.integers(0, 50, (Z, H, W), dtype=np.uint8)
            vol[:, 10:20, 10:20] = 200 + d            # bright dye blob
            vol[0, 0, 0] = 10 * d + 1                 # mark slice 0 so orientation is testable
            md = {"axes": "ZYX", "unit": "micron", "ROI": roi}
            tifffile.imwrite(src / "imagesTr" / f"{s}_dye{d}_0000.tif", vol, imagej=True,
                             resolution=(1.444682, 1.444682), metadata=md)
            tifffile.imwrite(src / "labelsTr" / f"{s}_dye{d}.tif", (vol > 150).astype(np.uint8))


def test_group_files(tmp_path):
    _write_dataset(tmp_path)
    g = P.group_files(tmp_path)
    assert sorted(g) == ["BC01_D0", "BC01_D2"] and sorted(g["BC01_D0"]) == [1, 2]
    (tmp_path / "imagesTr" / "BC01_D2_dye2_0000.tif").unlink()
    with pytest.raises(ValueError, match="missing a dye"):
        P.group_files(tmp_path)


def test_build_case_layout(monkeypatch):
    monkeypatch.setattr(C, "SURFACE_RULE", "first")
    imgs = [np.full((Z, H, W), d, np.uint8) for d in (1, 2)]
    for v in imgs:
        v[0] += 100                                   # slice 0 distinct
    lbls = [np.zeros((Z, H, W), np.uint8) for _ in (1, 2)]
    lbls[1][0, 3, 3] = 1
    roi = data.decode_imagej_roi(SQUARE)
    image, cavity, dye_gt, flipped = P.build_case(imgs, lbls, roi)
    assert not flipped
    assert image.shape == (C.K_MAX, 2, H, W) and image.dtype == np.float32
    assert image[0, 0, 0, 0] == 101 and image[0, 1, 0, 0] == 102 and image[1, 0, 0, 0] == 1
    assert cavity.shape == (H, W) and cavity.sum() == 25 * 24
    assert dye_gt.shape == (2, H, W) and dye_gt[1, 3, 3] == 1 and dye_gt.sum() == 1


def test_build_case_flips_labels_with_images(monkeypatch):
    monkeypatch.setattr(C, "SURFACE_RULE", "brighter")
    ramp = np.arange(Z, dtype=np.uint8)[:, None, None] * np.ones((1, H, W), np.uint8)
    lbls = [np.zeros((Z, H, W), np.uint8) for _ in (1, 2)]
    lbls[0][-1, 1, 1] = 1                             # annotated on the bright (last) slice
    image, _, dye_gt, flipped = P.build_case([ramp, ramp], lbls, data.decode_imagej_roi(SQUARE))
    assert flipped and image[0, 0, 0, 0] == Z - 1 and dye_gt[0, 1, 1] == 1


def test_build_case_rejects_bad_input():
    roi = data.decode_imagej_roi(SQUARE)
    a = np.zeros((Z, H, W), np.uint8)
    with pytest.raises(ValueError, match="differ in shape"):
        P.build_case([a, a[:, :-1]], [a, a], roi)
    short = np.zeros((C.K_MAX - 1, H, W), np.uint8)
    with pytest.raises(ValueError, match="at least"):
        P.build_case([short, short], [short, short], roi)


def test_end_to_end(tmp_path, monkeypatch):
    src, out = tmp_path / "dataset", tmp_path / "prepared"
    _write_dataset(src)
    monkeypatch.setattr(C, "Z_SPACING_UM", None)
    monkeypatch.setattr(C, "SURFACE_RULE", "first")
    monkeypatch.setattr(sys, "argv", ["prepare_split_dyes.py", "--src", str(src),
                                      "--data-root", str(out), "--z-spacing-unknown"])
    P.main()
    assert data.list_cases(out) == ["BC01_D0", "BC01_D2"]
    image, cavity, spacing = data.load_case(out, "BC01_D0")
    assert image.shape == (C.K_MAX, 2, H, W)
    assert image[0, 0, 0, 0] == 11 and image[0, 1, 0, 0] == 21     # slice 0, dye order kept
    assert cavity.sum() == 25 * 24 and cavity[5, 4] == 1 and cavity[30, 28] == 0
    assert spacing == pytest.approx((1.0, 1 / 1.444682, 1 / 1.444682), rel=1e-5)
    dye_gt = tifffile.imread(out / "dyeTr" / "BC01_D0.tif")
    assert dye_gt.shape == (2, H, W) and dye_gt[:, 10:20, 10:20].all()
    # source untouched, refuses to write into it
    assert not (src / "dyeTr").exists()
    monkeypatch.setattr(sys, "argv", ["p", "--src", str(src), "--data-root", str(src)])
    with pytest.raises(SystemExit, match="must differ"):
        P.main()


def test_missing_z_spacing_without_flag_fails(tmp_path, monkeypatch):
    src = tmp_path / "dataset"
    _write_dataset(src, stacks=("BC01_D0",))
    monkeypatch.setattr(C, "Z_SPACING_UM", None)
    monkeypatch.setattr(C, "SPACING_OVERRIDE_UM", None)
    monkeypatch.setattr(sys, "argv", ["p", "--src", str(src), "--data-root", str(tmp_path / "o")])
    with pytest.raises(ValueError, match="no voxel spacing"):
        P.main()
