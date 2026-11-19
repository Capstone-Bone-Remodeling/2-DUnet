import json

import numpy as np
import pytest
import tifffile

from contract import IGNORE_INDEX, IN_CHANNELS, NUM_CLASSES, Plan, check_batch
from data import (augment, batch_iterator, build_slices, data_root, group_kfold_splits,
                  load_case, load_dataset, normalize_stack, pad_to_size, random_crop, read_tiff,
                  sample_batch, stack_to_slices)


def make_plan(patch_size=(32, 32), batch_size=4):
    return Plan(target_spacing=[1.0, 1.0], patch_size=list(patch_size), batch_size=batch_size,
                num_pool_per_axis=[3, 3], pool_op_kernel_sizes=[[2, 2]] * 3,
                conv_kernel_sizes=[[3, 3]] * 4, normalization_scheme=["zscore"] * IN_CHANNELS,
                use_mask_for_norm=[False] * IN_CHANNELS)


def make_case(z=5, y=48, x=40, seed=0):
    """Fake stack (C, Z, Y, X) with a bright square 'cavity' labeled 1."""
    rng = np.random.default_rng(seed)
    image = rng.normal(100, 10, (IN_CHANNELS, z, y, x)).astype(np.float32)
    label = np.zeros((z, y, x), np.int64)
    label[:, 10:20, 10:20] = 1
    image[:, :, 10:20, 10:20] += 50
    return image, label


def test_normalize_stack_zscore_per_channel():
    image, _ = make_case()
    out = normalize_stack(image, ["zscore"] * IN_CHANNELS, [False] * IN_CHANNELS)
    assert out.dtype == np.float32 and out.shape == image.shape
    for c in range(IN_CHANNELS):
        assert abs(out[c].mean()) < 1e-4 and abs(out[c].std() - 1) < 1e-3


def test_normalize_stack_mask_keeps_zeros():
    image, _ = make_case()
    image[:, 0] = 0  # empty top slice
    out = normalize_stack(image, ["zscore"] * IN_CHANNELS, [True] * IN_CHANNELS)
    assert np.all(out[:, 0] == 0)


def test_stack_to_slices_shapes():
    image, label = make_case(z=5)
    slices = stack_to_slices(image, label, "case0")
    assert len(slices) == 5
    assert slices[0].image.shape == (IN_CHANNELS, 48, 40) and slices[0].label.shape == (48, 40)
    assert [s.z for s in slices] == list(range(5))


def test_stack_to_slices_broadcasts_2d_label():
    image, label = make_case(z=3)
    slices = stack_to_slices(image, label[0], "case0")
    assert all(np.array_equal(s.label, label[0]) for s in slices)


def test_stack_to_slices_rejects_mismatch():
    image, label = make_case()
    with pytest.raises(ValueError):
        stack_to_slices(image, label[:, :10], "case0")


def test_pad_to_size_uses_ignore_index():
    image = np.ones((IN_CHANNELS, 10, 10), np.float32)
    label = np.zeros((10, 10), np.int64)
    image, label = pad_to_size(image, label, [16, 12])
    assert image.shape == (IN_CHANNELS, 16, 12) and label.shape == (16, 12)
    assert np.all(label[10:] == IGNORE_INDEX) and np.all(image[:, 10:] == 0)


def test_random_crop_forced_foreground_hits_cavity():
    image, label = make_case()
    s = stack_to_slices(image, label, "c")[0]
    rng = np.random.default_rng(0)
    for _ in range(20):
        _, patch_label = random_crop(s.image, s.label, [16, 16], True, rng)
        assert patch_label.shape == (16, 16) and (patch_label == 1).any()


def test_augment_keeps_shapes_and_label_values():
    image, label = make_case()
    s = stack_to_slices(image, label, "c")[0]
    img, lab = random_crop(s.image, s.label, [32, 32], False, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for _ in range(10):
        a_img, a_lab = augment(img, lab, rng)
        assert a_img.shape == img.shape and a_img.dtype == np.float32
        assert set(np.unique(a_lab)) <= set(np.unique(lab))
        assert (a_lab == 1).sum() == (lab == 1).sum()  # flips/rotations move pixels, never drop them


def test_sample_batch_passes_contract():
    plan = make_plan()
    image, label = make_case()
    slices = build_slices({"c0": (image, label)}, plan)
    x, y = sample_batch(slices, plan, np.random.default_rng(0))
    check_batch(x, y)
    assert tuple(x.shape) == (plan.batch_size, IN_CHANNELS, *plan.patch_size)
    assert int(y.max()) < NUM_CLASSES


def test_batch_iterator_is_reproducible():
    plan = make_plan()
    slices = build_slices({"c0": make_case()}, plan)
    x1, y1 = next(batch_iterator(slices, plan, seed=7))
    x2, y2 = next(batch_iterator(slices, plan, seed=7))
    assert (x1 == x2).all() and (y1 == y2).all()


def test_group_kfold_splits_keeps_groups_together():
    groups = {"a1": "cav1", "a2": "cav1", "b1": "cav2", "c1": "cav3"}
    splits = group_kfold_splits(groups)
    assert len(splits) == 3
    assert splits[0] == {"train": ["b1", "c1"], "val": ["a1", "a2"]}
    for split in splits:
        assert not set(split["train"]) & set(split["val"])


# --- loading from disk (synthetic TIFFs written to a temp folder) ---

def write_case(root, name, z=4, y=24, x=20, axes="ZCYX", cavity=None):
    """Write imagesTr/<name>.tif + labelsTr/<name>.tif the way the export script does."""
    image, label = make_case(z=z, y=y, x=x)                    # (C, Z, Y, X), (Z, Y, X)
    (root / "imagesTr").mkdir(parents=True, exist_ok=True)
    (root / "labelsTr").mkdir(parents=True, exist_ok=True)
    stored = image.astype(np.uint8)
    if axes == "ZCYX":
        stored = stored.transpose(1, 0, 2, 3)
    imagej = axes == "ZCYX"                                     # ImageJ only stores ...ZC... order
    tifffile.imwrite(root / "imagesTr" / f"{name}.tif", stored, imagej=imagej, metadata={"axes": axes},
                     photometric="minisblack")
    tifffile.imwrite(root / "labelsTr" / f"{name}.tif", label.astype(np.uint8), imagej=True,
                     metadata={"axes": "ZYX"})
    return image.astype(np.uint8), label


@pytest.mark.parametrize("axes", ["ZCYX", "CZYX"])
def test_load_case_returns_czyx(tmp_path, axes):
    image, label = write_case(tmp_path, "c0", axes=axes)
    loaded_image, loaded_label = load_case(tmp_path / "imagesTr" / "c0.tif", tmp_path / "labelsTr" / "c0.tif")
    assert loaded_image.shape == (IN_CHANNELS, 4, 24, 20)
    assert np.array_equal(loaded_image, image)                  # channel 0 stays channel 0
    assert loaded_label.dtype == np.int64 and np.array_equal(loaded_label, label)


def test_read_tiff_adds_missing_axes(tmp_path):
    tifffile.imwrite(tmp_path / "one.tif", np.zeros((24, 20), np.uint8))
    assert read_tiff(tmp_path / "one.tif", "ZYX").shape == (1, 24, 20)


def test_load_case_rejects_shape_mismatch(tmp_path):
    write_case(tmp_path, "a", z=4)
    write_case(tmp_path, "b", z=5)
    with pytest.raises(ValueError):
        load_case(tmp_path / "imagesTr" / "a.tif", tmp_path / "labelsTr" / "b.tif")


def test_load_case_rejects_unknown_label_values(tmp_path):
    write_case(tmp_path, "c0")
    tifffile.imwrite(tmp_path / "labelsTr" / "c0.tif", np.full((4, 24, 20), NUM_CLASSES, np.uint8),
                     imagej=True, metadata={"axes": "ZYX"})
    with pytest.raises(ValueError):
        load_case(tmp_path / "imagesTr" / "c0.tif", tmp_path / "labelsTr" / "c0.tif")


def test_load_dataset_groups_by_cavity(tmp_path):
    for name in ("D0_BC8", "D2_BC8", "D0_BC12"):
        write_case(tmp_path, name)
    (tmp_path / "dataset.json").write_text(json.dumps(
        {"cases": {"D0_BC8": {"cavity": "BC8"}, "D2_BC8": {"cavity": "BC8"}, "D0_BC12": {"cavity": "BC12"}}}))
    cases, groups = load_dataset(tmp_path)
    assert sorted(cases) == ["D0_BC12", "D0_BC8", "D2_BC8"]
    assert groups == {"D0_BC12": "BC12", "D0_BC8": "BC8", "D2_BC8": "BC8"}
    folds = group_kfold_splits(groups)
    assert {"val": ["D0_BC8", "D2_BC8"], "train": ["D0_BC12"]} in folds   # D0 and D2 stay together


def test_load_dataset_subset_and_pipeline(tmp_path):
    for name in ("a", "b"):
        write_case(tmp_path, name)
    cases, groups = load_dataset(tmp_path, case_ids=["b"])
    assert list(cases) == ["b"] and groups == {"b": "b"}       # no dataset.json: own group
    plan = make_plan(patch_size=(16, 16), batch_size=2)
    x, y = sample_batch(build_slices(cases, plan), plan, np.random.default_rng(0))
    check_batch(x, y)


def test_load_dataset_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("UNET_DATA_ROOT", raising=False)
    with pytest.raises(ValueError):
        data_root()
    monkeypatch.setenv("UNET_DATA_ROOT", str(tmp_path))
    assert data_root() == tmp_path
    write_case(tmp_path, "a")
    (tmp_path / "labelsTr" / "a.tif").unlink()
    with pytest.raises(ValueError):
        load_dataset()                                          # image without label
    with pytest.raises(ValueError):
        load_dataset(tmp_path, case_ids=["missing"])
