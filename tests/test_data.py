import numpy as np
import pytest

from contract import IGNORE_INDEX, IN_CHANNELS, NUM_CLASSES, Plan, check_batch
from data import (augment, batch_iterator, build_slices, group_kfold_splits, normalize_stack,
                  pad_to_size, random_crop, sample_batch, stack_to_slices)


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
