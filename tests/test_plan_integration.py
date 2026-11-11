"""Checks that a plan works with the rest of the code (data.py and contract.py).

Run with: python -m pytest tests/test_plan_integration.py
Uses example_plan.json now; point PLAN_PATH at the real plan.json once create_plan works.
"""

from pathlib import Path

import numpy as np

from contract import (
    IGNORE_INDEX,
    IN_CHANNELS,
    NUM_CLASSES,
    ChannelIntensityStats,
    DatasetFingerprint,
    check_batch,
    load_plan,
    save_plan,
)
from data import batch_iterator, build_slices
from rule_based import create_plan

PLAN_PATH = Path(__file__).resolve().parent.parent / "example_plan.json"


def fake_cases(num_cases=2, z=4, y=600, x=600, seed=0):
    """Random stacks and labels shaped like our data, so no real images are needed."""
    rng = np.random.default_rng(seed)
    cases = {}
    for i in range(num_cases):
        image = rng.normal(100, 20, (IN_CHANNELS, z, y, x)).astype(np.float32)
        label = rng.integers(0, NUM_CLASSES, (z, y, x)).astype(np.int64)
        label[:, :20, :] = IGNORE_INDEX  # some unlabeled pixels, like the real labels
        cases[f"case{i}"] = (image, label)
    return cases


def test_plan_loads():
    plan = load_plan(PLAN_PATH)
    assert len(plan.patch_size) == 2


def test_plan_has_one_entry_per_channel():
    plan = load_plan(PLAN_PATH)
    assert len(plan.normalization_scheme) == IN_CHANNELS
    assert len(plan.use_mask_for_norm) == IN_CHANNELS


def test_plan_shapes_are_consistent():
    plan = load_plan(PLAN_PATH)
    assert len(plan.conv_kernel_sizes) == len(plan.pool_op_kernel_sizes) + 1
    for axis in range(2):
        factor = 2 ** plan.num_pool_per_axis[axis]
        assert plan.patch_size[axis] % factor == 0, "patch must be divisible by total pooling"


def test_data_py_makes_batches_from_plan():
    plan = load_plan(PLAN_PATH)
    slices = build_slices(fake_cases(), plan)
    x, y = next(batch_iterator(slices, plan, seed=0))
    check_batch(x, y)
    assert tuple(x.shape) == (plan.batch_size, IN_CHANNELS, *plan.patch_size)
    assert tuple(y.shape) == (plan.batch_size, *plan.patch_size)


def test_slices_smaller_than_patch_get_padded():
    plan = load_plan(PLAN_PATH)
    slices = build_slices(fake_cases(y=300, x=300), plan)
    x, y = next(batch_iterator(slices, plan, seed=0))
    assert tuple(x.shape[2:]) == tuple(plan.patch_size)
    assert (y == IGNORE_INDEX).any(), "padding should be marked as unlabeled"


def test_create_plan_output_works_with_data_py(tmp_path):
    """Real plan from create_plan -> save -> load -> data.py batches."""
    cases = fake_cases(num_cases=3, z=4, y=600, x=600)
    stats = ChannelIntensityStats(mean=100.0, std=20.0, median=100.0,
                                  percentile_00_5=50.0, percentile_99_5=150.0)
    fingerprint = DatasetFingerprint(
        num_stacks=len(cases),
        shapes=[list(img.shape[1:]) for img, _ in cases.values()],
        spacings=[[2.0, 0.5, 0.5]] * len(cases),
        foreground_intensity_stats=[stats] * IN_CHANNELS,
    )
    plan = create_plan(fingerprint, gpu_memory_gb=8)
    save_plan(plan, tmp_path / "plan.json")
    plan = load_plan(tmp_path / "plan.json")

    slices = build_slices(cases, plan)
    x, y = next(batch_iterator(slices, plan, seed=0))
    check_batch(x, y)
    assert tuple(x.shape) == (plan.batch_size, IN_CHANNELS, *plan.patch_size)
