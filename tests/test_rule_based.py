"""Tests for rule_based.py. Run with: pytest tests/test_rule_based.py"""

import pytest

from contract import IN_CHANNELS, ChannelIntensityStats, DatasetFingerprint
from rule_based import (
    compute_batch_size,
    compute_dataset_total_pixels,
    compute_network_topology,
    compute_patch_size_and_topology,
    estimate_vram_usage,
    reduce_patch_size_step,
    compute_median_slice_shape,
    compute_slice_shape_at_spacing,
    compute_target_spacing,
    create_plan,
    determine_normalization_scheme,
    determine_resampling_strategy,
    determine_use_mask_for_norm,
    get_in_plane,
    make_patch_divisible,
    validate_plan,
)


def make_fingerprint(shapes, spacings):
    """A made-up fingerprint so we can test without real data."""
    stats = ChannelIntensityStats(mean=100.0, std=20.0, median=95.0,
                                  percentile_00_5=10.0, percentile_99_5=250.0)
    return DatasetFingerprint(
        num_stacks=len(shapes),
        shapes=shapes,
        spacings=spacings,
        foreground_intensity_stats=[stats] * IN_CHANNELS,
    )


# A dataset that looks like ours: 5 stacks, 60 slices of 512x512, 0.5 um pixels, 2 um z-steps.
TYPICAL = make_fingerprint(
    shapes=[[60, 512, 512]] * 5,
    spacings=[[2.0, 0.5, 0.5]] * 5,
)


# --- get_in_plane -----------------------------------------------------------

def test_get_in_plane_drops_z():
    assert get_in_plane([2.0, 0.5, 0.4]) == [0.5, 0.4]


def test_get_in_plane_rejects_wrong_length():
    with pytest.raises(ValueError):
        get_in_plane([0.5, 0.5])


# --- compute_target_spacing -------------------------------------------------

def test_target_spacing_identical_stacks():
    assert compute_target_spacing(TYPICAL) == [0.5, 0.5]


def test_target_spacing_is_median_not_mean():
    # One odd stack at 2.0 um should not drag the result (mean would be 0.8).
    fp = make_fingerprint(
        shapes=[[60, 512, 512]] * 5,
        spacings=[[2.0, 0.5, 0.5]] * 4 + [[2.0, 2.0, 2.0]],
    )
    assert compute_target_spacing(fp) == [0.5, 0.5]


def test_target_spacing_ignores_z():
    fp = make_fingerprint(
        shapes=[[60, 512, 512]] * 3,
        spacings=[[1.0, 0.5, 0.5], [5.0, 0.5, 0.5], [10.0, 0.5, 0.5]],
    )
    assert compute_target_spacing(fp) == [0.5, 0.5]


# --- compute_slice_shape_at_spacing -----------------------------------------

def test_slice_shape_unchanged_at_same_spacing():
    assert compute_slice_shape_at_spacing([60, 512, 512], [2.0, 0.5, 0.5], [0.5, 0.5]) == [512, 512]


def test_slice_shape_halves_when_spacing_doubles():
    assert compute_slice_shape_at_spacing([60, 512, 512], [2.0, 0.5, 0.5], [1.0, 1.0]) == [256, 256]


def test_slice_shape_never_zero():
    assert compute_slice_shape_at_spacing([1, 1, 1], [1.0, 0.1, 0.1], [10.0, 10.0]) == [1, 1]


# --- compute_median_slice_shape ---------------------------------------------

def test_median_slice_shape_typical():
    assert compute_median_slice_shape(TYPICAL, [0.5, 0.5]) == [512, 512]


def test_median_slice_shape_mixed_sizes():
    fp = make_fingerprint(
        shapes=[[60, 256, 256], [60, 512, 512], [60, 1024, 1024]],
        spacings=[[2.0, 0.5, 0.5]] * 3,
    )
    assert compute_median_slice_shape(fp, [0.5, 0.5]) == [512, 512]


# --- short functions --------------------------------------------------------

def test_resampling_cubic_images_nearest_labels():
    r = determine_resampling_strategy()
    assert (r.order_data, r.order_seg) == (3, 0)


def test_one_normalization_entry_per_channel():
    assert determine_normalization_scheme(TYPICAL) == ["zscore"] * IN_CHANNELS
    assert determine_use_mask_for_norm(TYPICAL) == [False] * IN_CHANNELS


def test_make_patch_divisible():
    assert make_patch_divisible([512, 512], [6, 6]) == [512, 512]
    assert make_patch_divisible([600, 600], [6, 6]) == [576, 576]
    assert make_patch_divisible([30, 30], [6, 6]) == [64, 64]  # never below one multiple


def test_dataset_total_pixels():
    assert compute_dataset_total_pixels(TYPICAL, [0.5, 0.5]) == 5 * 60 * 512 * 512


# --- create_plan and validate_plan ------------------------------------------

def test_create_plan_typical():
    plan = create_plan(TYPICAL, gpu_memory_gb=8)
    assert plan.target_spacing == [0.5, 0.5]
    assert plan.patch_size == [512, 512]
    assert plan.num_pool_per_axis == [6, 6]
    assert len(plan.conv_kernel_sizes) == 7
    assert plan.batch_size >= 2


def test_create_plan_uses_target_spacing_for_patch():
    # Pixels twice as big -> after resampling to 1.0 um the slices are 256 wide.
    fp = make_fingerprint(shapes=[[60, 256, 256]] * 5, spacings=[[2.0, 1.0, 1.0]] * 5)
    plan = create_plan(fp, gpu_memory_gb=8)
    assert plan.target_spacing == [1.0, 1.0]
    assert plan.patch_size == [256, 256]


def test_validate_plan_catches_bad_patch():
    plan = create_plan(TYPICAL, gpu_memory_gb=8)
    plan.patch_size = [500, 512]
    with pytest.raises(ValueError):
        validate_plan(plan)


# --- network topology -------------------------------------------------------

def test_topology_square_512():
    t = compute_network_topology([512, 512], [0.5, 0.5])
    assert t.num_pool_per_axis == [6, 6]            # capped at MAX_POOLS_PER_AXIS
    assert t.pool_op_kernel_sizes == [[2, 2]] * 6
    assert t.conv_kernel_sizes == [[3, 3]] * 7
    assert t.patch_size == [512, 512]


def test_topology_stops_at_min_feature_map_size():
    t = compute_network_topology([32, 32], [0.5, 0.5])
    assert t.num_pool_per_axis == [3, 3]            # 32 -> 16 -> 8 -> 4


def test_topology_non_square_pixels():
    # y pixels 3x bigger than x: pool only x first, and use 1-wide kernels along y.
    t = compute_network_topology([256, 512], [1.5, 0.5])
    assert t.pool_op_kernel_sizes[0] == [1, 2]
    assert t.conv_kernel_sizes[0] == [1, 3]
    assert t.pool_op_kernel_sizes[1] == [2, 2]      # x has caught up, pool both


# --- memory, patch size, batch size -----------------------------------------

def test_vram_grows_with_batch_and_patch():
    t = compute_network_topology([512, 512], [0.5, 0.5])
    assert estimate_vram_usage([512, 512], t, 4) > estimate_vram_usage([512, 512], t, 2)
    small = compute_network_topology([256, 256], [0.5, 0.5])
    assert estimate_vram_usage([256, 256], small, 2) < estimate_vram_usage([512, 512], t, 2)


def test_reduce_patch_step_shrinks_largest_ratio_axis():
    assert reduce_patch_size_step([512, 512], [512, 1024], [6, 6]) == [448, 512]


def test_patch_fits_on_big_gpu():
    t = compute_patch_size_and_topology([512, 512], [0.5, 0.5], gpu_memory_gb=12)
    assert t.patch_size == [512, 512]


def test_patch_shrinks_on_small_gpu():
    t = compute_patch_size_and_topology([512, 512], [0.5, 0.5], gpu_memory_gb=1)
    assert t.patch_size[0] < 512 or t.patch_size[1] < 512
    for axis in range(2):
        assert t.patch_size[axis] % 2 ** t.num_pool_per_axis[axis] == 0


def test_impossible_gpu_raises():
    with pytest.raises(ValueError):
        compute_patch_size_and_topology([512, 512], [0.5, 0.5], gpu_memory_gb=0.001)


def test_batch_size_grows_with_gpu_memory():
    t = compute_network_topology([512, 512], [0.5, 0.5])
    total = compute_dataset_total_pixels(TYPICAL, [0.5, 0.5])
    assert compute_batch_size([512, 512], t, 12, total) > compute_batch_size([512, 512], t, 4, total)


def test_batch_size_capped_by_dataset():
    # TYPICAL has 300 slices; 5% of that is 15 patches, no matter how big the GPU.
    t = compute_network_topology([512, 512], [0.5, 0.5])
    total = compute_dataset_total_pixels(TYPICAL, [0.5, 0.5])
    assert compute_batch_size([512, 512], t, 80, total) == 15


def test_batch_size_never_below_two():
    t = compute_network_topology([512, 512], [0.5, 0.5])
    assert compute_batch_size([512, 512], t, 12, dataset_total_pixels=512 * 512) == 2
