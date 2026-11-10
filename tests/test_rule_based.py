"""Tests for rule_based.py. Run with: pytest tests/test_rule_based.py"""

import pytest

from contract import ChannelIntensityStats, DatasetFingerprint
from rule_based import (
    compute_median_slice_shape,
    compute_slice_shape_at_spacing,
    compute_target_spacing,
    get_in_plane,
)


def make_fingerprint(shapes, spacings):
    """A made-up fingerprint so we can test without real data."""
    stats = ChannelIntensityStats(mean=100.0, std=20.0, median=95.0,
                                  percentile_00_5=10.0, percentile_99_5=250.0)
    return DatasetFingerprint(
        num_stacks=len(shapes),
        shapes=shapes,
        spacings=spacings,
        foreground_intensity_stats=[stats, stats],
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
