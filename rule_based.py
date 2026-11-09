"""Rule-based parameter planning for the 2D U-Net (nnU-Net 2D configuration style).

Turns a DatasetFingerprint into a Plan. Location in repo: rule_based.py (top level).

The model trains on individual 2D z-slices taken from each two-photon z-stack, with
2 input channels per slice (channel 0 = dye 1 day 0, channel 1 = dye 2 day 2).

Conventions:
- The fingerprint describes the original 3D stacks: shapes [Z, Y, X], spacing [z, y, x] in µm.
- Everything this module outputs is 2D / in-plane: shapes [Y, X], spacing [y, x] in µm.
- All functions are pure: no file I/O, no global state.
Every function below raises NotImplementedError until it is written.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from contract import (
    BASE_NUM_FEATURES,
    IGNORE_INDEX,
    IN_CHANNELS,
    MAX_NUM_FEATURES,
    NUM_CLASSES,
    DatasetFingerprint,
    Plan,
)

logger = logging.getLogger(__name__)

# Default thresholds (commonly cited nnU-Net v1 values; verify against paper/code).
POOLING_SPACING_RATIO = 2.0       # don't pool / use 3-kernels on an axis this much coarser than the other
MIN_FEATURE_MAP_SIZE = 4          # stop pooling an axis below this many pixels
MAX_POOLS_PER_AXIS = 6            # 2D nets can go one level deeper than 3D in practice
MIN_BATCH_SIZE = 2
MAX_BATCH_FRACTION_OF_DATASET = 0.05
IN_PLANE_AXES = (1, 2)            # indices of y and x in the fingerprint's [z, y, x] lists


# ---------------------------------------------------------------------------
# Helper result types (local to this module)
# ---------------------------------------------------------------------------

@dataclass
class ResamplingConfig:
    """How preprocessing should resample each slice.

    NOTE: if the Plan in contract.py has no field for this, propose adding one at the team sync.
    """
    order_data: int   # interpolation order for images (3 = cubic)
    order_seg: int    # interpolation order for labels (0 = nearest)


@dataclass
class NetworkTopology:
    num_pool_per_axis: list[int]            # [y, x]
    pool_op_kernel_sizes: list[list[int]]   # one [y, x] per pooling stage
    conv_kernel_sizes: list[list[int]]      # one [y, x] per resolution stage (= num pools + 1)
    patch_size: list[int]                   # [Y, X], divisible by the pooling factors


# ---------------------------------------------------------------------------
# 1. Target spacing (in-plane only)
# ---------------------------------------------------------------------------

def get_in_plane(values: list) -> list:
    """Return the [y, x] part of a [z, y, x] list.

    Example: get_in_plane([2.0, 0.5, 0.5]) -> [0.5, 0.5]
    """
    if len(values) != 3:
        raise ValueError(f"expected a [z, y, x] list of length 3, got {values}")
    return [values[IN_PLANE_AXES[0]], values[IN_PLANE_AXES[1]]]


def compute_target_spacing(fingerprint: DatasetFingerprint) -> list[float]:
    """Median in-plane spacing across all stacks. Returns [y, x] in µm.

    z spacing is ignored: slices are never resampled along z in the 2D configuration.
    """
    if not fingerprint.spacings:
        raise ValueError("fingerprint has no spacings")
    in_plane = np.array([get_in_plane(s) for s in fingerprint.spacings], dtype=float)  # (n_stacks, 2)
    if np.any(in_plane <= 0):
        raise ValueError("all spacings must be positive")
    target = np.median(in_plane, axis=0)  # median of each column: y, then x
    logger.info("target spacing [y, x] = %s um", target.tolist())
    return [float(target[0]), float(target[1])]


def compute_slice_shape_at_spacing(
    shape_zyx: list[int], spacing_zyx: list[float], target_spacing_yx: list[float]
) -> list[int]:
    """In-plane shape [Y, X] a stack's slices would have after resampling (rounded).

    Physical size stays the same: pixels * spacing = new_pixels * target_spacing.
    Example: 512 pixels at 0.5 um resampled to 1.0 um -> 256 pixels.
    """
    shape_yx = np.array(get_in_plane(shape_zyx), dtype=float)
    spacing_yx = np.array(get_in_plane(spacing_zyx), dtype=float)
    target = np.array(target_spacing_yx, dtype=float)
    new_shape = np.round(shape_yx * spacing_yx / target).astype(int)
    new_shape = np.maximum(new_shape, 1)  # never shrink an axis to 0 pixels
    return [int(new_shape[0]), int(new_shape[1])]


def compute_median_slice_shape(
    fingerprint: DatasetFingerprint, target_spacing_yx: list[float]
) -> list[int]:
    """Median over all stacks of compute_slice_shape_at_spacing(...). Returns [Y, X]."""
    if len(fingerprint.shapes) != len(fingerprint.spacings):
        raise ValueError("fingerprint.shapes and fingerprint.spacings have different lengths")
    shapes = np.array(
        [
            compute_slice_shape_at_spacing(shape, spacing, target_spacing_yx)
            for shape, spacing in zip(fingerprint.shapes, fingerprint.spacings)
        ]
    )  # (n_stacks, 2)
    median = np.round(np.median(shapes, axis=0)).astype(int)
    logger.info("median slice shape [Y, X] at target spacing = %s", median.tolist())
    return [int(median[0]), int(median[1])]


# ---------------------------------------------------------------------------
# 2. Resampling strategy
# ---------------------------------------------------------------------------

def determine_resampling_strategy() -> ResamplingConfig:
    """Cubic (order 3) for images, nearest neighbor (order 0) for labels, in-plane only.

    Kept as a function so preprocessing reads the choice from the Plan instead of
    hardcoding it.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Network topology
# ---------------------------------------------------------------------------

def compute_network_topology(
    patch_size_yx: list[int],
    target_spacing_yx: list[float],
    min_feature_map_size: int = MIN_FEATURE_MAP_SIZE,
    max_pools_per_axis: int = MAX_POOLS_PER_AXIS,
    spacing_ratio: float = POOLING_SPACING_RATIO,
) -> NetworkTopology:
    """Decide pooling and conv kernels stage by stage, for y and x.

    At each stage, an axis is pooled (kernel 2) only if:
      - its current feature-map size // 2 >= min_feature_map_size,
      - its current spacing <= spacing_ratio * the other axis's current spacing,
      - it has been pooled fewer than max_pools_per_axis times.
    Conv kernels are [3, 3] unless one axis is > spacing_ratio coarser (then 1 on that axis).
    With square pixels this reduces to: pool both axes until the smaller one hits the minimum.
    Calls make_patch_divisible at the end.
    """
    raise NotImplementedError


def make_patch_divisible(patch_size_yx: list[int], num_pool_per_axis: list[int]) -> list[int]:
    """Round each axis down to a multiple of 2 ** num_pool_per_axis[axis] (never below one multiple)."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 4. Patch size (iterative with GPU memory)
# ---------------------------------------------------------------------------

def estimate_vram_usage(
    patch_size_yx: list[int],
    topology: NetworkTopology,
    batch_size: int,
    num_input_channels: int = IN_CHANNELS,
    num_classes: int = NUM_CLASSES,
) -> float:
    """Approximate memory cost of one training step.

    Simple proxy: sum over stages of (feature-map pixels * num_features), with features
    starting at BASE_NUM_FEATURES (32) and doubling per stage up to
    MAX_NUM_FEATURES (512 for 2D in nnU-Net), times batch_size.
    Returned in arbitrary units; compare against gpu_memory_budget().
    """
    raise NotImplementedError


def gpu_memory_budget(gpu_memory_gb: float) -> float:
    """Convert GPU VRAM into the same units as estimate_vram_usage.

    TODO(team): calibrate by measuring real peak memory for one known patch size and
    batch size on our GPU.
    """
    raise NotImplementedError


def reduce_patch_size_step(patch_size_yx: list[int], median_shape_yx: list[int]) -> list[int]:
    """Shrink the axis with the largest patch_size / median_shape ratio by one step."""
    raise NotImplementedError


def compute_patch_size_and_topology(
    median_shape_yx: list[int],
    target_spacing_yx: list[float],
    gpu_memory_gb: float,
) -> NetworkTopology:
    """Start with patch = median slice shape (nnU-Net 2D aims to fit a whole slice), then loop:
    compute topology -> estimate memory at MIN_BATCH_SIZE -> if over budget, reduce and repeat.
    Returns the final topology (its patch_size field is the final patch size).
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 5. Batch size
# ---------------------------------------------------------------------------

def compute_dataset_total_pixels(
    fingerprint: DatasetFingerprint, target_spacing_yx: list[float]
) -> int:
    """Sum over stacks of Z * Y * X after in-plane resampling (every slice counts)."""
    raise NotImplementedError


def compute_batch_size(
    patch_size_yx: list[int],
    topology: NetworkTopology,
    gpu_memory_gb: float,
    dataset_total_pixels: int,
) -> int:
    """Largest batch that fits memory, but at least MIN_BATCH_SIZE and at most
    MAX_BATCH_FRACTION_OF_DATASET * dataset_total_pixels / prod(patch_size_yx).

    Expect values in the tens for 2D, unlike 3D.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 6. Normalization
# ---------------------------------------------------------------------------

def determine_normalization_scheme(fingerprint: DatasetFingerprint) -> list[str]:
    """One scheme per channel (IN_CHANNELS entries). For two-photon microscopy: "zscore".

    Important for preprocessing: compute mean/std per channel over the WHOLE STACK, not
    per slice. Near-empty slices at the top/bottom of a stack have tiny std and would be
    blown up by per-slice normalization.
    """
    raise NotImplementedError


def determine_use_mask_for_norm(fingerprint: DatasetFingerprint) -> list[bool]:
    """True only if cropping to the nonzero region shrinks images substantially (nnU-Net: >25%).

    If the fingerprint has no cropping statistics, return False for every channel and
    log a warning.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

def create_plan(fingerprint: DatasetFingerprint, gpu_memory_gb: float) -> Plan:
    """Run steps 1-6 in order and assemble the Plan. Calls validate_plan before returning.

    Resampling orders from determine_resampling_strategy() go into
    plan.resampling_order_data and plan.resampling_order_seg.
    """
    raise NotImplementedError


def validate_plan(plan: Plan) -> None:
    """Raise ValueError if the plan is inconsistent. Checks:
    - patch_size has 2 entries and is divisible by 2 ** num_pool_per_axis on each axis
    - every kernel list entry has 2 values
    - len(conv_kernel_sizes) == len(pool_op_kernel_sizes) + 1
    - product of pool kernels per axis == 2 ** num_pool_per_axis
    - batch_size >= MIN_BATCH_SIZE
    - one normalization / use_mask_for_norm entry per channel (IN_CHANNELS)
    """
    raise NotImplementedError
