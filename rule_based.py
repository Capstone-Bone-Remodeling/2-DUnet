"""Rule-based parameter planning for the 2D U-Net (nnU-Net 2D configuration style).

Turns a DatasetFingerprint into a Plan. Location in repo: rule_based.py (top level).

The model trains on individual 2D z-slices taken from each two-photon z-stack, with
2 input channels per slice (channel 0 = dye 1 day 0, channel 1 = dye 2 day 2).

Conventions:
- The fingerprint describes the original 3D stacks: shapes [Z, Y, X], spacing [z, y, x] in µm.
- Everything this module outputs is 2D / in-plane: shapes [Y, X], spacing [y, x] in µm.
- All functions are pure: no file I/O, no global state.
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
MIN_PATCH_SIZE = 64               # smallest useful patch per axis; TODO(team): confirm vs cavity size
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
    return ResamplingConfig(order_data=3, order_seg=0)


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
      - its current spacing <= spacing_ratio * the finest current spacing,
      - it has been pooled fewer than max_pools_per_axis times.
    Conv kernel is 1 on an axis still > spacing_ratio coarser than the finest, else 3.
    After pooling, the pooled axes' spacing doubles and size halves.
    With square pixels this reduces to: pool both axes until the smaller one hits the minimum.

    Example: [512, 512] at [0.5, 0.5] -> 6 pools per axis, 7 stages of [3, 3] kernels.
    """
    sizes = list(patch_size_yx)
    spacing = list(target_spacing_yx)
    num_pools = [0, 0]
    pool_kernels: list[list[int]] = []
    conv_kernels: list[list[int]] = []

    while True:
        finest = min(spacing)
        conv_kernels.append([3 if sp <= spacing_ratio * finest else 1 for sp in spacing])
        pool = [
            2 if (sizes[a] // 2 >= min_feature_map_size
                  and spacing[a] <= spacing_ratio * finest
                  and num_pools[a] < max_pools_per_axis) else 1
            for a in range(2)
        ]
        if pool == [1, 1]:
            break  # no axis can be pooled: this stage is the bottleneck
        pool_kernels.append(pool)
        for a in range(2):
            if pool[a] == 2:
                sizes[a] //= 2
                spacing[a] *= 2
                num_pools[a] += 1

    patch = make_patch_divisible(patch_size_yx, num_pools)
    return NetworkTopology(num_pools, pool_kernels, conv_kernels, patch)


def make_patch_divisible(patch_size_yx: list[int], num_pool_per_axis: list[int]) -> list[int]:
    """Round each axis down to a multiple of 2 ** num_pool_per_axis[axis] (never below one multiple).

    Example: 600 pixels with 6 pools (factor 64) -> 576.
    """
    out = []
    for size, n_pools in zip(patch_size_yx, num_pool_per_axis):
        factor = 2 ** n_pools
        out.append(max(factor, (size // factor) * factor))
    return out


# ---------------------------------------------------------------------------
# 4. Patch size (iterative with GPU memory)
# ---------------------------------------------------------------------------

# Memory model constants (rough; see gpu_memory_budget for calibration)
BYTES_PER_VALUE = 4                  # float32
ACTIVATION_TENSORS_PER_STAGE = 13    # encoder 2 x (conv, norm, act) + decoder upsample, concat, 2 x 3
USABLE_GPU_FRACTION = 0.85           # leave room for CUDA / PyTorch overhead
MEMORY_CALIBRATION_FACTOR = 1.0      # TODO(team): measured / estimated, see gpu_memory_budget


def stage_features(num_stages: int) -> list[int]:
    """Feature count per stage: BASE_NUM_FEATURES doubling each stage, capped at MAX_NUM_FEATURES."""
    return [min(BASE_NUM_FEATURES * 2 ** i, MAX_NUM_FEATURES) for i in range(num_stages)]


def estimate_parameter_count(topology: NetworkTopology,
                             num_input_channels: int = IN_CHANNELS,
                             num_classes: int = NUM_CLASSES) -> int:
    """Approximate number of weights in the U-Net described by the topology."""
    feats = stage_features(len(topology.conv_kernel_sizes))
    total = 0
    in_ch = num_input_channels
    for i, (f, k) in enumerate(zip(feats, topology.conv_kernel_sizes)):
        k_area = k[0] * k[1]
        total += k_area * in_ch * f + k_area * f * f           # encoder: 2 convs
        if i > 0:                                              # decoder at the level above
            f_up = feats[i - 1]
            k_up = topology.conv_kernel_sizes[i - 1]
            p = topology.pool_op_kernel_sizes[i - 1]
            total += p[0] * p[1] * f * f_up                    # transposed conv
            total += k_up[0] * k_up[1] * (2 * f_up * f_up + f_up * f_up)  # 2 convs after concat
        in_ch = f
    total += feats[0] * num_classes                            # 1x1 output conv
    return int(total)


def estimate_vram_usage(
    patch_size_yx: list[int],
    topology: NetworkTopology,
    batch_size: int,
    num_input_channels: int = IN_CHANNELS,
    num_classes: int = NUM_CLASSES,
) -> float:
    """Approximate GPU memory (bytes) for one training step.

    Activations: for each stage, feature-map pixels * features * ACTIVATION_TENSORS_PER_STAGE,
    times batch_size. Parameters: weights + gradients + SGD momentum (3 copies).
    This is a rough model: multiply by MEMORY_CALIBRATION_FACTOR after measuring on our GPU.
    """
    feats = stage_features(len(topology.conv_kernel_sizes))
    size_y, size_x = patch_size_yx
    activation_values = 0
    for i, f in enumerate(feats):
        activation_values += size_y * size_x * f
        if i < len(topology.pool_op_kernel_sizes):
            size_y //= topology.pool_op_kernel_sizes[i][0]
            size_x //= topology.pool_op_kernel_sizes[i][1]
    activations = activation_values * ACTIVATION_TENSORS_PER_STAGE * BYTES_PER_VALUE * batch_size
    parameters = estimate_parameter_count(topology, num_input_channels, num_classes) * BYTES_PER_VALUE * 3
    return float((activations + parameters) * MEMORY_CALIBRATION_FACTOR)


def gpu_memory_budget(gpu_memory_gb: float) -> float:
    """Bytes of GPU memory the training step may use.

    TODO(team): calibrate. Run one training step at a known patch and batch size, read
    torch.cuda.max_memory_allocated(), and set
    MEMORY_CALIBRATION_FACTOR = measured / estimate_vram_usage(same patch, topology, batch).
    """
    if gpu_memory_gb <= 0:
        raise ValueError("gpu_memory_gb must be positive")
    return gpu_memory_gb * 1024 ** 3 * USABLE_GPU_FRACTION


def reduce_patch_size_step(patch_size_yx: list[int], median_shape_yx: list[int],
                           num_pool_per_axis: list[int]) -> list[int]:
    """Shrink the axis with the largest patch_size / median_shape ratio by one step.

    One step is that axis's divisibility factor (2 ** pools), so the patch stays valid.
    Example: [512, 512] with 6 pools each -> [448, 512].
    """
    ratios = [p / m for p, m in zip(patch_size_yx, median_shape_yx)]
    axis = int(np.argmax(ratios))
    step = 2 ** num_pool_per_axis[axis]
    new = list(patch_size_yx)
    new[axis] = max(step, new[axis] - step)
    return new


def compute_patch_size_and_topology(
    median_shape_yx: list[int],
    target_spacing_yx: list[float],
    gpu_memory_gb: float,
) -> NetworkTopology:
    """Start with patch = median slice shape (nnU-Net 2D aims to fit a whole slice), then loop:
    compute topology -> estimate memory at MIN_BATCH_SIZE -> if over budget, reduce and repeat.
    Returns the final topology (its patch_size field is the final patch size).
    Raises ValueError if the patch would have to shrink below MIN_PATCH_SIZE (or the
    median slice size, if slices are smaller than that).
    """
    budget = gpu_memory_budget(gpu_memory_gb)
    patch = list(median_shape_yx)
    while True:
        topology = compute_network_topology(patch, target_spacing_yx)
        if estimate_vram_usage(topology.patch_size, topology, MIN_BATCH_SIZE) <= budget:
            return topology
        smaller = reduce_patch_size_step(topology.patch_size, median_shape_yx,
                                         topology.num_pool_per_axis)
        too_small = any(new < min(MIN_PATCH_SIZE, m) for new, m in zip(smaller, median_shape_yx))
        if smaller == topology.patch_size or too_small:
            raise ValueError(f"no patch of at least {MIN_PATCH_SIZE} pixels fits in "
                             f"{gpu_memory_gb} GB of GPU memory")
        logger.info("patch %s too big for GPU, trying %s", topology.patch_size, smaller)
        patch = smaller


# ---------------------------------------------------------------------------
# 5. Batch size
# ---------------------------------------------------------------------------

def compute_dataset_total_pixels(
    fingerprint: DatasetFingerprint, target_spacing_yx: list[float]
) -> int:
    """Sum over stacks of Z * Y * X after in-plane resampling (every slice counts)."""
    total = 0
    for shape, spacing in zip(fingerprint.shapes, fingerprint.spacings):
        y, x = compute_slice_shape_at_spacing(shape, spacing, target_spacing_yx)
        total += shape[0] * y * x
    return int(total)


def compute_batch_size(
    patch_size_yx: list[int],
    topology: NetworkTopology,
    gpu_memory_gb: float,
    dataset_total_pixels: int,
    max_batch_size: int = 256,
) -> int:
    """Largest batch that fits memory, but at least MIN_BATCH_SIZE and at most
    MAX_BATCH_FRACTION_OF_DATASET * dataset_total_pixels / prod(patch_size_yx).

    Expect values in the tens for 2D, unlike 3D.
    """
    budget = gpu_memory_budget(gpu_memory_gb)
    batch = MIN_BATCH_SIZE
    while batch < max_batch_size and estimate_vram_usage(patch_size_yx, topology, batch + 1) <= budget:
        batch += 1
    patch_pixels = patch_size_yx[0] * patch_size_yx[1]
    dataset_cap = int(MAX_BATCH_FRACTION_OF_DATASET * dataset_total_pixels / patch_pixels)
    result = max(MIN_BATCH_SIZE, min(batch, dataset_cap))
    logger.info("batch size: memory allows %d, dataset cap %d -> %d", batch, dataset_cap, result)
    return result


# ---------------------------------------------------------------------------
# 6. Normalization
# ---------------------------------------------------------------------------

def determine_normalization_scheme(fingerprint: DatasetFingerprint) -> list[str]:
    """One scheme per channel (IN_CHANNELS entries). For two-photon microscopy: "zscore".

    Important for preprocessing: compute mean/std per channel over the WHOLE STACK, not
    per slice. Near-empty slices at the top/bottom of a stack have tiny std and would be
    blown up by per-slice normalization.
    """
    return ["zscore"] * IN_CHANNELS


def determine_use_mask_for_norm(fingerprint: DatasetFingerprint) -> list[bool]:
    """True only if cropping to the nonzero region shrinks images substantially (nnU-Net: >25%).

    If the fingerprint has no cropping statistics, return False for every channel and
    log a warning.
    """
    # DatasetFingerprint has no cropping statistics yet, so we cannot apply the >25% rule.
    logger.warning("fingerprint has no cropping statistics; use_mask_for_norm = False")
    return [False] * IN_CHANNELS


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

def create_plan(fingerprint: DatasetFingerprint, gpu_memory_gb: float) -> Plan:
    """Run steps 1-6 in order and assemble the Plan. Calls validate_plan before returning.

    Resampling orders from determine_resampling_strategy() go into
    plan.resampling_order_data and plan.resampling_order_seg.

    gpu_memory_gb: memory of the GPU that will train the model, e.g. 8 or 12.
    """
    target_spacing = compute_target_spacing(fingerprint)
    median_shape = compute_median_slice_shape(fingerprint, target_spacing)
    resampling = determine_resampling_strategy()

    topology = compute_patch_size_and_topology(median_shape, target_spacing, gpu_memory_gb)
    total_pixels = compute_dataset_total_pixels(fingerprint, target_spacing)
    batch_size = compute_batch_size(topology.patch_size, topology, gpu_memory_gb, total_pixels)

    plan = Plan(
        target_spacing=target_spacing,
        patch_size=topology.patch_size,
        batch_size=batch_size,
        num_pool_per_axis=topology.num_pool_per_axis,
        pool_op_kernel_sizes=topology.pool_op_kernel_sizes,
        conv_kernel_sizes=topology.conv_kernel_sizes,
        normalization_scheme=determine_normalization_scheme(fingerprint),
        use_mask_for_norm=determine_use_mask_for_norm(fingerprint),
        resampling_order_data=resampling.order_data,
        resampling_order_seg=resampling.order_seg,
    )
    validate_plan(plan)
    logger.info("plan: %s", plan)
    return plan


def validate_plan(plan: Plan) -> None:
    """Raise ValueError if the plan is inconsistent. Checks:
    - patch_size has 2 entries and is divisible by 2 ** num_pool_per_axis on each axis
    - every kernel list entry has 2 values
    - len(conv_kernel_sizes) == len(pool_op_kernel_sizes) + 1
    - product of pool kernels per axis == 2 ** num_pool_per_axis
    - batch_size >= MIN_BATCH_SIZE
    - one normalization / use_mask_for_norm entry per channel (IN_CHANNELS)
    """
    problems = []
    if len(plan.patch_size) != 2 or len(plan.num_pool_per_axis) != 2:
        problems.append("patch_size and num_pool_per_axis must have 2 entries [y, x]")
    else:
        for axis in range(2):
            factor = 2 ** plan.num_pool_per_axis[axis]
            if plan.patch_size[axis] % factor:
                problems.append(f"patch_size[{axis}]={plan.patch_size[axis]} not divisible by {factor}")
    for k in plan.pool_op_kernel_sizes + plan.conv_kernel_sizes:
        if len(k) != 2:
            problems.append(f"kernel {k} must have 2 values")
    if len(plan.conv_kernel_sizes) != len(plan.pool_op_kernel_sizes) + 1:
        problems.append("need exactly one more conv kernel entry than pooling entries")
    if len(plan.num_pool_per_axis) == 2 and all(len(k) == 2 for k in plan.pool_op_kernel_sizes):
        for axis in range(2):
            product = int(np.prod([k[axis] for k in plan.pool_op_kernel_sizes]))
            if product != 2 ** plan.num_pool_per_axis[axis]:
                problems.append(f"pool kernels on axis {axis} multiply to {product}, "
                                f"expected {2 ** plan.num_pool_per_axis[axis]}")
    if plan.batch_size < MIN_BATCH_SIZE:
        problems.append(f"batch_size {plan.batch_size} < {MIN_BATCH_SIZE}")
    if len(plan.normalization_scheme) != IN_CHANNELS or len(plan.use_mask_for_norm) != IN_CHANNELS:
        problems.append(f"need one normalization and use_mask entry per channel ({IN_CHANNELS})")
    if problems:
        raise ValueError("invalid plan:\n  " + "\n  ".join(problems))
