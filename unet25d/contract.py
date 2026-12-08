"""contract.py: fixed parameters, tensor shapes and axis order.

Every team module imports this file and nothing else from the project. It holds
nnU-Net's *fixed* parameters (Isensee et al. 2021, Methods, "Fixed parameters"):
the architecture template, optimizer, loss and schedule. Rule-based parameters
(topology, patch size, batch size, splits) are derived by plan.py and live in
plan.json.

Design choices
--------------
* Shapes are written as tuples of axis letters so they can be checked, not just read:
  K = slice (depth) index, 0 = tissue surface; C = dye; H, W = image rows, columns.
* OPEN items (raw axis order, specimen grouping, test set) default to None and are
  read through `require()`, which fails with an explicit message instead of letting
  code guess.
* Tensors cross module boundaries as float32 images and int64 targets (what
  torch's cross-entropy expects); files on disk store labels as uint8.
"""
from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------- labels and data
NUM_CLASSES = 2              # 0 = not cavity, 1 = cavity. No ignore label: every target pixel is labeled.
N_DYES = 2                   # C: dyes per slice
K_MAX = 5                    # slices kept per stack by prepare_slices.py
K_CHOICES = (1, 3, 5)        # k compared by cross-validation; k = 1 is the 2D baseline
SURFACE_INDEX = 0            # z index 0 = tissue surface = the labeled slice

PREPARED_IMAGE_AXES = "KCHW"  # imagesTr/volNNN.tif, shape (K_MAX, C, H, W), float32
PREPARED_LABEL_AXES = "HW"    # labelsTr/volNNN.tif, shape (H, W), uint8 in {0, 1}
IMAGE_DTYPE = np.float32
LABEL_DTYPE = np.uint8
TORCH_IMAGE_DTYPE = torch.float32   # network input x: (B, k*C, H, W)
TORCH_TARGET_DTYPE = torch.int64    # target y: (B, H, W), values in {0, 1}

# ---------------------------------------------------------------- OPEN items
# Fill these in before running prepare_slices.py / plan.py. Code that needs them calls
# require("NAME") and stops with a clear error while they are None.

# Axis order of the raw TIFFs in $UNET_DATA_ROOT/raw, as a string over {Z, C, Y, X}.
# Find it with:  python prepare_slices.py --inspect
RAW_AXIS_ORDER: str | None = None          # e.g. "ZCYX"

# Specimen (bone) of each stack, so splits never put one specimen in two sets.
# Stacks are named <bone>_D<day> (day 0, 2, 4); every day of one bone is one specimen.
# Add new stacks here as they are imaged.
SPECIMEN_OF: dict[str, str] | None = {
    "BC05_D0": "BC05", "BC05_D2": "BC05",     # added 2026-12-07 from lab folders
    "BC06_D0": "BC06", "BC06_D2": "BC06",     # BC5_1_0203, BC6_2_0203, BC7_3_0203
    "BC07_D0": "BC07", "BC07_D2": "BC07",     # (their files call them BC1, BC2, BC3)
    "BC08_D0": "BC08", "BC08_D2": "BC08",
    "BC12_D0": "BC12", "BC12_D2": "BC12",
    "BC13_D0": "BC13",
    "BC14_D0": "BC14",
}

# Case ids held out as the locked test set (whole specimens only). [] = no test set.
# Decided 2026-11-23: with 4 bones there is no test set; 4-fold leave-one-bone-out CV only.
# 2026-12-08: 7 bones; BC08 (both days) is the locked test set, 6 bones in 5 CV folds.
TEST_CASES: list[str] | None = ["BC08_D0", "BC08_D2"]

# Voxel spacing is read from TIFF metadata. Use this ONLY if the raw TIFFs carry none:
# (z, y, x) in micrometres, applied to every stack.
SPACING_OVERRIDE_UM: tuple[float, float, float] | None = None

# z step in micrometres, used when the TIFFs carry xy spacing but no z spacing (as in the
# current data). Unknown as of 2026-11-23: until it is set, prepare_split_dyes.py needs
# --z-spacing-unknown, which records 1.0 as a placeholder and assumes every stack was
# acquired with the same z step.
Z_SPACING_UM: float | None = None

# Which end of a stack is the tissue surface. "first": slice 0 as acquired (this lab's
# data, confirmed 2026-11-23). "brighter": the brighter end, as in the build spec; not
# used because day-0 and day-2 stacks get brighter in opposite directions.
SURFACE_RULE = "first"

# ---------------------------------------------------------------- preprocessing
MIN_PIXELS_FOR_NORM = 2      # need at least two values to compute an SD
NORM_EPS = 1e-8              # nnU-Net ZScoreNormalization uses max(std, 1e-8)
SPACING_RTOL = 5e-3          # spacings within 0.5% count as identical (day 0 vs day 2
                             # xy spacing differs by 0.16%: < 1 px across the image)

# ---------------------------------------------------------------- architecture (nnU-Net 2D template)
BASE_FEATURES = 32           # features at full resolution
MAX_FEATURES = 512           # cap for 2D networks
FEATURE_MULTIPLIER = 2       # doubled per downsampling
MIN_FEATURE_MAP = 4          # stop downsampling before a map would be < 4 px
CONV_KERNEL = 3              # 3 x 3, padding = same
DOWNSAMPLE_STRIDE = 2        # strided conv, first conv of each stage
BLOCKS_PER_STAGE = 2         # (conv -> instance norm -> leaky ReLU) x 2
LEAKY_RELU_SLOPE = 0.01
INSTANCE_NORM_EPS = 1e-5     # torch / nnU-Net default
# Deep supervision: heads at every decoder resolution except the two lowest. nnU-Net's
# implementation counts the bottleneck as the lowest resolution, so with 8 stages there
# are 6 outputs at 512, 256, ..., 16 px (the 8 px decoder stage gets no head).
DS_EXCLUDE_LOWEST = 2

# ---------------------------------------------------------------- loss
DICE_SMOOTH = 1e-5           # soft Dice epsilon (our choice; not given in the nnU-Net paper)
DS_WEIGHT_DECAY = 0.5        # w_{i+1} = w_i / 2, then normalised to sum to 1

# ---------------------------------------------------------------- training (nnU-Net schedule)
INITIAL_LR = 0.01
MOMENTUM = 0.99
NESTEROV = True
WEIGHT_DECAY = 3e-5          # nnU-Net default (spec silent)
POLY_EXPONENT = 0.9
NUM_EPOCHS = 1000
ITERS_PER_EPOCH = 250
GRAD_CLIP_NORM = 12.0        # nnU-Net default (spec silent)
FOREGROUND_OVERSAMPLE = 1 / 3
MIN_BATCH_SIZE = 2
MAX_BATCH_FRACTION = 0.05    # one minibatch holds <= 5% of all training voxels
N_FOLDS = 5                  # bone-grouped folds, as in the spec (2026-12-08); 6 CV bones -> 1-2 per fold
CHECKPOINT_EVERY = 50        # epochs between latest.pt saves
AMP_DTYPE = torch.float16    # V100 has no bfloat16

# ---------------------------------------------------------------- inference
SW_OVERLAP = 0.5             # sliding window, half-patch overlap
GAUSSIAN_SIGMA_SCALE = 1 / 8 # nnU-Net: sigma = patch_size / 8
TTA_MIRROR_AXES = ((), (-1,), (-2,), (-2, -1))  # flips of W, H, both. Never K or C.


class OpenItemError(RuntimeError):
    """An OPEN item in contract.py is still None."""


def require(name: str):
    """Return the OPEN item `name` from this module, or raise OpenItemError if unset."""
    value = globals()[name]
    if value is None:
        raise OpenItemError(
            f"contract.{name} is not set. It is an OPEN item in the build spec: fill it in "
            f"in contract.py before running this step.")
    return value


def check_k(k: int) -> int:
    """Validate the number of input slices k (1 <= k <= K_MAX)."""
    if not isinstance(k, int) or not 1 <= k <= K_MAX:
        raise ValueError(f"k must be an int in [1, {K_MAX}], got {k!r}")
    return k


def in_channels(k: int) -> int:
    """Network input channels for k slices: k * C (2, 6, 10 for k = 1, 3, 5)."""
    return check_k(k) * N_DYES


def check_batch(x: torch.Tensor, y: torch.Tensor, k: int) -> None:
    """Fail loudly if a batch breaks the contract.

    x: (B, k*C, H, W) float32; y: (B, H, W) int64 with values in {0, 1}.
    """
    if x.dtype != TORCH_IMAGE_DTYPE or x.ndim != 4:
        raise ValueError(f"x must be 4D {TORCH_IMAGE_DTYPE}, got {x.dtype} {tuple(x.shape)}")
    if x.shape[1] != in_channels(k):
        raise ValueError(f"x has {x.shape[1]} channels, expected k*C = {in_channels(k)}")
    if y.dtype != TORCH_TARGET_DTYPE or y.ndim != 3:
        raise ValueError(f"y must be 3D {TORCH_TARGET_DTYPE}, got {y.dtype} {tuple(y.shape)}")
    if x.shape[0] != y.shape[0] or x.shape[2:] != y.shape[1:]:
        raise ValueError(f"x {tuple(x.shape)} and y {tuple(y.shape)} do not match")
    if y.numel() and (y.min() < 0 or y.max() >= NUM_CLASSES):
        raise ValueError(f"y values must be in [0, {NUM_CLASSES - 1}]")
