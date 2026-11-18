# contract.py — shared spec; every other file imports from here
import torch
import json
from dataclasses import asdict, dataclass

IN_CHANNELS = 1        # C: set once the team decides (1 intensity channel, or 1 per dye)
NUM_CLASSES = 2        # K: e.g. background, D, M, R; confirm the encoding (should be background and cavity)
IGNORE_INDEX = -1      # unlabeled pixels; the loss skips these
PATCH_SIZE = (512, 512)

IMAGE_DTYPE = torch.float32
LABEL_DTYPE = torch.int64

# Network width (owned by fixed-parameters; rule_based reads these for memory estimates)
BASE_NUM_FEATURES = 32
MAX_NUM_FEATURES = 512
 

def check_batch(x, y):
    """Fail loudly if a batch breaks the contract."""
    assert x.dtype == IMAGE_DTYPE and x.ndim == 4, f"image {x.dtype} {tuple(x.shape)}"
    assert x.shape[1] == IN_CHANNELS, f"expected {IN_CHANNELS} channels, got {x.shape[1]}"
    assert y.dtype == LABEL_DTYPE and y.ndim == 3, f"label {y.dtype} {tuple(y.shape)}"
    assert x.shape[0] == y.shape[0] and x.shape[2:] == y.shape[1:], "image/label shape mismatch"


# ---------------------------------------------------------------------------
# Dataset fingerprint: produced by the fingerprint step, read by rule_based.py
# Describes the original 3D stacks. Shapes [Z, Y, X]; spacing [z, y, x] in µm.
# ---------------------------------------------------------------------------

@dataclass
class ChannelIntensityStats:
    mean: float
    std: float
    median: float
    percentile_00_5: float
    percentile_99_5: float


@dataclass
class DatasetFingerprint:
    num_stacks: int
    shapes: list[list[int]]                 # per stack, [Z, Y, X]
    spacings: list[list[float]]             # per stack, [z, y, x] µm
    foreground_intensity_stats: list[ChannelIntensityStats]  # one per channel (len IN_CHANNELS)
    # Labeled pixels only: ignore IGNORE_INDEX and background when computing stats.


# ---------------------------------------------------------------------------
# Plan: produced by rule_based.py, read by data.py, Unet_archatecture.py, train.py, infer.py
# Everything is 2D / in-plane: shapes [Y, X]; spacing [y, x] in µm.
# ---------------------------------------------------------------------------

@dataclass
class Plan:
    target_spacing: list[float]             # [y, x] µm
    patch_size: list[int]                   # [Y, X]
    batch_size: int
    num_pool_per_axis: list[int]            # [y, x]
    pool_op_kernel_sizes: list[list[int]]   # one [y, x] per pooling stage
    conv_kernel_sizes: list[list[int]]      # one [y, x] per resolution stage
    normalization_scheme: list[str]         # one per channel, e.g. "zscore"
    use_mask_for_norm: list[bool]           # one per channel
    resampling_order_data: int = 3          # cubic for images
    resampling_order_seg: int = 0           # nearest for labels (keeps IGNORE_INDEX intact)


def save_plan(plan: Plan, path: str) -> None:
    with open(path, "w") as f:
        json.dump(asdict(plan), f, indent=2)


def load_plan(path: str) -> Plan:
    with open(path) as f:
        return Plan(**json.load(f))
