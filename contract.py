# contract.py — shared spec; every other file imports from here
import torch

IN_CHANNELS = 1        # C: set once the team decides (1 intensity channel, or 1 per dye)
NUM_CLASSES = 4        # K: e.g. background, D, M, R; confirm the encoding
IGNORE_INDEX = -1      # unlabeled pixels; the loss skips these
PATCH_SIZE = (512, 512)

IMAGE_DTYPE = torch.float32
LABEL_DTYPE = torch.int64

def check_batch(x, y):
    """Fail loudly if a batch breaks the contract."""
    assert x.dtype == IMAGE_DTYPE and x.ndim == 4, f"image {x.dtype} {tuple(x.shape)}"
    assert x.shape[1] == IN_CHANNELS, f"expected {IN_CHANNELS} channels, got {x.shape[1]}"
    assert y.dtype == LABEL_DTYPE and y.ndim == 3, f"label {y.dtype} {tuple(y.shape)}"
    assert x.shape[0] == y.shape[0] and x.shape[2:] == y.shape[1:], "image/label shape mismatch"