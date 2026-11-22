import torch
import pytest
from contract import IN_CHANNELS, NUM_CLASSES, check_batch

def test_valid_batch_passes():
    x = torch.randn(2, IN_CHANNELS, 512, 512)
    y = torch.randint(0, NUM_CLASSES, (2, 512, 512))
    check_batch(x, y)                      # should not raise

def test_wrong_label_dtype_fails():
    x = torch.randn(2, IN_CHANNELS, 512, 512)
    y = torch.zeros(2, 512, 512)           # float, not int64
    with pytest.raises(AssertionError):    # we expect check_batch to reject this
        check_batch(x, y)