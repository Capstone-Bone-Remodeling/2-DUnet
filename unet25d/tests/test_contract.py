import pytest
import torch

import contract as C


def test_channels_per_k():
    assert [C.in_channels(k) for k in (1, 3, 5)] == [2, 6, 10]


@pytest.mark.parametrize("k", [0, 6, 2.0, "3"])
def test_bad_k_rejected(k):
    with pytest.raises(ValueError):
        C.check_k(k)


def test_valid_batch_passes():
    x = torch.randn(2, C.in_channels(3), 64, 64)
    y = torch.randint(0, 2, (2, 64, 64))
    C.check_batch(x, y, 3)


@pytest.mark.parametrize("bad", ["channels", "label_dtype", "label_values", "shape"])
def test_bad_batches_rejected(bad):
    x = torch.randn(2, C.in_channels(3), 64, 64)
    y = torch.randint(0, 2, (2, 64, 64))
    if bad == "channels":
        x = x[:, :4]
    elif bad == "label_dtype":
        y = y.float()
    elif bad == "label_values":
        y[0, 0, 0] = 2
    else:
        y = y[:, :32]
    with pytest.raises(ValueError):
        C.check_batch(x, y, 3)


def test_require_fails_clearly_when_open(monkeypatch):
    monkeypatch.setattr(C, "RAW_AXIS_ORDER", None)
    with pytest.raises(C.OpenItemError, match="RAW_AXIS_ORDER"):
        C.require("RAW_AXIS_ORDER")
    monkeypatch.setattr(C, "RAW_AXIS_ORDER", "ZCYX")
    assert C.require("RAW_AXIS_ORDER") == "ZCYX"


def test_tta_never_flips_slice_or_channel_axis():
    # Network input is (B, k*C, H, W): only dims -1 (W) and -2 (H) may be flipped.
    assert all(set(dims) <= {-1, -2} for dims in C.TTA_MIRROR_AXES)
    assert len(C.TTA_MIRROR_AXES) == 4
