import pytest
import torch

import train


def test_poly_lr():
    assert train.poly_lr(0, 1000) == pytest.approx(0.01)
    assert train.poly_lr(500, 1000) == pytest.approx(0.01 * 0.5 ** 0.9)
    assert train.poly_lr(999, 1000) > 0
    assert train.poly_lr(1000, 1000) == pytest.approx(0.0)


def test_pad_to_multiple():
    x, y = torch.ones(1, 2, 30, 64), torch.ones(1, 30, 64, dtype=torch.long)
    xp, yp, hw = train.pad_to_multiple(x, y, 16)
    assert xp.shape == (1, 2, 32, 64) and yp.shape == (1, 32, 64) and hw == (30, 64)
    assert yp[:, 30:].sum() == 0
