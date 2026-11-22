import numpy as np
import pytest

from metrics import dice_iou, mean_sd


def test_known_answer():
    pred = np.zeros((4, 4), np.uint8)
    truth = np.zeros((4, 4), np.uint8)
    pred[0, :3] = 1          # 3 predicted
    truth[0, 1:] = 1         # 3 true, 2 overlap
    d, i = dice_iou(pred, truth)
    assert d == pytest.approx(2 * 2 / 6) and i == pytest.approx(2 / 4)


def test_both_empty_is_perfect():
    z = np.zeros((8, 8))
    assert dice_iou(z, z) == (1.0, 1.0)


def test_one_empty_is_zero():
    z, o = np.zeros((8, 8)), np.ones((8, 8))
    assert dice_iou(z, o) == (0.0, 0.0) and dice_iou(o, z) == (0.0, 0.0)


def test_range_and_relation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p, t = rng.random((16, 16)) > 0.5, rng.random((16, 16)) > 0.7
        d, i = dice_iou(p, t)
        assert 0 <= i <= d <= 1
        assert d == pytest.approx(2 * i / (1 + i))


def test_shape_mismatch():
    with pytest.raises(ValueError):
        dice_iou(np.zeros((4, 4)), np.zeros((4, 5)))


def test_mean_sd():
    assert mean_sd([1, 2, 3]) == pytest.approx((2.0, np.std([1, 2, 3])))
    assert mean_sd([0.8]) == (0.8, 0.0)
    with pytest.raises(ValueError):
        mean_sd([])
