import numpy as np
import pytest

from dye import dye_scores, dye_stats, fit_threshold, roi_percentiles, threshold_dyes


def test_scores_inside_roi_only():
    pred = np.zeros((2, 4, 4), np.uint8)
    truth = np.zeros((2, 4, 4), np.uint8)
    roi = np.zeros((4, 4), np.uint8)
    roi[:2] = 1
    pred[0, 0, :2] = 1
    truth[0, 0, 1:3] = 1          # overlap 1 px inside ROI
    truth[0, 3, :] = 1            # outside the ROI: ignored
    s = dye_scores(pred, truth, roi)
    assert s[0]["dice"] == pytest.approx(2 * 1 / 4) and s[0]["iou"] == pytest.approx(1 / 3)
    assert s[1] == {"dye": 1, "dice": 1.0, "iou": 1.0}       # both empty


def test_fit_threshold_known_answer():
    # truth = value > 10 in both images: any t in [10, 20) is perfect; the first is chosen
    v1, v2 = np.array([1, 5, 10, 20, 30]), np.array([2, 10, 25])
    t, score = fit_threshold([v1, v2], [v1 > 10, v2 > 10])
    assert score == pytest.approx(1.0) and 10 <= t < 20
    assert ((v1 > t) == (v1 > 10)).all()


def test_fit_threshold_can_select_everything():
    v = np.array([3.0, 4.0, 5.0])
    t, score = fit_threshold([v], [np.ones(3)])
    assert t < 3 and score == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fit_threshold([v], [])


def _case():
    s = np.zeros((2, 4, 4), np.float32)
    s[0] = [[0, 5, 10, 20]] * 4          # dye 0 rises left to right
    s[1] = 7.0                           # dye 1 constant
    roi = np.zeros((4, 4), np.uint8)
    roi[:2] = 1                          # top half is cavity
    return s, roi


def test_known_answer_strictly_above_and_inside_roi():
    s, roi = _case()
    m = threshold_dyes(s, [5, 6], roi)
    assert m.dtype == np.uint8 and m.shape == (2, 4, 4)
    # dye 0: values 10 and 20 (> 5, not = 5) in the 2 ROI rows
    assert m[0].tolist() == [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
    # dye 1: everything above 6, but only inside the ROI
    assert m[1].sum() == 8 and m[1, 2:].sum() == 0


def test_channels_independent():
    s, roi = _case()
    m = threshold_dyes(s, [5, 6], roi)
    assert (m[0] & m[1]).sum() == 4      # a pixel can be dye in both channels


def test_stats():
    s, roi = _case()
    st = dye_stats(threshold_dyes(s, [5, 6], roi), roi)
    assert st[0] == {"dye": 0, "cavity_px": 8, "dye_px": 4, "dye_fraction_of_cavity": 0.5}
    assert st[1]["dye_fraction_of_cavity"] == 1.0
    empty = np.zeros((4, 4), np.uint8)
    assert dye_stats(threshold_dyes(s, [5, 6], empty), empty)[0]["dye_fraction_of_cavity"] == 0.0


def test_percentiles_inside_roi_only():
    s, roi = _case()
    p = roi_percentiles(s, roi, q=(0, 100))
    assert p[0] == {0: 0.0, 100: 20.0} and p[1] == {0: 7.0, 100: 7.0}
    assert roi_percentiles(s, np.zeros((4, 4))) == [{}, {}]


def test_bad_inputs():
    s, roi = _case()
    with pytest.raises(ValueError):
        threshold_dyes(s, [5], roi)
    with pytest.raises(ValueError):
        threshold_dyes(s[:1], [5, 6], roi)
    with pytest.raises(ValueError):
        threshold_dyes(s, [5, 6], roi[:2])
