import numpy as np
import pytest

from dye import dye_stats, roi_percentiles, threshold_dyes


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
