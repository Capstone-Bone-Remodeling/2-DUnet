import numpy as np
import pytest

import contract as C
import prepare_slices as P


def _zcyx(z=12):
    depth = np.exp(-0.2 * np.arange(z))[:, None, None, None]   # surface brightest at index 0
    return (100 * depth * np.ones((z, C.N_DYES, 8, 8))).astype(np.float32)


def test_to_zcyx_from_other_order():
    s = _zcyx()
    czyx = np.transpose(s, (1, 0, 2, 3))
    np.testing.assert_array_equal(P.to_zcyx(czyx, "CZYX"), s)
    with pytest.raises(ValueError):
        P.to_zcyx(s, "ZCY")


def test_surface_first_flips_dim_end(monkeypatch):
    monkeypatch.setattr(C, "SURFACE_RULE", "brighter")
    s = _zcyx()
    out, flipped = P.surface_first(s[::-1])
    assert flipped and np.array_equal(out, s)
    out, flipped = P.surface_first(s)
    assert not flipped and np.array_equal(out, s)


def test_surface_rule_first_never_flips(monkeypatch):
    monkeypatch.setattr(C, "SURFACE_RULE", "first")
    s = _zcyx()[::-1]
    out, flipped = P.surface_first(s)
    assert not flipped and np.array_equal(out, s)


def test_top_slices():
    out = P.top_slices(_zcyx())
    assert out.shape == (C.K_MAX, C.N_DYES, 8, 8) and out.dtype == np.float32
    assert np.all(np.diff(out.mean(axis=(1, 2, 3))) < 0)
    with pytest.raises(ValueError):
        P.top_slices(_zcyx(C.K_MAX - 1))


def test_binarize_label():
    lbl = np.array([[0, 255], [1, 0]], np.uint16)
    out = P.binarize_label(lbl[None])
    assert out.dtype == np.uint8 and out.tolist() == [[0, 1], [1, 0]]
