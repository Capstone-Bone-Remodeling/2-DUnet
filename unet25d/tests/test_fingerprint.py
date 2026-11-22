import numpy as np
import pytest

import contract as C
from fingerprint import compute_fingerprint, load_fingerprint, save_fingerprint


def _cases():
    for i, (val, frac) in enumerate([(1.0, 0.25), (3.0, 0.5)]):
        img = np.full((C.K_MAX, C.N_DYES, 4, 4), val, np.float32)
        img[:, 1] *= 10                               # dye 1 brighter
        lbl = np.zeros((4, 4), np.uint8)
        lbl.flat[: int(16 * frac)] = 1
        yield f"vol{i:03d}", img, lbl, (2.0, 0.5, 0.5)


def test_known_answer():
    fp = compute_fingerprint(_cases())
    assert fp["n_cases"] == 2
    assert fp["intensity"][0]["mean"] == pytest.approx(2.0)
    assert fp["intensity"][0]["sd"] == pytest.approx(1.0)
    assert fp["intensity"][1]["mean"] == pytest.approx(20.0)
    assert fp["intensity"][0]["p0_5"] == pytest.approx(1.0)
    assert fp["intensity"][0]["p99_5"] == pytest.approx(3.0)
    assert fp["cavity_fraction"] == {"vol000": 0.25, "vol001": 0.5}
    assert fp["cavity_fraction_overall"] == pytest.approx(0.375)
    assert fp["spacings"]["vol000"] == [2.0, 0.5, 0.5]
    assert fp["shapes"]["vol001"] == [C.K_MAX, C.N_DYES, 4, 4]


def test_roundtrip(tmp_path):
    fp = compute_fingerprint(_cases())
    save_fingerprint(fp, tmp_path / "fp.json")
    assert load_fingerprint(tmp_path / "fp.json") == fp


def test_rejects_empty_and_bad_shapes():
    with pytest.raises(ValueError):
        compute_fingerprint([])
    with pytest.raises(ValueError):
        compute_fingerprint([("x", np.zeros((5, 3, 4, 4)), np.zeros((4, 4)), (1, 1, 1))])
