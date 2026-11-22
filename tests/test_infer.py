import numpy as np
import pytest
import torch

import infer


class Threshold(torch.nn.Module):
    """Stub net: cavity where channel 0 > 0 (logits +/-10). Optionally returns a DS list.

    Records the inputs it saw so tests can check flips."""

    def __init__(self, deep_supervision=False):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.deep_supervision = deep_supervision
        self.seen = []

    def forward(self, x):
        self.seen.append(x.shape)
        s = x[:, :1] * 10
        out = torch.cat([-s, s], 1)
        return [out, out[:, :, ::2, ::2]] if self.deep_supervision else out


class LeftBias(torch.nn.Module):
    """Not mirror-symmetric: cavity probability grows with x (column index)."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        cols = torch.linspace(-3, 3, x.shape[-1]).expand(x.shape[0], 1, *x.shape[-2:])
        return torch.cat([-cols, cols], 1)


def _image(h=70, w=90, ch=6):
    x = -np.ones((ch, h, w), np.float32)
    x[:, 20:50, 30:70] = 1
    truth = (x[0] > 0).astype(np.uint8)
    return x, truth


def test_gaussian_map():
    g = infer.gaussian_importance_map((32, 48))
    assert g.shape == (32, 48) and g.max() == pytest.approx(1.0)
    assert (g > 0).all() and g[15:17, 23:25].min() > g[0, 0]
    assert torch.allclose(g, g.flip(0)) and torch.allclose(g, g.flip(1))


@pytest.mark.parametrize("size,patch,expected", [(512, 512, [0]), (100, 512, [0]),
                                                  (96, 32, [0, 16, 32, 48, 64]),
                                                  (70, 32, [0, 13, 25, 38])])
def test_window_starts(size, patch, expected):
    s = infer.window_starts(size, patch)
    assert s == expected
    assert s[-1] + patch >= size


def test_window_starts_rejects_bad_overlap():
    with pytest.raises(ValueError):
        infer.window_starts(100, 32, overlap=1.0)


@pytest.mark.parametrize("patch", [(32, 32), (64, 96), (128, 128)])
def test_probs_shape_range_and_recovery(patch):
    x, truth = _image()
    probs = infer.predict_probs(Threshold(), x, patch)
    assert probs.shape == (2, 70, 90) and probs.dtype == np.float32
    np.testing.assert_allclose(probs.sum(0), 1, atol=1e-5)
    assert probs.min() >= 0 and probs.max() <= 1
    np.testing.assert_array_equal(infer.probs_to_mask(probs), truth)


def test_deep_supervision_output_uses_full_resolution():
    x, truth = _image(64, 64)
    probs = infer.predict_probs(Threshold(deep_supervision=True), x, (32, 32))
    np.testing.assert_array_equal(infer.probs_to_mask(probs), truth)


def test_tta_runs_four_flips_and_undoes_them():
    x, _ = _image(32, 32)
    net = Threshold()
    infer.predict_probs(net, x, (32, 32), mirror=True)
    assert len(net.seen) == 4
    # A net biased along x: un-flipping must make TTA symmetric in x, i.e. averaging a
    # left-biased and a right-biased prediction gives ~0.5 everywhere.
    p = infer.predict_probs(LeftBias(), x, (32, 32), mirror=True)
    np.testing.assert_allclose(p[1], 0.5, atol=1e-5)
    p_no = infer.predict_probs(LeftBias(), x, (32, 32), mirror=False)
    assert p_no[1, 0, -1] > 0.9 and p_no[1, 0, 0] < 0.1


def test_tta_never_flips_channels():
    x = np.zeros((6, 32, 32), np.float32)
    x[0] = 1.0                                  # only channel 0 positive -> all cavity
    probs = infer.predict_probs(Threshold(), x, (32, 32), mirror=True)
    assert probs[1].min() > 0.99


def test_rejects_wrong_dims():
    with pytest.raises(ValueError):
        infer.predict_probs(Threshold(), np.zeros((1, 2, 32, 32), np.float32), (32, 32))


def test_largest_component():
    m = np.zeros((20, 20), np.uint8)
    m[1:4, 1:4] = 1         # 9 px
    m[10:15, 10:15] = 1     # 25 px
    out = infer.keep_largest_component(m)
    assert out.dtype == np.uint8 and out.sum() == 25 and out[12, 12] == 1
    assert infer.keep_largest_component(np.zeros((5, 5), np.uint8)).sum() == 0
