import math

import pytest
import torch
import torch.nn.functional as F

import losses


def _perfect_logits(target, margin=20.0):
    """Logits that put ~all probability on the target class. target (B, H, W)."""
    return F.one_hot(target, 2).permute(0, 3, 1, 2).float() * 2 * margin - margin


def test_ds_weights_halve_and_sum_to_one():
    w = losses.deep_supervision_weights(6)
    assert sum(w) == pytest.approx(1.0)
    assert all(b == pytest.approx(a / 2) for a, b in zip(w, w[1:]))
    assert w[0] == pytest.approx(32 / 63)


def test_perfect_prediction_has_near_zero_loss():
    t = torch.zeros(2, 16, 16, dtype=torch.long)
    t[:, 4:10, 4:10] = 1
    assert losses.ce_dice_loss(_perfect_logits(t), t).item() < 1e-4


def test_uniform_prediction_known_answer():
    t = torch.zeros(1, 8, 8, dtype=torch.long)
    t[0, :4] = 1                                   # half cavity
    logits = torch.zeros(1, 2, 8, 8)               # p = 0.5 everywhere
    ce = math.log(2)
    dice = (2 * 0.5 * 32 + 1e-5) / (0.5 * 64 + 32 + 1e-5)   # = 0.5
    assert losses.ce_dice_loss(logits, t).item() == pytest.approx(ce + 1 - dice, abs=1e-5)


def test_dice_is_cavity_only_and_per_sample():
    # sample 0 perfect, sample 1 all wrong -> per-sample Dice mean = 0.5 (a batch-pooled
    # Dice would give a different value)
    t = torch.zeros(2, 8, 8, dtype=torch.long)
    t[0, :2] = 1
    t[1, :6] = 1
    logits = _perfect_logits(t)
    logits[1] = _perfect_logits(1 - t[1:2])[0]
    assert losses.soft_dice_loss(logits, t).item() == pytest.approx(0.5, abs=1e-3)


def test_empty_target_and_empty_prediction_gives_zero_dice_loss():
    t = torch.zeros(1, 8, 8, dtype=torch.long)
    assert losses.soft_dice_loss(_perfect_logits(t, 50.0), t).item() == pytest.approx(0, abs=1e-3)


def test_downsample_target_nearest():
    t = torch.tensor([[[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]]])
    d = losses.downsample_target(t, (2, 2))
    assert d.dtype == torch.long
    assert d.tolist() == [[[0, 1], [1, 0]]]


def test_deep_supervision_loss_combines_outputs():
    t = torch.zeros(2, 16, 16, dtype=torch.long)
    t[:, 4:12, 4:12] = 1
    outs = [_perfect_logits(t), torch.zeros(2, 2, 8, 8)]
    w = losses.deep_supervision_weights(2)
    expected = (w[0] * losses.ce_dice_loss(outs[0], t)
                + w[1] * losses.ce_dice_loss(outs[1], losses.downsample_target(t, (8, 8))))
    got = losses.deep_supervision_loss(outs, t)
    assert got.item() == pytest.approx(expected.item())
    single = losses.deep_supervision_loss(outs[0], t)
    assert single.item() == pytest.approx(losses.ce_dice_loss(outs[0], t).item())


def test_loss_is_differentiable_and_float32_under_half_inputs():
    t = torch.randint(0, 2, (1, 8, 8))
    logits = torch.randn(1, 2, 8, 8, requires_grad=True)
    loss = losses.deep_supervision_loss([logits.half()], t)
    assert loss.dtype == torch.float32
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
