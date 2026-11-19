import itertools
import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from contract import IGNORE_INDEX, IN_CHANNELS, NUM_CLASSES
from data import build_slices, sample_batch
from test_data import make_case, make_plan
from train import (TrainConfig, dice_per_class, get_optimizer, main_output, poly_lr,
                   set_seed, simple_ce_loss, train, train_one_epoch, validate)


class TinyNet(nn.Module):
    """Stand-in for the real U-Net: two convs, full-resolution logits."""

    def __init__(self, deep_supervision=False):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(IN_CHANNELS, 8, 3, padding=1), nn.LeakyReLU(0.01),
                                  nn.Conv2d(8, NUM_CLASSES, 1))
        self.deep_supervision = deep_supervision

    def forward(self, x):
        out = self.body(x)
        if self.deep_supervision and self.training:
            return [out, nn.functional.avg_pool2d(out, 2)]
        return out


def small_cfg(num_epochs=3, iters_per_epoch=5):
    return TrainConfig(num_epochs=num_epochs, iters_per_epoch=iters_per_epoch, device="cpu")


def test_poly_lr_endpoints():
    assert poly_lr(0, 100, 0.01, 0.9) == pytest.approx(0.01)
    assert poly_lr(50, 100, 0.01, 0.9) == pytest.approx(0.01 * 0.5 ** 0.9)
    assert poly_lr(100, 100, 0.01, 0.9) == 0


def test_optimizer_is_nesterov_sgd():
    opt = get_optimizer(TinyNet(), small_cfg())
    assert isinstance(opt, torch.optim.SGD)
    assert opt.defaults["nesterov"] and opt.defaults["momentum"] == 0.99


def test_main_output_handles_deep_supervision():
    a, b = torch.zeros(1), torch.ones(1)
    assert main_output([a, b]) is a and main_output(a) is a


def test_dice_per_class():
    target = torch.tensor([[[0, 1, 1, IGNORE_INDEX]]])
    pred = torch.tensor([[[0, 1, 0, 1]]])
    dice = dice_per_class(pred, target, num_classes=2)
    assert dice == [pytest.approx(2 / 3)]  # the ignored pixel does not count as a false positive


@pytest.mark.parametrize("deep_supervision", [False, True])
def test_train_runs_and_writes_outputs(tmp_path, deep_supervision):
    plan = make_plan()
    slices = build_slices({"c0": make_case(seed=0)}, plan)
    val = build_slices({"c1": make_case(seed=1)}, plan)
    history = train(TinyNet(deep_supervision), simple_ce_loss, slices, val, plan, small_cfg(),
                    tmp_path, num_val_batches=2)
    assert len(history) == 3
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    for name in ("checkpoint_latest.pt", "checkpoint_best.pt", "history.json", "train_config.json"):
        assert (tmp_path / name).exists()
    assert len(json.loads((tmp_path / "history.json").read_text())) == 3


def test_train_resumes(tmp_path):
    plan = make_plan()
    slices = build_slices({"c0": make_case()}, plan)
    train(TinyNet(), simple_ce_loss, slices, slices, plan, small_cfg(2, 2), tmp_path,
          num_val_batches=1)
    history = train(TinyNet(), simple_ce_loss, slices, slices, plan, small_cfg(4, 2), tmp_path,
                    num_val_batches=1, resume=True)
    assert [h["epoch"] for h in history] == [0, 1, 2, 3]


def test_overfits_single_sample():
    """One fixed batch, no augmentation: a working loop must memorize it.

    If this fails, the bug is in the training loop / loss / model wiring, not in the data.
    Swap TinyNet and simple_ce_loss for the real U-Net and loss once they import.
    """
    set_seed(0)
    plan = make_plan(batch_size=2)
    slices = build_slices({"c0": make_case(z=1)}, plan)
    batch = sample_batch(slices, plan, np.random.default_rng(0), do_augment=False)
    model, cfg = TinyNet(), small_cfg(num_epochs=1, iters_per_epoch=300)
    optimizer = get_optimizer(model, cfg)

    loss = train_one_epoch(model, itertools.repeat(batch), simple_ce_loss, optimizer, cfg)
    final_loss = simple_ce_loss(model(batch[0]), batch[1]).item()
    dice = validate(model, [batch], cfg)

    assert final_loss < 0.05, f"final loss {final_loss:.3f} (epoch mean {loss:.3f})"
    assert dice[0] > 0.95, f"cavity Dice {dice[0]:.3f}"
