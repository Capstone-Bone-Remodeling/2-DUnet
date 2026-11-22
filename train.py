"""Training loop for the 2D U-Net (nnU-Net style fixed training parameters).

train() takes an already built model and loss so it does not depend on how
Unet_archatecture.py / losses.py are written, only on these interfaces:
- model(x) with x (B, C, Y, X) returns logits (B, NUM_CLASSES, Y, X), or a list of logits
  from full resolution down (deep supervision; element 0 is the full-resolution output).
- loss_fn(model_output, y) returns a scalar tensor, with y (B, Y, X) int64.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from contract import IGNORE_INDEX, NUM_CLASSES, Plan, check_batch
from data import Slice2D, batch_iterator

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """Fixed training parameters. Defaults follow nnU-Net (verify against the paper)."""
    num_epochs: int = 100            # TODO(team): nnU-Net uses 1000; pick what our GPU time allows
    iters_per_epoch: int = 250
    initial_lr: float = 0.01
    momentum: float = 0.99
    weight_decay: float = 3e-5
    poly_exponent: float = 0.9
    grad_clip_norm: float = 12.0
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 1. Setup helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """SGD with Nesterov momentum."""
    return torch.optim.SGD(model.parameters(), lr=cfg.initial_lr, momentum=cfg.momentum,
                           weight_decay=cfg.weight_decay, nesterov=True)


def poly_lr(epoch: int, num_epochs: int, initial_lr: float, exponent: float) -> float:
    """lr = initial_lr * (1 - epoch / num_epochs) ** exponent, updated once per epoch."""
    return initial_lr * (1 - epoch / num_epochs) ** exponent


def main_output(output: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    """Full-resolution logits, whether or not the model uses deep supervision."""
    return output[0] if isinstance(output, (list, tuple)) else output


# ---------------------------------------------------------------------------
# 2. One epoch
# ---------------------------------------------------------------------------

def train_one_epoch(model: torch.nn.Module, batches: Iterator[tuple[torch.Tensor, torch.Tensor]],
                    loss_fn: Callable, optimizer: torch.optim.Optimizer,
                    cfg: TrainConfig) -> float:
    """Run cfg.iters_per_epoch optimizer steps. Returns the mean training loss."""
    model.train()
    losses = []
    for _ in range(cfg.iters_per_epoch):
        x, y = next(batches)
        check_batch(x, y)
        x, y = x.to(cfg.device), y.to(cfg.device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# 3. Validation
# ---------------------------------------------------------------------------

def dice_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int = NUM_CLASSES) -> list[float]:
    """Dice for each foreground class (1..num_classes-1); IGNORE_INDEX pixels are skipped.

    pred, target: (B, Y, X) int64. A class absent from both pred and target gets NaN.
    """
    valid = target != IGNORE_INDEX
    scores = []
    for k in range(1, num_classes):
        p, t = (pred == k) & valid, (target == k) & valid
        denom = int(p.sum() + t.sum())
        scores.append(2 * int((p & t).sum()) / denom if denom else float("nan"))
    return scores


@torch.no_grad()
def validate(model: torch.nn.Module, val_batches: list[tuple[torch.Tensor, torch.Tensor]],
             cfg: TrainConfig) -> list[float]:
    """Dice per foreground class over fixed validation patches (no augmentation).

    This is a quick proxy for model selection. Full-slice sliding-window evaluation
    belongs to infer.py.
    """
    model.eval()
    preds, targets = [], []
    for x, y in val_batches:
        logits = main_output(model(x.to(cfg.device)))
        preds.append(logits.argmax(1).cpu())
        targets.append(y)
    return dice_per_class(torch.cat(preds), torch.cat(targets))


# ---------------------------------------------------------------------------
# 4. Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, history: list[dict]) -> None:
    """Save everything needed to resume after `epoch` finished."""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "history": history}, path)


def load_checkpoint(path: Path, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer) -> tuple[int, list[dict]]:
    """Restore model and optimizer. Returns (next epoch to run, history)."""
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["epoch"] + 1, state["history"]


# ---------------------------------------------------------------------------
# 5. Top level
# ---------------------------------------------------------------------------

def train(model: torch.nn.Module, loss_fn: Callable, train_slices: list[Slice2D],
          val_slices: list[Slice2D], plan: Plan, cfg: TrainConfig, out_dir: str | Path,
          num_val_batches: int = 10, resume: bool = False) -> list[dict]:
    """Train, validate after every epoch and keep the latest and best checkpoints.

    Writes to out_dir: checkpoint_latest.pt, checkpoint_best.pt (highest mean foreground
    Dice), history.json and train_config.json. Returns the per-epoch history.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    set_seed(cfg.seed)

    model = model.to(cfg.device)
    optimizer = get_optimizer(model, cfg)
    start_epoch, history = 0, []
    latest = out_dir / "checkpoint_latest.pt"
    if resume and latest.exists():
        start_epoch, history = load_checkpoint(latest, model, optimizer)
        logger.info("resumed from epoch %d", start_epoch)

    batches = batch_iterator(train_slices, plan, seed=cfg.seed + start_epoch)
    val_iter = batch_iterator(val_slices, plan, seed=cfg.seed + 10_000, do_augment=False)
    val_batches = [next(val_iter) for _ in range(num_val_batches)]  # same patches every epoch
    best = max((h["mean_dice"] for h in history), default=-1.0)

    for epoch in range(start_epoch, cfg.num_epochs):
        lr = poly_lr(epoch, cfg.num_epochs, cfg.initial_lr, cfg.poly_exponent)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_loss = train_one_epoch(model, batches, loss_fn, optimizer, cfg)
        dice = validate(model, val_batches, cfg)
        mean_dice = float(np.nanmean(dice)) if not np.all(np.isnan(dice)) else 0.0
        history.append({"epoch": epoch, "lr": lr, "train_loss": train_loss,
                        "val_dice": dice, "mean_dice": mean_dice})
        logger.info("epoch %d  lr %.5f  loss %.4f  dice %s", epoch, lr, train_loss,
                    [round(d, 3) for d in dice])

        save_checkpoint(latest, model, optimizer, epoch, history)
        if mean_dice > best:
            best = mean_dice
            save_checkpoint(out_dir / "checkpoint_best.pt", model, optimizer, epoch, history)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return history


def simple_ce_loss(output: torch.Tensor | list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on the full-resolution output only. Stand-in until losses.py is usable."""
    return F.cross_entropy(main_output(output), y, ignore_index=IGNORE_INDEX)
