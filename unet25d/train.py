"""train.py (step 4): train one fold for one k.

    python train.py --plan plan.json --fold 0 --k 5
    python train.py --plan plan.json --fold 0 --k 5 --resume      # continue from latest.pt

Writes runs/k<k>/fold<N>/: log.csv, latest.pt, best.pt, config.json.

Design choices (nnU-Net Methods, "Training procedure")
-------------------------------------------------------
* SGD, Nesterov, momentum 0.99, initial lr 0.01, poly decay (1 - epoch/1000)^0.9,
  weight decay 3e-5 (nnU-Net default), gradient clipping at norm 12 (nnU-Net default).
* 1000 epochs x 250 minibatches; batch size and patch size from plan.json.
* AMP with float16 on CUDA (the V100 has no bfloat16); float32 on CPU.
* Validation after every epoch on the fold's validation images, whole image, no
  augmentation: val loss (same CE + Dice with deep supervision) and val Dice (mean
  per-image Dice of the full-resolution output). nnU-Net uses an EMA of pseudo-Dice;
  the spec asks for best.pt whenever validation Dice improves, so we use that.
* Seed fixed per fold (plan.json "fold_seeds") and written in every log row.
* Run directory includes k (runs/k5/fold0) so the k = 1, 3, 5 runs do not overwrite
  each other.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import wiring as W

C = W.C
LOG_FIELDS = ["epoch", "lr", "train_loss", "val_loss", "val_dice", "seed"]


def poly_lr(epoch: int, max_epochs: int = C.NUM_EPOCHS, initial: float = C.INITIAL_LR) -> float:
    """lr = initial * (1 - epoch / max_epochs) ** 0.9."""
    return initial * (1 - epoch / max_epochs) ** C.POLY_EXPONENT


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pad_to_multiple(x: torch.Tensor, y: torch.Tensor, m: int):
    """Zero-pad x (B, ch, H, W) and y (B, H, W) at the bottom/right to multiples of m.
    Returns x, y, (H, W) of the original."""
    H, W_ = x.shape[-2:]
    ph, pw = (-H) % m, (-W_) % m
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph))
        y = torch.nn.functional.pad(y, (0, pw, 0, ph))
    return x, y, (H, W_)


@torch.no_grad()
def validate(model, val_cases, k: int, dev) -> tuple[float, float]:
    """Mean val loss and mean per-image Dice over val_cases [(image, label), ...]."""
    model.eval()
    losses, dices = [], []
    amp = dev.type == "cuda"
    for image, label in val_cases:
        x = torch.from_numpy(W.prepare_input(image, k))[None].to(dev)
        y = torch.from_numpy(label.astype(np.int64))[None].to(dev)
        xp, yp, (H, Wd) = pad_to_multiple(x, y, model.divisor)
        with torch.autocast(dev.type, dtype=C.AMP_DTYPE, enabled=amp):
            out = model(xp)
        losses.append(W.compute_loss(out, yp).item())
        pred = W.main_output(out)[0, :, :H, :Wd].argmax(0).cpu().numpy()
        dices.append(W.dice_iou(pred, label)[0])
    model.train()
    return float(np.mean(losses)), float(np.mean(dices))


def save_checkpoint(path: Path, model, opt, scaler, epoch: int, best: float, config: dict):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "best_val_dice": best,
                "config": config}, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", default="plan.json")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=C.K_MAX, choices=range(1, C.K_MAX + 1))
    ap.add_argument("--epochs", type=int, default=C.NUM_EPOCHS)
    ap.add_argument("--iters", type=int, default=C.ITERS_PER_EPOCH)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    plan = json.load(open(args.plan))
    fold = plan["folds"][args.fold]
    seed = plan["fold_seeds"][args.fold]
    seed_everything(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True       # nnU-Net default
    run = Path(args.out) / f"k{args.k}" / f"fold{args.fold}"
    run.mkdir(parents=True, exist_ok=True)
    config = {"plan": args.plan, "fold": args.fold, "k": args.k, "seed": seed,
              "epochs": args.epochs, "iters": args.iters, "features": plan["features"],
              "strides": plan["strides"], "patch_size": plan["patch_size"],
              "batch_size": plan["batch_size"], "target_spacing_xy": plan["target_spacing_xy"],
              "train": fold["train"], "val": fold["val"]}
    (run / "config.json").write_text(json.dumps(config, indent=2))

    print(f"fold {args.fold}, k={args.k}, seed {seed}, device {dev}: "
          f"{len(fold['train'])} train / {len(fold['val'])} val")
    train_cases = [W.load_case_for_plan(plan, c)[:2] for c in fold["train"]]
    val_cases = [W.load_case_for_plan(plan, c)[:2] for c in fold["val"]]
    loader = W.make_train_loader(plan, train_cases, args.k, seed, args.num_workers, args.iters)

    model = W.build_model(plan, args.k, deep_supervision=True).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=C.INITIAL_LR, momentum=C.MOMENTUM,
                          nesterov=C.NESTEROV, weight_decay=C.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    start, best = 0, -1.0

    latest, log_path = run / "latest.pt", run / "log.csv"
    if args.resume and latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"], ck["best_val_dice"]
        if (run / "best.pt").exists():       # best.pt may be newer than latest.pt
            best = max(best, torch.load(run / "best.pt", map_location="cpu",
                                        weights_only=False)["best_val_dice"])
        print(f"resumed from {latest} at epoch {start}, best val Dice {best:.4f}")
    elif latest.exists() or log_path.exists():
        raise SystemExit(f"{run} already has a run; use --resume or another --out")

    # Keep only log rows from epochs the checkpoint covers, then append.
    rows = []
    if log_path.exists():
        with open(log_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) < start]
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, LOG_FIELDS)
        w.writeheader()
        w.writerows(rows)

    amp = dev.type == "cuda"
    for epoch in range(start, args.epochs):
        t0 = time.time()
        lr = poly_lr(epoch, args.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        loader.dataset.set_epoch(epoch)
        model.train()
        train_losses = []
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=C.AMP_DTYPE, enabled=amp):
                out = model(x)
            loss = W.compute_loss(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP_NORM)
            scaler.step(opt)
            scaler.update()
            train_losses.append(loss.item())
        val_loss, val_dice = validate(model, val_cases, args.k, dev)
        row = {"epoch": epoch, "lr": f"{lr:.6g}", "train_loss": f"{np.mean(train_losses):.5f}",
               "val_loss": f"{val_loss:.5f}", "val_dice": f"{val_dice:.5f}", "seed": seed}
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, LOG_FIELDS).writerow(row)
        msg = (f"epoch {epoch:4d}  lr {lr:.5f}  train {row['train_loss']}  "
               f"val {row['val_loss']}  Dice {row['val_dice']}  {time.time() - t0:.0f}s")
        if val_dice > best:
            best = val_dice
            save_checkpoint(run / "best.pt", model, opt, scaler, epoch + 1, best, config)
            msg += "  * best"
        if (epoch + 1) % C.CHECKPOINT_EVERY == 0 or epoch + 1 == args.epochs:
            save_checkpoint(latest, model, opt, scaler, epoch + 1, best, config)
        print(msg, flush=True)
    print(f"done; best val Dice {best:.4f}")


if __name__ == "__main__":
    main()
