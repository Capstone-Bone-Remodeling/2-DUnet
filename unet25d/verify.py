"""verify.py (step 3): pre-training checks. Run after plan.py, before train.py.

    python verify.py --plan plan.json            # all checks, all k in K_CHOICES
    python verify.py --plan plan.json --quick    # skip the overfit check

Prints PASS / WARN / FAIL per check and exits 1 if any check fails.

Checks (from the build spec)
----------------------------
 1. image and label shapes and dtypes
 2. label values in {0, 1}
 3. identical xy and z spacing across stacks
 4. mean intensity decreases with slice index (surface at index 0)
 5. every raw stack has >= K_MAX slices
 6. no specimen appears in two splits; folds cover train/val exactly once
 7. per-dye normalization gives mean ~ 0 and SD ~ 1
 8. augmentation keeps image and mask aligned
 9. a forward pass returns the expected output shapes
10. one batch can overfit in a few hundred steps
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import wiring as W

C = W.C
results: list[tuple[str, str]] = []


def report(status: str, name: str, msg: str = "") -> None:
    results.append((status, name))
    print(f"[{status}] {name}" + (f": {msg}" if msg else ""), flush=True)


def run(name, fn, *args):
    try:
        fn(name, *args)
    except Exception as e:  # a crash in a check is a failure of that check
        report("FAIL", name, f"{type(e).__name__}: {e}")


# ------------------------------------------------------------------ data checks
def c_shapes(name, root, cases, store):
    bad = []
    for c in cases:
        img = W.read_tiff(root / "imagesTr" / f"{c}.tif")
        lbl = W.read_tiff(root / "labelsTr" / f"{c}.tif")
        if img.ndim != 4 or img.shape[:2] != (C.K_MAX, C.N_DYES) or img.dtype != C.IMAGE_DTYPE:
            bad.append(f"{c} image {img.shape} {img.dtype}")
        if lbl.shape != img.shape[2:] or lbl.dtype != C.LABEL_DTYPE:
            bad.append(f"{c} label {lbl.shape} {lbl.dtype}")
        store[c] = (img.astype(np.float32), lbl)
    if bad:
        return report("FAIL", name, "; ".join(bad[:5]))
    shapes = sorted({tuple(v[0].shape) for v in store.values()})
    report("PASS", name, f"{len(cases)} cases, image shapes {shapes}")


def c_label_values(name, store):
    bad = [c for c, (_, l) in store.items() if not set(np.unique(l).tolist()) <= {0, 1}]
    if bad:
        return report("FAIL", name, f"values outside {{0, 1}} in {bad[:5]}")
    frac = np.mean([l.mean() for _, l in store.values()])
    report("PASS", name, f"mean cavity fraction {frac:.2%}")


def c_spacing(name, root, cases, plan):
    sp = np.array([W.read_spacing(root / "imagesTr" / f"{c}.tif") for c in cases])
    same = lambda a: np.allclose(a, a[0], rtol=C.SPACING_RTOL, atol=0)
    if not same(sp[:, 0]):
        return report("FAIL", name, f"z spacing differs: {sorted(set(sp[:, 0].round(4)))}")
    if not same(sp[:, 1:]):
        if plan.get("resample_xy"):
            return report("WARN", name, "xy spacing differs; plan.json resamples xy to "
                          f"{plan['target_spacing_xy']}")
        return report("FAIL", name, "xy spacing differs but plan.json does not resample; "
                      "re-run plan.py")
    report("PASS", name, f"(z, y, x) = {tuple(float(v) for v in sp[0])} um for all {len(cases)} stacks")


def c_depth(name, store):
    wrong, wobbly = [], []
    for c, (img, _) in store.items():
        m = img.mean(axis=(1, 2, 3))           # mean per slice, all dyes
        if m[0] <= m[-1]:
            wrong.append(c)
        elif np.any(np.diff(m) > 0):
            wobbly.append(c)
    if wrong:
        msg = f"slice 0 not brighter than slice {C.K_MAX - 1} in {wrong[:5]}"
        if C.SURFACE_RULE == "first":       # surface fixed by the lab, not by brightness
            return report("WARN", name, msg + "; accepted because contract.SURFACE_RULE = "
                          "'first' (slice 0 is the surface as acquired)")
        return report("FAIL", name, msg + "; surface may be at the wrong end")
    if wobbly:
        return report("WARN", name, f"mean not strictly decreasing in {wobbly[:5]}")
    report("PASS", name)


def c_raw_depth(name, root, cases):
    raw = root / "raw"
    if not raw.exists() or C.RAW_AXIS_ORDER is None:
        return report("WARN", name, "raw/ or contract.RAW_AXIS_ORDER missing; checked only "
                      f"that prepared stacks have K_MAX = {C.K_MAX} slices (check 1)")
    import tifffile
    short = []
    for c in cases:
        with tifffile.TiffFile(raw / f"{c}.tif") as tif:
            shape = tif.series[0].shape
        z = shape[C.RAW_AXIS_ORDER.upper().index("Z")]
        if z < C.K_MAX:
            short.append(f"{c} ({z})")
    if short:
        return report("FAIL", name, f"fewer than {C.K_MAX} slices: {short[:5]}")
    report("PASS", name)


def c_splits(name, plan, cases):
    spec = plan["specimen_of"]
    tv, test = set(plan["cases"]["train_val"]), set(plan["cases"]["test"])
    assert not tv & test, f"in train/val and test: {sorted(tv & test)}"
    assert tv | test == set(cases), "plan.json cases do not match the data; re-run plan.py"
    sets = {"test": test} | {f"fold{i}": set(f["val"]) for i, f in enumerate(plan["folds"])}
    owner = {}
    for split, cs in sets.items():
        for c in cs:
            s = spec[c]
            assert owner.get(s, split) == split, f"specimen {s} in {owner[s]} and {split}"
            owner[s] = split
    vals = [c for f in plan["folds"] for c in f["val"]]
    assert sorted(vals) == sorted(tv), "each train/val case must be validated exactly once"
    for i, f in enumerate(plan["folds"]):
        assert not set(f["train"]) & set(f["val"]), f"fold {i}: train/val overlap"
        assert set(f["train"]) | set(f["val"]) == tv, f"fold {i} does not cover train/val"
    report("PASS", name, f"{len(tv)} train/val, {len(test)} test, {len(plan['folds'])} folds, "
           f"{len(set(spec.values()))} specimens")


def c_norm(name, store, ks):
    worst = 0.0
    for img, _ in store.values():
        for k in ks:
            x = W.normalize(img[:k])
            worst = max(worst, np.abs(x.mean(axis=(0, 2, 3))).max(),
                        np.abs(x.std(axis=(0, 2, 3)) - 1).max())
    if worst > 1e-3:
        return report("FAIL", name, f"max deviation {worst:.2e}")
    report("PASS", name, f"max |mean|, |SD - 1| = {worst:.1e}")


def c_aug(name, store, plan):
    rng = np.random.default_rng(0)
    worst = 1.0
    for c, (img, lbl) in list(store.items())[:5]:
        # Every channel is a copy of the mask, so after any spatial transform each
        # channel thresholded at 0.5 must equal the transformed mask.
        fake = np.broadcast_to(lbl.astype(np.float32), img.shape).copy()
        for _ in range(4):
            start = W.sample_patch_start(lbl, plan["patch_size"], True, rng)
            x, y = W.spatial_transform(fake, lbl, start, plan["patch_size"],
                                       rng.uniform(-np.pi, np.pi), rng.uniform(0.7, 1.4))
            x, y = W.mirror(x, y, rng)
            for ch in x.reshape(-1, *y.shape):
                worst = min(worst, W.dice_iou(ch > 0.5, y)[0])
    if worst < 0.95:
        return report("FAIL", name, f"worst channel/mask Dice {worst:.3f} after augmentation")
    report("PASS", name, f"worst channel/mask Dice {worst:.3f} (rotation, scaling, mirroring)")


# ------------------------------------------------------------------ model checks
def c_forward(name, plan, ks, dev):
    msgs = []
    h, w = plan["patch_size"]
    for k in ks:
        model = W.build_model(plan, k).to(dev)
        x = torch.randn(2, C.in_channels(k), h, w, device=dev)
        with torch.no_grad():
            outs = model(x)
        expected = [(2, C.NUM_CLASSES, h // 2 ** i, w // 2 ** i)
                    for i in range(plan["n_deep_supervision_outputs"])]
        got = [tuple(o.shape) for o in outs]
        assert got == expected, f"k={k}: outputs {got}, expected {expected}"
        model.deep_supervision = False
        with torch.no_grad():
            assert tuple(model(x).shape) == expected[0]
        msgs.append(f"k={k}: {C.in_channels(k)} ch -> {len(got)} outputs")
    report("PASS", name, "; ".join(msgs))


def c_overfit(name, plan, store, k, dev):
    cases = [(i, l) for i, l in store.values()]
    loader = W.TrainBatches(cases, k, plan["batch_size"], plan["patch_size"], 20, seed=0,
                                 augment=False)
    for x, y in loader:
        if y.any():
            break
    C.check_batch(x, y, k)
    if dev.type == "cpu":
        # Shrink so a CPU run takes minutes. The crop must survive every downsampling with
        # >= 2 x 2 px left (instance norm needs > 1 pixel), so it is at least 2 * the total
        # stride; each sample's crop is centred on its own cavity so none is empty.
        factor = int(np.prod(plan["strides"]))
        s = min(max(128, 2 * factor), x.shape[-2], x.shape[-1])
        xs, ys = [], []
        for xi, yi in zip(x, y):
            fg = torch.nonzero(yi)
            cy, cx = [int(v) for v in fg[len(fg) // 2]] if len(fg) else (0, 0)
            y0 = int(np.clip(cy - s // 2, 0, x.shape[-2] - s))
            x0 = int(np.clip(cx - s // 2, 0, x.shape[-1] - s))
            xs.append(xi[:, y0:y0 + s, x0:x0 + s])
            ys.append(yi[y0:y0 + s, x0:x0 + s])
        x, y = torch.stack(xs), torch.stack(ys)
    x, y = x.to(dev), y.to(dev)
    steps = 300 if dev.type == "cuda" else 150
    torch.manual_seed(0)
    model = W.build_model(plan, k).to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)  # fast memorisation; not under test
    first = None
    for i in range(steps):
        opt.zero_grad()
        loss = W.compute_loss(model(x), y)
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        if i % 50 == 0:
            print(f"      step {i:3d}  loss {loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        pred = W.main_output(model(x)).argmax(1).cpu().numpy()
    dice = np.mean([W.dice_iou(p, t)[0] for p, t in zip(pred, y.cpu().numpy())])
    msg = f"k={k}: loss {first:.3f} -> {loss.item():.3f}, Dice {dice:.3f}"
    if loss.item() < 0.2 * first and dice > 0.9:
        return report("PASS", name, msg)
    report("FAIL", name, msg + " (expected loss < 20% of start and Dice > 0.9)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", default="plan.json")
    ap.add_argument("--k", type=int, nargs="+", default=list(C.K_CHOICES))
    ap.add_argument("--quick", action="store_true", help="skip the overfit check")
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    root = W.data_root(plan)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = W.list_cases(root)
    print(f"data {root}, {len(cases)} cases, device {dev}\n")

    store: dict = {}
    run("1. image/label shapes and dtypes", c_shapes, root, cases, store)
    if not store:
        sys.exit(1)
    run("2. label values in {0, 1}", c_label_values, store)
    run("3. identical xy and z spacing", c_spacing, root, cases, plan)
    run("4. mean intensity decreases with depth", c_depth, store)
    run(f"5. raw stacks have >= {C.K_MAX} slices", c_raw_depth, root, cases)
    run("6. splits disjoint by specimen", c_splits, plan, cases)
    run("7. per-dye normalization", c_norm, store, args.k)
    run("8. augmentation keeps image and mask aligned", c_aug, store, plan)
    run("9. forward pass shapes", c_forward, plan, args.k, dev)
    if args.quick:
        report("WARN", "10. overfit one batch", "skipped (--quick)")
    else:
        run("10. overfit one batch", c_overfit, plan, store, max(args.k), dev)

    fails = [n for s, n in results if s == "FAIL"]
    print(f"\n{len(results) - len(fails)}/{len(results)} checks passed without failure.")
    if fails:
        print("FAILED: " + ", ".join(fails))
        sys.exit(1)
    print("Next: a short run, e.g. `python train.py --plan plan.json --fold 0 --k 5 --epochs 50`.")


if __name__ == "__main__":
    main()
