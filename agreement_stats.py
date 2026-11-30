"""
Agreement statistics for the CDR testing plan: compare an automatic method with a manual reference.

    Bland-Altman      bias and 95% limits of agreement for paired continuous values (counts, ratios)
    Cohen's kappa     agreement of D/M/R types beyond chance (plain and linear-weighted)
    Dice / IoU        overlap of two binary masks (ROIs or dye masks)
    CV                coefficient of variation of repeated runs (reproducibility)

Command line, on any CSV with one row per sample:
    python agreement_stats.py data.csv --auto nn_polygon_ratio --manual manual_ratio \
        --auto-type nn_polygon_type --manual-type manual_type --label case --scale 100 --unit "%"
Writes a summary to the console and a Bland-Altman plot next to the CSV (or to --out).

As a library:
    from agreement_stats import bland_altman, cohen_kappa, dice, iou, coefficient_of_variation
"""
import argparse
from pathlib import Path

import numpy as np

TYPES = ("R", "M", "D")       # ordered low -> high ratio, used for weighted kappa


def bland_altman(auto, manual):
    """Return dict with bias, SD of differences, 95% limits of agreement, and their 95% CIs (Bland & Altman 1999)."""
    a, m = np.asarray(auto, float), np.asarray(manual, float)
    diff = a - m
    n = len(diff)
    bias, sd = diff.mean(), diff.std(ddof=1)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    t = _t975(n - 1)
    se_bias = sd / np.sqrt(n)
    se_loa = sd * np.sqrt(3 / n)
    return {"n": n, "mean": (a + m) / 2, "diff": diff, "bias": bias, "sd": sd, "loa": (lo, hi),
            "bias_ci": (bias - t * se_bias, bias + t * se_bias),
            "loa_lo_ci": (lo - t * se_loa, lo + t * se_loa), "loa_hi_ci": (hi - t * se_loa, hi + t * se_loa)}


def plot_bland_altman(res, path, labels=None, unit="", title="Bland-Altman"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=200)
    ax.scatter(res["mean"], res["diff"], color="#7C1712", zorder=3)
    if labels is not None:
        for x, y, s in zip(res["mean"], res["diff"], labels):
            ax.annotate(str(s), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.axhline(res["bias"], color="#3E5C76", lw=1.2, label=f"bias {res['bias']:+.2f}{unit}")
    for v in res["loa"]:
        ax.axhline(v, color="#3E5C76", lw=1, ls="--")
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xlabel(f"Mean of automatic and manual{f' ({unit})' if unit else ''}", fontsize=8)
    ax.set_ylabel(f"Automatic − manual{f' ({unit})' if unit else ''}", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="best",
              title=f"95% LoA {res['loa'][0]:+.2f} to {res['loa'][1]:+.2f}", title_fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cohen_kappa(a, b, categories=TYPES, weights=None):
    """Cohen's kappa for two label lists. weights=None (plain) or 'linear' (for ordered categories)."""
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    i, j = np.indices((k, k))
    w = (i != j).astype(float) if weights is None else np.abs(i - j) / (k - 1)
    denom = (w * exp).sum()
    return 1.0 if denom == 0 else 1 - (w * obs).sum() / denom


def agreement_ci(k, n):
    """Exact (Clopper-Pearson) 95% CI for k agreements out of n."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


def coefficient_of_variation(values):
    v = np.asarray(values, float)
    return v.std(ddof=1) / v.mean()


def _t975(df):
    try:
        from scipy.stats import t
        return t.ppf(0.975, df)
    except ImportError:
        return 1.96


def main():
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--auto", required=True, help="column with the automatic value")
    p.add_argument("--manual", required=True, help="column with the manual (reference) value")
    p.add_argument("--auto-type", help="column with the automatic D/M/R type")
    p.add_argument("--manual-type", help="column with the manual D/M/R type")
    p.add_argument("--label", help="column used to label points on the plot")
    p.add_argument("--scale", type=float, default=1.0, help="multiply values, e.g. 100 for ratios -> %%")
    p.add_argument("--unit", default="")
    p.add_argument("--out", help="plot file (default: <csv>_bland_altman.png)")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    res = bland_altman(df[args.auto] * args.scale, df[args.manual] * args.scale)
    u = args.unit
    print(f"Bland-Altman ({args.auto} vs {args.manual}), n = {res['n']}")
    print(f"  bias        {res['bias']:+.3f}{u}   95% CI {res['bias_ci'][0]:+.3f} to {res['bias_ci'][1]:+.3f}")
    print(f"  SD of diff  {res['sd']:.3f}{u}")
    print(f"  95% LoA     {res['loa'][0]:+.3f} to {res['loa'][1]:+.3f}{u}")
    print(f"  mean |diff| {np.abs(res['diff']).mean():.3f}{u}")
    out = Path(args.out) if args.out else Path(args.csv).with_name(Path(args.csv).stem + "_bland_altman.png")
    plot_bland_altman(res, out, df[args.label] if args.label else None, u)
    print(f"  plot        {out}")

    if args.auto_type and args.manual_type:
        a, m = df[args.auto_type].tolist(), df[args.manual_type].tolist()
        k = sum(x == y for x, y in zip(a, m))
        lo, hi = agreement_ci(k, len(a))
        print(f"Type agreement  {k}/{len(a)} = {k / len(a):.0%}   exact 95% CI {lo:.0%} to {hi:.0%}")
        print(f"  Cohen's kappa          {cohen_kappa(a, m):.3f}")
        print(f"  linear-weighted kappa  {cohen_kappa(a, m, weights='linear'):.3f}")


if __name__ == "__main__":
    main()
