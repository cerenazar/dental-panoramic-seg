"""Report tables and figures from the saved per-image results (no model is run here).

Usage:
    python scripts/analyze_results.py --split val     # dry run on validation results
    python scripts/analyze_results.py --split test    # after evaluate.py --final

Reads per-image CSV files only, so it can be repeated freely without touching the test images.
The only pre-planned test is Model A vs best Model B (wilcoxon.json). The comparisons written to
comparisons.csv are EXPLORATORY and carry Holm-corrected p-values.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import ALL, D1, D2, MODEL_A, MODEL_B, SEEDS, best_config, paired_test, summarize  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
NAMES = {
    "d1_unet": "Model A (U-Net)", "d1_resunet_random": "B, rastgele başlangıç",
    "d1_resunet_imagenet": "B, ImageNet", "d2_resunet_partial": "B, kısmi dondurma",
    "d2_resunet_full": "B, tam dondurma", "d3_bce": "A, yalnızca BCE", "d4_noaug": "A, artırma yok",
}
METRICS = ["dice", "iou", "hd95", "pixel_acc"]
comma = FuncFormatter(lambda v, _: f"{v:.3f}".rstrip("0").rstrip(".").replace(".", ","))


def load_per_image(results: Path, split: str) -> pd.DataFrame:
    if split == "test":
        return pd.read_csv(results / "test_per_image.csv")
    frames = [pd.read_csv(f).assign(config=c, seed=s) for c in ALL for s in SEEDS
              if (f := results / f"{c}_s{s}" / "val_per_image.csv").exists()]
    return pd.concat(frames, ignore_index=True)


def bootstrap_ci(diff: np.ndarray, n: int = 10_000) -> tuple[float, float]:
    """95% percentile interval of the mean paired difference; images are resampled."""
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def holm(p: np.ndarray) -> np.ndarray:
    order, adj, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def comparisons(df: pd.DataFrame, best_b: str) -> pd.DataFrame:
    pairs = [("d1_resunet_random", "d1_resunet_imagenet"), ("d1_resunet_imagenet", "d2_resunet_partial"),
             ("d1_resunet_imagenet", "d2_resunet_full"), ("d3_bce", MODEL_A), ("d4_noaug", MODEL_A),
             ("d5_unet_25", "d5_resunet_25"), ("d5_unet_50", "d5_resunet_50")]
    wide = df.groupby(["config", "id"]).dice.mean().unstack("config")
    rows = []
    for a, b in [(MODEL_A, best_b)] + pairs:
        if a in wide and b in wide:
            lo, hi = bootstrap_ci((wide[b] - wide[a]).to_numpy())
            rows.append({"planned": (a, b) == (MODEL_A, best_b), **paired_test(df, a, b), "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    out["p_holm_exploratory"] = np.nan
    out.loc[~out.planned, "p_holm_exploratory"] = holm(out.loc[~out.planned, "p_value"].to_numpy())
    return out


def style(ax, grid_axis: str) -> None:
    ax.grid(axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(colors=MUTED)


def fig_configs(per_seed: pd.DataFrame, split_tr: str, out: Path) -> None:
    configs = [c for c in NAMES if c in set(per_seed.config)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, constrained_layout=True)
    for ax, (metric, title) in zip(axes, [("dice", "Dice (yüksek daha iyi)"), ("hd95", "HD95, piksel (düşük daha iyi)")]):
        for y, c in enumerate(configs):
            v = per_seed.loc[per_seed.config == c, metric]
            ax.scatter(v, [y] * len(v), s=42, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=2,
                       label="tek tohum" if y == 0 else None)
            ax.scatter(v.mean(), y, s=80, marker="D", color=ORANGE, edgecolor="white", zorder=3,
                       label="3 tohum ortalaması" if y == 0 else None)
        ax.set_title(title, loc="left", color=INK, fontsize=11); ax.margins(x=0.12)
        ax.xaxis.set_major_formatter(comma); style(ax, "x")
    axes[0].set_yticks(range(len(configs)), [NAMES[c] for c in configs], color=INK); axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle(f"Yapılandırmaların {split_tr} başarımı", color=INK)
    fig.savefig(out, dpi=200); plt.close(fig)


def fig_data_amount(per_seed: pd.DataFrame, best_b: str, n_train: int, split_tr: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4), constrained_layout=True)
    series = [("Model A (U-Net)", ("d5_unet_25", "d5_unet_50", MODEL_A), BLUE, "o"),
              (NAMES[best_b], ("d5_resunet_25", "d5_resunet_50", best_b), ORANGE, "s")]
    for name, configs, color, marker in series:
        g = per_seed.groupby("config").dice.agg(["mean", "std"]).loc[list(configs)]
        ax.errorbar([25, 50, 100], g["mean"], yerr=g["std"], color=color, marker=marker, ms=8, lw=2, capsize=4, label=name)
    ax.set_xticks([25, 50, 100], [f"%{p}\n({round(n_train * p / 100)} görüntü)" for p in (25, 50, 100)])
    ax.set_xlabel("eğitim kümesinin kullanılan oranı", color=MUTED); ax.set_ylabel(f"{split_tr} Dice", color=MUTED)
    ax.yaxis.set_major_formatter(comma); style(ax, "y"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("Eğitim verisi miktarı ve Dice (ortalama ± std, 3 tohum)", loc="left", color=INK, fontsize=11)
    fig.savefig(out, dpi=200); plt.close(fig)


def fig_convergence(results: Path, out: Path) -> None:
    """Validation Dice during training; the curve stops where the first of the three seeds stopped."""
    fig, ax = plt.subplots(figsize=(6.6, 4), constrained_layout=True)
    for c, color, ls in zip(D1, (BLUE, AQUA, ORANGE), ("-", "--", "-.")):
        runs = pd.concat([pd.read_csv(results / f"{c}_s{s}" / "metrics.csv").set_index("epoch").val_dice
                          for s in SEEDS], axis=1).dropna()
        ax.plot(runs.index, runs.mean(axis=1), color=color, ls=ls, lw=2, label=NAMES[c])
        ax.fill_between(runs.index, runs.min(axis=1), runs.max(axis=1), color=color, alpha=0.15, lw=0)
    ax.set_ylim(0.8, 0.925); ax.yaxis.set_major_formatter(comma); style(ax, "y")
    ax.set_xlabel("epok", color=MUTED); ax.set_ylabel("doğrulama Dice", color=MUTED)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Yakınsama (çizgi: 3 tohum ortalaması, bant: en düşük–en yüksek)", loc="left", color=INK, fontsize=11)
    fig.savefig(out, dpi=200); plt.close(fig)


def fig_paired(df: pd.DataFrame, best_b: str, out: Path) -> None:
    wide = df.groupby(["config", "id"]).dice.mean().unstack("config")
    a, b = wide[MODEL_A], wide[best_b]
    lim = (min(a.min(), b.min()) - 0.01, max(a.max(), b.max()) + 0.01)
    fig, ax = plt.subplots(figsize=(4.8, 4.8), constrained_layout=True)
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--"); ax.scatter(a, b, s=34, color=BLUE, edgecolor="white", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal"); style(ax, "both")
    ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
    ax.set_xlabel(f"{NAMES[MODEL_A]} Dice", color=MUTED); ax.set_ylabel(f"{NAMES[best_b]} Dice", color=MUTED)
    ax.set_title(f"Görüntü başına Dice (n = {len(a)}, 3 tohum ort.)", loc="left", color=INK, fontsize=11)
    fig.savefig(out, dpi=200); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or ROOT / "report" / "figures" / args.split
    out.mkdir(parents=True, exist_ok=True)

    df = load_per_image(args.results_dir, args.split)
    split_tr = {"val": "doğrulama", "test": "test"}[args.split]
    best_b = best_config(args.results_dir, MODEL_B)  # chosen on validation in both modes
    per_seed = df.groupby(["config", "seed"], sort=False)[METRICS].mean().reset_index()
    summarize(per_seed).to_csv(out / "summary.csv", index=False)
    comp = comparisons(df, best_b); comp.to_csv(out / "comparisons.csv", index=False)
    per_image = df.groupby(["config", "id"]).dice.mean().unstack("config")
    per_image[[MODEL_A, best_b]].describe(percentiles=[.05, .25, .5, .75]).to_csv(out / "per_image_spread.csv")

    fig_configs(per_seed, split_tr, out / "configs.png")
    fig_convergence(args.results_dir, out / "convergence.png")
    fig_paired(df, best_b, out / "paired.png")
    if set(per_seed.config) >= {"d5_unet_25", "d5_resunet_25", "d5_unet_50", "d5_resunet_50"}:
        n_train = len((ROOT / "splits" / "train.txt").read_text().split())
        fig_data_amount(per_seed, best_b, n_train, split_tr, out / "data_amount.png")
    print("best B by validation:", best_b); print(comp.round(4).to_string(index=False))
    print("lowest Dice, Model A:", per_image[MODEL_A].nsmallest(5).round(3).to_dict())


if __name__ == "__main__":
    main()
