"""Figures for a finished run: learning curves + example predictions (VALIDATION split only).

Usage: python src/visualize.py --run-dir results/d1_unet_s0
Writes curves.png and val_predictions.png into the run folder.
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
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from dataset import TeethDataset, compute_train_stats, load_pair, read_split  # noqa: E402
from metrics import binarize  # noqa: E402
from models import build_model  # noqa: E402
from utils import get_device  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # colorblind-safe trio
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def plot_curves(run_dir: Path) -> Path:
    m = pd.read_csv(run_dir / "metrics.csv")
    best = m.loc[m.val_dice.idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    panels = [("Loss (BCE + Dice)" if "bce_dice" in (run_dir / "config.yaml").read_text() else "Loss",
               [("train_loss", "train", BLUE), ("val_loss", "validation", ORANGE)]),
              ("Validation overlap", [("val_dice", "Dice", BLUE), ("val_iou", "IoU", ORANGE)])]
    for ax, (title, series) in zip(axes, panels):
        for col, label, color in series:
            ax.plot(m.epoch, m[col], color=color, lw=2, label=label)
        ax.axvline(best.epoch, color=MUTED, lw=1, ls="--", label=f"best epoch ({int(best.epoch)})")
        ax.set_title(title, loc="left", color=INK); ax.set_xlabel("epoch", color=MUTED)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, labelcolor=INK)
    axes[1].set_ylim(0, 1)
    fig.suptitle(f"{run_dir.name}: best validation Dice {best.val_dice:.3f}", color=INK)
    out = run_dir / "curves.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def overlay(img: np.ndarray, layers: list[tuple[np.ndarray, str]], alpha: float = 0.5) -> np.ndarray:
    rgb = np.repeat(img[..., None] / 255.0, 3, axis=-1)
    for mask, color in layers:
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(matplotlib.colors.to_rgb(color))
    return rgb


@torch.no_grad()
def plot_predictions(run_dir: Path, k: int = 2) -> Path:
    """k best, k middle and k worst validation images by Dice, so the figure is not cherry-picked."""
    scores = pd.read_csv(run_dir / "val_per_image.csv", dtype={"id": str}).sort_values("dice", ascending=False)
    assert set(scores.id) <= set(read_split("val")), "only validation images may be shown here"
    mid = len(scores) // 2 - k // 2
    picks = [("best", r) for r in scores.head(k).itertuples()]
    picks += [("middle", r) for r in scores.iloc[mid:mid + k].itertuples()]
    picks += [("worst", r) for r in scores.tail(k).itertuples()]

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    device, norm = get_device(), ckpt["config"]["data"]["norm"]
    model = build_model(ckpt["config"]["model"])
    model.load_state_dict(ckpt["model"]); model.to(device).eval()
    mean, std = compute_train_stats(read_split("train")) if norm == "train" else (None, None)
    ds = TeethDataset([r.id for _, r in picks], norm=norm, mean=mean, std=std)

    fig, axes = plt.subplots(len(picks), 4, figsize=(16, 2.25 * len(picks)), constrained_layout=True)
    for col, title in enumerate(["X-ray", "Ground truth", "Prediction", "Comparison"]):
        axes[0, col].set_title(title, color=INK)
    for row, (group, r) in enumerate(picks):
        img, gt = load_pair(r.id); gt = gt.astype(bool)
        pred = binarize(model(ds[row]["image"][None].to(device)))[0, 0].cpu().numpy()
        cells = [overlay(img, []), overlay(img, [(gt, AQUA)]), overlay(img, [(pred, AQUA)]),
                 overlay(img, [(pred & gt, AQUA), (pred & ~gt, ORANGE), (gt & ~pred, BLUE)], alpha=0.6)]
        for ax, cell in zip(axes[row], cells):
            ax.imshow(cell); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
        axes[row, 0].set_ylabel(f"{group}\nid {r.id}\nDice {r.dice:.3f}", rotation=0, ha="right", va="center", color=INK)
    fig.legend(handles=[Patch(color=AQUA, label="correct tooth"), Patch(color=ORANGE, label="false positive"),
                        Patch(color=BLUE, label="missed tooth")], loc="outside lower right", ncol=3, frameon=False)
    out = run_dir / "val_predictions.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()
    print("saved", plot_curves(args.run_dir))
    print("saved", plot_predictions(args.run_dir))
