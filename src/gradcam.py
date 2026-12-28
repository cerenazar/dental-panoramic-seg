"""Grad-CAM adapted to segmentation.

Classification Grad-CAM explains one class score. Here the score is S = sum of logits inside the predicted mask M.
For the target layer's activations A_k:  w_k = mean_ij dS/dA_k(i,j)   and   CAM = ReLU(sum_k w_k A_k):
w_k is the first-order effect of channel k on S, ReLU keeps only evidence that raises S.
Target layer: bottleneck (Model A, 16x32 cells) or layer4 (Model B, 8x16 cells), so maps are coarse by nature.

Reported per image:
- energy_in_teeth : share of CAM energy inside the true mask;  tooth_area is the same share for a uniform map (chance)
- energy_in_bright: share inside very bright tooth pixels (fillings, crowns, implants), with bright_area as chance

Usage: python src/gradcam.py --run-dir results/d1_unet_s0 --split val
       (--split test only works after evaluate.py --final)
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
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from dataset import load_pair, read_split  # noqa: E402
from evaluate import load_run, make_eval_dataset  # noqa: E402
from metrics import dice_iou  # noqa: E402
from utils import get_device  # noqa: E402

BRIGHT = 230  # 8-bit intensity above which a tooth pixel counts as restoration-like


def grad_cam(model: torch.nn.Module, layer: torch.nn.Module, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """x: (1,C,H,W). Returns CAM scaled to [0,1] and the predicted mask, both (H,W)."""
    store = {}

    def hook(_module, _inp, out):  # a fresh leaf also works when the encoder is frozen
        store["a"] = out.detach().requires_grad_()
        return store["a"]

    handle = layer.register_forward_hook(hook)
    try:
        logits = model(x)
        pred = logits.detach() > 0
        grad = torch.autograd.grad((logits * pred).sum(), store["a"])[0]
    finally:
        handle.remove()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["a"].detach()).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / cam.max().clamp(min=1e-12)).cpu().numpy(), pred[0, 0].cpu().numpy()


def energy_share(cam: np.ndarray, region: np.ndarray) -> float:
    total = cam.sum()
    return float(cam[region].sum() / total) if total > 0 else float("nan")


def analyse(run_dir: Path, split: str, results: Path) -> None:
    if split == "test" and not (results / "test_per_image.csv").exists():
        raise SystemExit("run evaluate.py --final first: the test split must not be looked at before that")
    device, ids = get_device(), read_split(split)
    model, cfg = load_run(run_dir, device)
    layer = model.layer4 if cfg["model"]["name"] == "resnet_unet" else model.bottleneck
    ds = make_eval_dataset(cfg, ids)
    rows, maps = [], {}
    for i, stem in enumerate(ids):
        cam, pred = grad_cam(model, layer, ds[i]["image"][None].to(device))
        img, gt = load_pair(stem); gt = gt.astype(bool); bright = gt & (img >= BRIGHT)
        dice = dice_iou(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])[0].item()
        rows.append({"id": stem, "dice": dice, "energy_in_teeth": energy_share(cam, gt), "tooth_area": gt.mean(),
                     "energy_in_bright": energy_share(cam, bright), "bright_area": bright.mean()})
        maps[stem] = (img, gt, pred, cam)
    df = pd.DataFrame(rows).sort_values("dice", ascending=False)
    df.to_csv(run_dir / f"gradcam_{split}.csv", index=False)
    print(f"{run_dir.name} on {split}: " + " | ".join(f"{c} {df[c].mean():.3f}" for c in df.columns[2:]))

    picks = [("best", r) for r in df.head(5).itertuples()] + [("worst", r) for r in df.tail(5).itertuples()]
    fig, axes = plt.subplots(len(picks), 3, figsize=(13, 2.3 * len(picks)), constrained_layout=True)
    for ax, title in zip(axes[0], ("X-ray", "Prediction (fill), truth (outline)", "Grad-CAM, truth (outline)")):
        ax.set_title(title)
    for row, (group, r) in zip(axes, picks):
        img, gt, pred, cam = maps[r.id]
        for ax in row:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
            ax.spines[:].set_visible(False)
        row[1].imshow(np.ma.masked_where(~pred, pred), cmap=matplotlib.colors.ListedColormap(["#00b894"]), alpha=0.5)
        heat = row[2].imshow(cam, cmap="magma", alpha=0.55, vmin=0, vmax=1)
        for ax in row[1:]:
            ax.contour(gt, levels=[0.5], colors="white", linewidths=0.7)
        row[0].set_ylabel(f"{group}\nid {r.id}\nDice {r.dice:.3f}\nin teeth {r.energy_in_teeth:.2f}",
                          rotation=0, ha="right", va="center")
    fig.colorbar(heat, ax=axes[:, 2], shrink=0.3, label="relative importance")
    out = run_dir / f"gradcam_{split}.png"
    fig.savefig(out, dpi=100); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    args = ap.parse_args()
    analyse(args.run_dir, args.split, args.run_dir.parent)
