"""Lower bound without learning: per-image Otsu threshold (bright = tooth).

Usage: python src/baseline_otsu.py        # validation split; the test split is handled by evaluate.py --final
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402
from dataset import load_pair, read_split  # noqa: E402
from metrics import dice_iou, hd95, pixel_accuracy  # noqa: E402


def otsu_rows(ids: list[str]) -> list[dict]:
    rows = []
    for stem in ids:
        img, mask = load_pair(stem)
        pred, gt = img > threshold_otsu(img), mask.astype(bool)
        p, g = torch.from_numpy(pred)[None], torch.from_numpy(gt)[None]
        dice, iou = dice_iou(p, g)
        rows.append({"id": stem, "dice": dice.item(), "iou": iou.item(),
                     "pixel_acc": pixel_accuracy(p, g).item(), "hd95": hd95(pred, gt)})
    return rows


if __name__ == "__main__":
    rows = otsu_rows(read_split("val"))
    print(f"Otsu on {len(rows)} validation images: " + " | ".join(
        f"{k} {np.mean([r[k] for r in rows]):.4f}" for k in ("dice", "iou", "hd95", "pixel_acc")))
