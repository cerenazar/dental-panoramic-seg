"""Dataset statistics: image resolution and tooth-pixel ratio.

Fills [ÇÖZÜNÜRLÜK] and [ORAN] in the proposal form and justifies design
choices (input size, Dice loss for class imbalance).

Usage:
    python scripts/data_stats.py [--data-root DIR] [--out results/data_stats.csv]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ROOT = Path("data/Teeth Segmentation/Teeth Segmentation JSON/d2")


def collect(root: Path):
    rows = []
    for ann_path in sorted((root / "ann").glob("*.jpg.json"), key=lambda p: int(p.name.split(".")[0])):
        stem = ann_path.name.split(".")[0]
        ann = json.loads(ann_path.read_text())
        n_obj = len(ann["objects"])

        img = Image.open(root / "img" / f"{stem}.jpg")
        mask = np.array(Image.open(root / "masks_machine" / f"{stem}.png"))
        assert mask.ndim == 2, f"{stem}: expected single-channel class-index mask"
        assert mask.shape == (img.height, img.width), f"{stem}: image/mask size mismatch"

        rows.append({
            "id": stem,
            "width": img.width,
            "height": img.height,
            "mode": img.mode,
            "n_objects": n_obj,
            "n_classes_in_mask": int((np.unique(mask) > 0).sum()),
            "tooth_ratio": float((mask > 0).mean()),  # binarize: any tooth class -> 1
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/data_stats.csv"))
    args = ap.parse_args()

    rows = collect(args.data_root)
    unlabeled = [r["id"] for r in rows if r["n_objects"] == 0]
    labeled = [r for r in rows if r["n_objects"] > 0]

    print(f"Total images: {len(rows)} | unlabeled: {len(unlabeled)} {unlabeled} | used: {len(labeled)}")
    print("Image modes:", Counter(r["mode"] for r in rows))

    sizes = Counter((r["width"], r["height"]) for r in labeled)
    print(f"Distinct resolutions (W x H): {len(sizes)}")
    for (w, h), n in sizes.most_common(10):
        print(f"  {w} x {h}: {n} images (aspect W/H = {w / h:.2f})")
    ws = np.array([r["width"] for r in labeled]); hs = np.array([r["height"] for r in labeled])
    print(f"Width  min/median/max: {ws.min()} / {int(np.median(ws))} / {ws.max()}")
    print(f"Height min/median/max: {hs.min()} / {int(np.median(hs))} / {hs.max()}")

    ratio = np.array([r["tooth_ratio"] for r in labeled])
    print(f"Tooth pixel ratio: mean {ratio.mean():.4f}, std {ratio.std():.4f}, "
          f"min {ratio.min():.4f}, median {np.median(ratio):.4f}, max {ratio.max():.4f}")

    n_teeth = np.array([r["n_classes_in_mask"] for r in labeled])
    print(f"Teeth per image: mean {n_teeth.mean():.1f}, min {n_teeth.min()}, max {n_teeth.max()}")

    # Sanity: mask classes should match annotation object count
    mismatch = [r["id"] for r in labeled if r["n_classes_in_mask"] != r["n_objects"]]
    print(f"Images where #mask classes != #annotation objects: {len(mismatch)} {mismatch[:10]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Per-image stats written to {args.out}")


if __name__ == "__main__":
    main()
