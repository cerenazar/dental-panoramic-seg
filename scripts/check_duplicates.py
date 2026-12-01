"""Find exact and near-duplicate images to prevent train/test leakage.

- Exact: MD5 of decoded pixel data.
- Near: Pearson correlation of z-normalized 64x128 thumbnails. Pairs with
  corr >= threshold are candidates and MUST be checked visually.

Why not a perceptual hash (dHash)? All panoramic X-rays share the same global
layout, so an 8x8 dHash puts ~1400 unrelated pairs within Hamming distance 6.

Threshold 0.94 was chosen by visual inspection of the top-ranked pairs:
every pair >= 0.943 was the same scan (identical burned-in timestamp) or a
same-day retake; the next pair (0.930) was a different patient.

Usage:
    python scripts/check_duplicates.py [--data-root DIR] [--threshold 0.94]
Writes results/duplicates.csv (one row per candidate pair).
"""
import argparse
import csv
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ROOT = Path("data/Teeth Segmentation/Teeth Segmentation JSON/d2")
THUMB = (128, 64)  # (W, H), keeps the ~2:1 aspect ratio


def load(paths):
    md5s, thumbs = [], []
    for p in paths:
        img = Image.open(p)
        md5s.append(hashlib.md5(np.asarray(img).tobytes()).hexdigest())
        t = np.asarray(img.convert("L").resize(THUMB, Image.BILINEAR), dtype=np.float32).ravel()
        thumbs.append((t - t.mean()) / (t.std() + 1e-8))  # z-normalize: insensitive to brightness/contrast
    return md5s, np.stack(thumbs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--threshold", type=float, default=0.94)
    ap.add_argument("--out", type=Path, default=Path("results/duplicates.csv"))
    args = ap.parse_args()

    paths = sorted((args.data_root / "img").glob("*.jpg"), key=lambda p: int(p.stem))
    ids = [p.stem for p in paths]
    md5s, X = load(paths)
    corr = X @ X.T / X.shape[1]  # Pearson correlation of z-scored vectors

    pairs = []
    for i, j in combinations(range(len(ids)), 2):
        exact = md5s[i] == md5s[j]
        if exact or corr[i, j] >= args.threshold:
            pairs.append({"id_a": ids[i], "id_b": ids[j], "exact": exact, "corr": round(float(corr[i, j]), 4)})
    pairs.sort(key=lambda r: -r["corr"])

    iu = np.triu_indices(len(ids), 1)
    print(f"Images: {len(ids)} | pair correlation median {np.median(corr[iu]):.3f}, "
          f"99.9th pct {np.percentile(corr[iu], 99.9):.3f}")
    print(f"Exact pairs: {sum(r['exact'] for r in pairs)} | candidates >= {args.threshold}: {len(pairs)}")
    for r in pairs:
        print(f"  {r['id_a']:>4} ~ {r['id_b']:>4}  corr={r['corr']:.4f}  exact={r['exact']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id_a", "id_b", "exact", "corr"])
        w.writeheader(); w.writerows(pairs)
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
