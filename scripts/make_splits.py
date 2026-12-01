"""Create the single, fixed train/val/test split used by every experiment.

Exclusions (written to splits/excluded.txt with reasons):
- unlabeled images (annotation has no objects)
- the second member of each visually verified duplicate pair
  (see scripts/check_duplicates.py; lower id is kept, deterministically)

Run ONCE. The resulting splits/*.txt files are committed to the repo.

Usage:
    python scripts/make_splits.py [--seed 42]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ROOT = Path("data/Teeth Segmentation/Teeth Segmentation JSON/d2")

# Verified by eye: same timestamp (same scan, different contrast) or same-day retake.
VERIFIED_DUPLICATES = [
    ("92", "93"), ("403", "404"), ("85", "86"), ("249", "250"),
    ("222", "223"), ("50", "51"), ("357", "379"), ("25", "26"),
]
FRACTIONS = (0.70, 0.15, 0.15)


def tooth_ratio(root: Path, stem: str) -> float:
    return float((np.array(Image.open(root / "masks_machine" / f"{stem}.png")) > 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=Path("splits"))
    args = ap.parse_args()

    all_ids = sorted((p.name.split(".")[0] for p in (args.data_root / "ann").glob("*.jpg.json")), key=int)

    excluded = {}
    for s in all_ids:
        if not json.loads((args.data_root / "ann" / f"{s}.jpg.json").read_text())["objects"]:
            excluded[s] = "unlabeled"
    for a, b in VERIFIED_DUPLICATES:
        keep, drop = sorted((a, b), key=int)
        excluded[drop] = f"duplicate_of_{keep}"

    ids = [s for s in all_ids if s not in excluded]
    n = len(ids)
    n_train = round(n * FRACTIONS[0])
    n_val = round(n * FRACTIONS[1])

    rng = np.random.default_rng(args.seed)
    perm = [ids[i] for i in rng.permutation(n)]
    splits = {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:],
    }

    # Sanity checks: disjoint, complete, no duplicate partner kept
    sets = {k: set(v) for k, v in splits.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert set().union(*sets.values()) == set(ids)
    assert not any(b in set(ids) and a in set(ids) for a, b in VERIFIED_DUPLICATES)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, members in splits.items():
        (args.out_dir / f"{name}.txt").write_text("\n".join(sorted(members, key=int)) + "\n")
    (args.out_dir / "excluded.txt").write_text(
        "".join(f"{s}\t{r}\n" for s, r in sorted(excluded.items(), key=lambda kv: int(kv[0]))))

    print(f"Total {len(all_ids)} | excluded {len(excluded)} | used {n} (seed {args.seed})")
    for name, members in splits.items():
        r = np.array([tooth_ratio(args.data_root, s) for s in members])
        print(f"  {name:5s}: {len(members):3d} images | tooth ratio mean {r.mean():.4f} "
              f"std {r.std():.4f} min {r.min():.4f}")
    print(f"Written to {args.out_dir}/")


if __name__ == "__main__":
    main()
