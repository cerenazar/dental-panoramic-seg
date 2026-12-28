"""Run every planned training in order: D1 (9 runs), D2 (6), then D3 + D4 (6) on the D1 winner.

Finished runs are skipped and interrupted ones resume, so after a lost session just start it again.
The D3/D4 configs are derived from the D1 winner (mean VALIDATION Dice) and written to configs/.

Usage: python scripts/run_experiments.py --out-dir results [--seeds 0 1 2] [--d5]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, "src")
from evaluate import D1, D2, MODEL_A, MODEL_B, SEEDS, best_config  # noqa: E402

CONFIGS = Path("configs")


def derive(base: str, name: str, comment: str, **changes) -> str:
    cfg = yaml.safe_load((CONFIGS / f"{base}.yaml").read_text())
    cfg["name"] = name
    if "loss" in changes:
        cfg["loss"] = changes.pop("loss")
    cfg["data"].update(changes)
    (CONFIGS / f"{name}.yaml").write_text(f"# {comment} (base: {base}, chosen by validation Dice)\n"
                                          + yaml.safe_dump(cfg, sort_keys=False))
    return name


def run(configs, seeds, out_dir: Path) -> None:
    for s in seeds:  # seed by seed: a partial result already compares all models
        for c in configs:
            print(f"\n=== {c} | seed {s} ===", flush=True)
            subprocess.run([sys.executable, "-u", "src/train.py", "--config", str(CONFIGS / f"{c}.yaml"),
                            "--seed", str(s), "--out-dir", str(out_dir)], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--d5", action="store_true", help="also run the optional data-size experiment (12 runs)")
    args = ap.parse_args()

    run(D1 + D2, args.seeds, args.out_dir)
    if set(args.seeds) != set(SEEDS):
        raise SystemExit("D3/D4 need the D1 winner, which needs all seeds. Stopping after D1 + D2.")
    base = best_config(args.out_dir, D1)
    print(f"\nD1 winner on validation: {base}")
    run([derive(base, "d3_bce", "D3 — BCE only", loss="bce"),
         derive(base, "d4_noaug", "D4 — no augmentation", augment=False)], args.seeds, args.out_dir)
    if args.d5:
        bases = {"unet": MODEL_A, "resunet": best_config(args.out_dir, MODEL_B)}
        run([derive(b, f"d5_{k}_{int(f * 100)}", f"D5 — {int(f * 100)}% of the training split", train_fraction=f)
             for f in (0.25, 0.5) for k, b in bases.items()], args.seeds, args.out_dir)
