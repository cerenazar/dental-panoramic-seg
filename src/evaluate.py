"""Summaries over seeds, and the ONE-TIME evaluation on the test split.

Usage:
    python src/evaluate.py --results-dir results            # validation table, usable any time
    python src/evaluate.py --results-dir results --final    # test split: once, after ALL runs are finished

--final refuses to run if a planned run is missing or if test results already exist (course rule #3).
"Best" models are always chosen by validation Dice, never by test Dice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from baseline_otsu import otsu_rows  # noqa: E402
from dataset import TeethDataset, compute_train_stats, read_split  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from models import build_model  # noqa: E402
from utils import get_device  # noqa: E402

SEEDS = (0, 1, 2)
MODEL_A = "d1_unet"
D1 = (MODEL_A, "d1_resunet_random", "d1_resunet_imagenet")
D2 = ("d2_resunet_partial", "d2_resunet_full")
ABLATIONS = ("d3_bce", "d4_noaug")
D5 = ("d5_unet_25", "d5_resunet_25", "d5_unet_50", "d5_resunet_50")
ALL = D1 + D2 + ABLATIONS + D5
MODEL_B = D1[1:] + D2
METRICS = ["dice", "iou", "hd95", "pixel_acc"]


def load_run(run_dir: Path, device: torch.device):
    """Best checkpoint of a run -> (model in eval mode, config)."""
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]["model"], load_pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["config"]


def make_eval_dataset(cfg: dict, ids: list[str]) -> TeethDataset:
    norm = cfg["data"]["norm"]
    mean, std = compute_train_stats(read_split("train")) if norm == "train" else (None, None)
    return TeethDataset(ids, norm=norm, mean=mean, std=std)


@torch.no_grad()
def predict_rows(run_dir: Path, ids: list[str], device: torch.device) -> list[dict]:
    model, cfg = load_run(run_dir, device)
    rows = []
    for batch in DataLoader(make_eval_dataset(cfg, ids), batch_size=8):
        m = compute_metrics(model(batch["image"].to(device)), batch["mask"].to(device))
        rows += [{"id": i, **{k: m[k][j] for k in METRICS}} for j, i in enumerate(batch["id"])]
    return rows


def val_scores(results: Path, configs) -> pd.DataFrame:
    """One row per finished run: config, seed and mean validation metrics."""
    rows = []
    for c in configs:
        for s in SEEDS:
            f = results / f"{c}_s{s}" / "summary.json"
            if f.exists():
                d = json.loads(f.read_text())
                rows.append({"config": c, "seed": s, "best_epoch": d["best_epoch"], "epochs_run": d["epochs_run"],
                             **{k: d[f"val_{k}"] for k in METRICS}})
    return pd.DataFrame(rows, columns=["config", "seed", "best_epoch", "epochs_run", *METRICS])


def best_config(results: Path, configs) -> str:
    """Highest mean validation Dice; every candidate needs all seeds."""
    v = val_scores(results, configs)
    counts = v.groupby("config").seed.nunique()
    missing = [c for c in configs if counts.get(c, 0) < len(SEEDS)]
    if missing:
        raise SystemExit(f"cannot choose the best model yet, unfinished: {missing}")
    return v.groupby("config").dice.mean().idxmax()


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    """mean and std over seeds of the per-run mean metrics."""
    g = per_seed.groupby("config", sort=False)[METRICS]
    out = g.agg(["mean", "std"]); out.columns = [f"{a}_{b}" for a, b in out.columns]
    out.insert(0, "n_seeds", per_seed.groupby("config", sort=False).size())
    return out.reset_index()


def paired_test(per_image: pd.DataFrame, a: str, b: str) -> dict:
    """Two-sided Wilcoxon signed-rank test on per-image Dice, averaged over seeds first."""
    d = per_image.groupby(["config", "id"]).dice.mean().unstack("config")
    diff = d[b] - d[a]
    stat, p = wilcoxon(d[b], d[a])
    return {"a": a, "b": b, "n_images": len(diff), "mean_diff_b_minus_a": float(diff.mean()),
            "median_diff_b_minus_a": float(diff.median()), "b_better_on": int((diff > 0).sum()),
            "statistic": float(stat), "p_value": float(p)}


def final_test(results: Path) -> None:
    out = results / "test_per_image.csv"
    if out.exists():
        raise SystemExit(f"{out} exists: the test split has already been used. It is evaluated only once.")
    configs = ALL
    missing = [f"{c}_s{s}" for c in configs for s in SEEDS if not (results / f"{c}_s{s}" / "summary.json").exists()]
    if missing:
        raise SystemExit(f"--final needs every planned run first. Missing: {missing}")
    best_b = best_config(results, MODEL_B)  # chosen on validation BEFORE the test split is read

    device, ids = get_device(), read_split("test")
    assert not set(ids) & set(read_split("train") + read_split("val")), "split overlap"
    rows = []
    for c in configs:
        for s in SEEDS:
            rows += [{"config": c, "seed": s, **r} for r in predict_rows(results / f"{c}_s{s}", ids, device)]
            print("evaluated", c, s)
    rows += [{"config": "otsu", "seed": 0, **r} for r in otsu_rows(ids)]
    df = pd.DataFrame(rows)
    table = summarize(df.groupby(["config", "seed"], sort=False)[METRICS].mean().reset_index())
    test = paired_test(df, MODEL_A, best_b)

    table.to_csv(results / "test_summary.csv", index=False)
    (results / "wilcoxon.json").write_text(json.dumps(test, indent=2))
    df.to_csv(out, index=False)  # last: its existence marks the test split as used
    print(table.round(4).to_string(index=False)); print(json.dumps(test, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--final", action="store_true", help="evaluate the test split (once)")
    args = ap.parse_args()
    if args.final:
        final_test(args.results_dir)
    else:
        v = val_scores(args.results_dir, ALL)
        if v.empty:
            raise SystemExit("no finished runs yet")
        table = summarize(v)
        v.to_csv(args.results_dir / "val_runs.csv", index=False)
        table.to_csv(args.results_dir / "val_summary.csv", index=False)
        print("VALIDATION, mean/std over seeds"); print(table.round(4).to_string(index=False))
