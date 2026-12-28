"""Training loop: AdamW + cosine LR, AMP, early stopping on val Dice, best checkpoint.

The TEST split is never read here (course rule #3). Use evaluate.py --final, once.

Usage:
    python src/train.py --config configs/d1_unet.yaml --seed 0
    python src/train.py --config configs/d1_unet.yaml --overfit-batch       # debug: memorize 1 batch
    python src/train.py --config configs/d1_unet.yaml --smoke               # 2 epochs on a tiny subset

If a session dies, rerun the same command: it resumes from last.pt. Finished runs are skipped.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import TeethDataset, compute_train_stats, read_split  # noqa: E402
from losses import build_loss  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from models import build_model, count_params  # noqa: E402
from transforms import PairedAugment  # noqa: E402
from utils import collect_env_info, get_device, make_generator, seed_worker, set_seed  # noqa: E402

SPLIT_SEED = 42  # fixed: train_fraction subsets must not change with the training seed
SAVE_EVERY = 5   # epochs between resumable checkpoints (limits Drive traffic)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def make_datasets(cfg: dict, train_ids: list[str], val_ids: list[str], augment: bool):
    norm = cfg["data"]["norm"]
    mean = std = None
    if norm == "train":
        mean, std = compute_train_stats(read_split("train"))  # always FULL train split stats
    aug = PairedAugment() if augment else None
    train_ds = TeethDataset(train_ids, norm=norm, mean=mean, std=std, augment=aug)
    val_ds = TeethDataset(val_ids, norm=norm, mean=mean, std=std, augment=None)
    return train_ds, val_ds


def make_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    lr = float(cfg["optim"]["lr"])
    wd = float(cfg["optim"]["weight_decay"])
    if hasattr(model, "param_groups"):  # Model B: separate (lower) LR for fine-tuned encoder
        groups = model.param_groups(lr=lr, encoder_lr=float(cfg["optim"]["encoder_lr"]))
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=wd)


def subset_train(ids: list[str], fraction: float) -> list[str]:
    if fraction >= 1.0:
        return ids
    rng = np.random.default_rng(SPLIT_SEED)
    k = max(1, round(len(ids) * fraction))
    return sorted(rng.choice(ids, size=k, replace=False).tolist(), key=int)


# --------------------------------------------------------------------------- #
# Resumable checkpoints
# --------------------------------------------------------------------------- #
def atomic_save(obj: dict, path: Path) -> None:
    """Write to a temp file first, so a killed session cannot leave a half-written checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_rng_state(loader_gen: torch.Generator) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(), "loader": loader_gen.get_state()}


def set_rng_state(state: dict, loader_gen: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    loader_gen.set_state(state["loader"])


# --------------------------------------------------------------------------- #
# One epoch
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, use_amp) -> float:
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = loss_fn(logits, y)  # computed in fp32 inside the loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * x.size(0); n += x.size(0)
    return total / n


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, use_amp, with_hd95=False) -> dict:
    model.eval()
    per_image = {"id": [], "dice": [], "iou": [], "pixel_acc": []}
    if with_hd95:
        per_image["hd95"] = []
    total, n = 0.0, 0
    for batch in loader:
        x = batch["image"].to(device); y = batch["mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        total += loss_fn(logits, y).item() * x.size(0); n += x.size(0)
        m = compute_metrics(logits, y, with_hd95=with_hd95)
        per_image["id"] += list(batch["id"])
        for k in m:
            per_image[k] += m[k]
    summary = {"loss": total / n}
    summary.update({k: float(np.mean(v)) for k, v in per_image.items() if k != "id"})
    return {"summary": summary, "per_image": per_image}


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def overfit_one_batch(cfg: dict, steps: int, device: torch.device) -> bool:
    """Sanity check: the model must be able to memorize a single batch (no augmentation)."""
    set_seed(cfg["seed"])
    ids = read_split("train")[: cfg["train"]["batch_size"]]
    ds, _ = make_datasets(cfg, ids, ids[:1], augment=False)
    batch = next(iter(DataLoader(ds, batch_size=len(ids), shuffle=False)))
    x, y = batch["image"].to(device), batch["mask"].to(device)

    model = build_model(cfg["model"]).to(device)
    optimizer = make_optimizer(model, cfg)
    loss_fn = build_loss(cfg["loss"])
    print(f"Overfitting {len(ids)} images ({ids}) for {steps} steps on {device}")
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 25 == 0:
            dice = float(np.mean(compute_metrics(logits.detach(), y, with_hd95=False)["dice"]))
            print(f"  step {step:4d} | loss {loss.item():.4f} | train-mode Dice {dice:.4f} "
                  f"| {time.perf_counter() - t0:.0f}s")
    model.eval()
    with torch.no_grad():
        dice = float(np.mean(compute_metrics(model(x), y, with_hd95=False)["dice"]))
    ok = dice > 0.95
    print(f"Final eval-mode Dice on the memorized batch: {dice:.4f} -> {'PASS' if ok else 'FAIL'} (need > 0.95)")
    return ok


def fit(cfg: dict, out_root: Path, smoke: bool = False) -> dict:
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"

    train_ids = subset_train(read_split("train"), float(cfg["data"].get("train_fraction", 1.0)))
    val_ids = read_split("val")
    if smoke:
        train_ids, val_ids = train_ids[:16], val_ids[:8]
        cfg["train"]["epochs"], cfg["train"]["num_workers"] = 2, 0

    # Smoke runs get their own folder, so they can never be mistaken for a finished real run
    run_dir = out_root / f"{cfg['name']}_s{seed}{'_smoke' if smoke else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path, last_path, summary_path = run_dir / "config.yaml", run_dir / "last.pt", run_dir / "summary.json"
    has_progress = not smoke and (last_path.exists() or summary_path.exists())
    if has_progress and yaml.safe_load(cfg_path.read_text()) != cfg:
        raise SystemExit(f"{run_dir} was started with a different config. Rename or remove it first.")
    if has_progress and summary_path.exists():
        print(f"Run {run_dir.name} is already finished, skipping")
        return json.loads(summary_path.read_text())
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with (run_dir / "env.txt").open("a" if has_progress else "w") as f:  # a resumed run may get another GPU
        f.write("\n".join(collect_env_info().as_lines()) + "\n\n")

    train_ds, val_ds = make_datasets(cfg, train_ids, val_ids, augment=bool(cfg["data"]["augment"]))
    nw = int(cfg["train"]["num_workers"])
    loader_gen = make_generator(seed)
    # Train workers restart every epoch: their seeds then depend only on loader_gen, so resuming is exact
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                              num_workers=nw, worker_init_fn=seed_worker, generator=loader_gen,
                              pin_memory=device.type == "cuda", drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                            num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0)

    model = build_model(cfg["model"]).to(device)
    optimizer = make_optimizer(model, cfg)
    epochs = int(cfg["train"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = build_loss(cfg["loss"])

    print(f"Run {run_dir.name} | device {device} | AMP {use_amp} | train {len(train_ids)} | val {len(val_ids)} | "
          f"params {count_params(model):,} (trainable {count_params(model, trainable_only=True):,})")

    log_path = run_dir / "metrics.csv"
    fields = ["epoch", "lr", "train_loss", "val_loss", "val_dice", "val_iou", "val_pixel_acc", "time_s", "best"]
    best_dice, best_epoch, bad_epochs, last_epoch, old_rows = -1.0, 0, 0, 0, []
    best_ckpt = None
    if has_progress:
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        last_epoch, bad_epochs, best_ckpt = state["epoch"], state["bad_epochs"], state["best"]
        best_dice, best_epoch = best_ckpt["val_dice"], best_ckpt["epoch"]
        atomic_save(best_ckpt, run_dir / "best.pt")  # drop a best.pt from epochs that will be redone
        with log_path.open(newline="") as f:
            old_rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= last_epoch]
        set_rng_state(state["rng"], loader_gen)
        print(f"Resuming after epoch {last_epoch} (best Dice {best_dice:.4f} at epoch {best_epoch})")
    with log_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(old_rows)

    patience = int(cfg["train"]["patience"])
    for epoch in range(last_epoch + 1, epochs + 1):
        if bad_epochs >= patience:  # resumed after stopping, before the final validation
            break
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, use_amp)
        val = evaluate(model, val_loader, loss_fn, device, use_amp)["summary"]
        scheduler.step()

        improved = val["dice"] > best_dice
        if improved:
            best_dice, best_epoch, bad_epochs = val["dice"], epoch, 0
            best_ckpt = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                         "epoch": epoch, "val_dice": best_dice, "config": cfg}
            atomic_save(best_ckpt, run_dir / "best.pt")
        else:
            bad_epochs += 1

        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val["loss"],
               "val_dice": val["dice"], "val_iou": val["iou"], "val_pixel_acc": val["pixel_acc"],
               "time_s": time.perf_counter() - t0, "best": improved}
        with log_path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        print(f"ep {epoch:3d} | lr {lr:.2e} | train {train_loss:.4f} | val {val['loss']:.4f} | "
              f"Dice {val['dice']:.4f} | IoU {val['iou']:.4f} | {row['time_s']:.0f}s {'*' if improved else ''}")

        last_epoch = epoch
        stop = bad_epochs >= patience
        if epoch % SAVE_EVERY == 0 or stop or epoch == epochs:
            atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                         "bad_epochs": bad_epochs, "best": best_ckpt, "rng": get_rng_state(loader_gen)}, last_path)
        if stop:
            print(f"Early stopping: no val Dice improvement for {patience} epochs")
            break

    # Final validation of the BEST checkpoint, now including HD95 (per image, saved)
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    final = evaluate(model, val_loader, loss_fn, device, use_amp, with_hd95=True)
    with (run_dir / "val_per_image.csv").open("w", newline="") as f:
        w = csv.writer(f); keys = list(final["per_image"].keys()); w.writerow(keys)
        w.writerows(zip(*[final["per_image"][k] for k in keys]))
    summary = {"run": run_dir.name, "best_epoch": best_epoch, "epochs_run": last_epoch,
               **{f"val_{k}": v for k, v in final["summary"].items()}}
    summary_path.write_text(json.dumps(summary, indent=2))
    last_path.unlink(missing_ok=True)  # only needed for resuming
    print(f"Best epoch {best_epoch} | val Dice {summary['val_dice']:.4f} | IoU {summary['val_iou']:.4f} | "
          f"HD95 {summary['val_hd95']:.2f} px -> {run_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--overfit-batch", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 16 train / 8 val images")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg = copy.deepcopy(cfg)

    if args.overfit_batch:
        sys.exit(0 if overfit_one_batch(cfg, args.steps, get_device()) else 1)
    fit(cfg, args.out_dir, smoke=args.smoke)


if __name__ == "__main__":
    main()
