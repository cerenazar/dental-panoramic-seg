"""TeethDataset: panoramic X-ray + binary tooth mask.

Pipeline per sample:  resize (cached)  ->  augment in [0,1] (train only)  ->  normalize
- image: bilinear resize (PIL antialiases when downsampling)
- mask : class-index mask -> binary (any tooth class -> 1), nearest resize
- normalization:
    "train"    -> mean/std computed ONLY on the training split (Model A), 1 channel
    "imagenet" -> channel copied to 3, ImageNet mean/std (Model B)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

DATA_ROOT = Path("data/Teeth Segmentation/Teeth Segmentation JSON/d2")
SPLITS_DIR = Path("splits")
INPUT_SIZE = (256, 512)  # (H, W)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_split(name: str, splits_dir: Path = SPLITS_DIR) -> list[str]:
    return [s for s in (Path(splits_dir) / f"{name}.txt").read_text().split() if s]


def load_pair(stem: str, root: Path = DATA_ROOT, size=INPUT_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Return resized uint8 image (H,W) and binary uint8 mask (H,W)."""
    h, w = size
    img = Image.open(Path(root) / "img" / f"{stem}.jpg").convert("L")
    mask = Image.open(Path(root) / "masks_machine" / f"{stem}.png")
    binary = Image.fromarray(((np.asarray(mask) > 0) * 255).astype(np.uint8))
    img = img.resize((w, h), Image.BILINEAR)
    binary = binary.resize((w, h), Image.NEAREST)
    return np.array(img), (np.asarray(binary) > 127).astype(np.uint8)


def compute_train_stats(train_ids: list[str], root: Path = DATA_ROOT, size=INPUT_SIZE,
                        cache_path: Path | None = SPLITS_DIR / "train_stats.json") -> tuple[float, float]:
    """Pixel mean/std in [0,1] over the TRAINING split only (no leakage)."""
    if cache_path is not None and Path(cache_path).exists():
        d = json.loads(Path(cache_path).read_text())
        if d["n_images"] == len(train_ids) and d["size"] == list(size):
            return d["mean"], d["std"]
    s, s2, n = 0.0, 0.0, 0
    for stem in train_ids:
        x = load_pair(stem, root, size)[0].astype(np.float64) / 255.0
        s += x.sum(); s2 += (x ** 2).sum(); n += x.size
    mean = s / n
    std = float(np.sqrt(s2 / n - mean ** 2))
    if cache_path is not None:
        Path(cache_path).write_text(json.dumps(
            {"mean": mean, "std": std, "n_images": len(train_ids), "size": list(size),
             "note": "computed on splits/train.txt only"}, indent=2))
    return float(mean), std


class TeethDataset(Dataset):
    def __init__(self, ids: list[str], norm: str = "train", mean: float | None = None,
                 std: float | None = None, augment=None, root: Path = DATA_ROOT,
                 size=INPUT_SIZE, cache: bool = True):
        assert norm in ("train", "imagenet")
        if norm == "train":
            assert mean is not None and std is not None, "pass training-split mean/std"
        self.ids, self.norm, self.augment = list(ids), norm, augment
        self.root, self.size = Path(root), size
        self.mean, self.std = mean, std
        self._cache = {s: load_pair(s, root, size) for s in self.ids} if cache else None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        stem = self.ids[idx]
        img, mask = self._cache[stem] if self._cache is not None else load_pair(stem, self.root, self.size)
        img = torch.from_numpy(img).float().div(255.0).unsqueeze(0)   # (1,H,W) in [0,1]
        mask = torch.from_numpy(mask).float().unsqueeze(0)            # (1,H,W) in {0,1}

        if self.augment is not None:
            img, mask = self.augment(img, mask)

        if self.norm == "train":
            img = (img - self.mean) / self.std
        else:
            img = img.expand(3, -1, -1)
            img = (img - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1)
        return {"image": img.contiguous(), "mask": mask, "id": stem}


# --------------------------------------------------------------------------- #
# Smoke test + visual check: python src/dataset.py [--vis-out DIR]
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from transforms import PairedAugment
    from utils import set_seed

    ap = argparse.ArgumentParser()
    ap.add_argument("--vis-out", type=Path, default=None, help="save augmentation overlay grid here")
    args = ap.parse_args()
    set_seed(0)

    train, val, test = (read_split(n) for n in ("train", "val", "test"))
    mean, std = compute_train_stats(train)
    print(f"Train split stats (in [0,1]): mean {mean:.4f}, std {std:.4f}")

    sub = train[:8]
    ds_a = TeethDataset(sub, norm="train", mean=mean, std=std, augment=PairedAugment())
    ds_b = TeethDataset(sub, norm="imagenet")
    a, b = ds_a[0], ds_b[0]
    assert a["image"].shape == (1, 256, 512) and b["image"].shape == (3, 256, 512)
    assert a["mask"].shape == (1, 256, 512)
    assert set(a["mask"].unique().tolist()) <= {0.0, 1.0}
    print(f"Model A sample: image {tuple(a['image'].shape)}, mask {tuple(a['mask'].shape)}, "
          f"tooth ratio {a['mask'].mean():.3f}")
    print(f"Model B sample: image {tuple(b['image'].shape)}")

    # Normalized train images (no augmentation) should be ~ zero-mean, unit-std
    ds_plain = TeethDataset(train[:50], norm="train", mean=mean, std=std)
    x = torch.stack([ds_plain[i]["image"] for i in range(len(ds_plain))])
    print(f"Normalized (50 train imgs): mean {x.mean():.3f}, std {x.std():.3f}")

    if args.vis_out is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.vis_out.mkdir(parents=True, exist_ok=True)
        ds_raw = TeethDataset(sub[:4], norm="train", mean=0.0, std=1.0)
        ds_aug = TeethDataset(sub[:4], norm="train", mean=0.0, std=1.0, augment=PairedAugment())
        fig, axes = plt.subplots(4, 3, figsize=(15, 10))
        for r in range(4):
            panels = [("original", ds_raw[r])] + [(f"augmented #{k}", ds_aug[r]) for k in (1, 2)]
            for c, (title, s) in enumerate(panels):
                rgb = s["image"][0].numpy()[..., None].repeat(3, -1)
                m = s["mask"][0].numpy().astype(bool)
                rgb[m] = 0.55 * rgb[m] + 0.45 * np.array([1.0, 0.1, 0.1])
                axes[r, c].imshow(rgb); axes[r, c].axis("off")
                axes[r, c].set_title(f"id {s['id']} - {title}", fontsize=9)
        fig.tight_layout()
        out = args.vis_out / "dataset_check.png"
        fig.savefig(out, dpi=80)
        print(f"Visual check saved to {out}")

    print("[smoke] dataset OK")
