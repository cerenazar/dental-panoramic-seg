"""Reproducibility, device and environment utilities.

Course rule #4: fix every source of randomness, record library/GPU versions.
Everything that makes a run reproducible lives here so no module forgets a piece.
"""

from __future__ import annotations

import os
import platform
import random
import subprocess
from dataclasses import dataclass

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix all RNGs: python, numpy, torch (CPU + CUDA).

    Args:
        seed: the single master seed for the run.
        deterministic: if True, force cuDNN into deterministic (reproducible,
            slightly slower) mode. Keep True for the experiments; results
            must be comparable across runs, not fast.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)              # seeds CPU and all current CUDA devices
    torch.cuda.manual_seed_all(seed)     # explicit for multi-GPU safety

    # PYTHONHASHSEED affects hash-based ordering (e.g. set iteration).
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # benchmark picks fast, non-deterministic kernels


def seed_worker(worker_id: int) -> None:
    """Seed one DataLoader worker process.

    Each worker is a separate process; without this they re-randomise and
    augmentation order changes between runs. Pass as DataLoader(worker_init_fn=...).
    torch.initial_seed() is already offset per worker by the main generator,
    so we derive numpy/python seeds from it.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = 42) -> torch.Generator:
    """Seeded generator for DataLoader shuffling. Pass as DataLoader(generator=...)."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def get_device() -> torch.device:
    """Pick CUDA if available, else Apple MPS, else CPU.

    Local machine is CPU-only (smoke tests). Training runs on Colab/Kaggle GPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Environment / version logging (course rule #4: record versions + GPU)
# --------------------------------------------------------------------------- #
@dataclass
class EnvInfo:
    python: str
    platform: str
    torch: str
    torchvision: str
    numpy: str
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None

    def as_lines(self) -> list[str]:
        return [
            f"python       : {self.python}",
            f"platform     : {self.platform}",
            f"torch        : {self.torch}",
            f"torchvision  : {self.torchvision}",
            f"numpy        : {self.numpy}",
            f"cuda_available: {self.cuda_available}",
            f"cuda_version : {self.cuda_version}",
            f"gpu_name     : {self.gpu_name}",
        ]


def collect_env_info() -> EnvInfo:
    """Gather versions and GPU info to store alongside each run."""
    try:
        import torchvision
        tv_version = torchvision.__version__
    except Exception:
        tv_version = "not installed"

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None

    return EnvInfo(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        torchvision=tv_version,
        numpy=np.__version__,
        cuda_available=cuda_available,
        cuda_version=torch.version.cuda if cuda_available else None,
        gpu_name=gpu_name,
    )


def log_env_info() -> None:
    """Print the environment block (call at the start of every run)."""
    print("=" * 50)
    print("ENVIRONMENT")
    print("-" * 50)
    for line in collect_env_info().as_lines():
        print(line)
    print("=" * 50)


# --------------------------------------------------------------------------- #
# Smoke test: run `python src/utils.py` to verify seeding + env logging.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    log_env_info()

    # Determinism check: same seed must give the same random draw twice.
    set_seed(42)
    a = torch.rand(3)
    set_seed(42)
    b = torch.rand(3)
    assert torch.equal(a, b), "set_seed is not deterministic!"
    print("\n[smoke] set_seed is deterministic  ->", a.tolist())
    print("[smoke] device ->", get_device())
