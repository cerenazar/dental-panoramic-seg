"""Model factory: build a model from the `model` section of a config."""
from __future__ import annotations

import torch.nn as nn

from .unet import UNet, count_params  # noqa: F401


def build_model(cfg: dict) -> nn.Module:
    name = cfg["name"]
    if name == "unet":
        return UNet(in_channels=cfg.get("in_channels", 1), out_channels=1)
    raise ValueError(f"unknown model: {name}")
