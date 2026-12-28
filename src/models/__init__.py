"""Model factory: build a model from the `model` section of a config."""
from __future__ import annotations

import torch.nn as nn

from .resnet_unet import ResNetUNet
from .unet import UNet, count_params  # noqa: F401


def build_model(cfg: dict, load_pretrained: bool = True) -> nn.Module:
    """load_pretrained=False skips the ImageNet download when a checkpoint is loaded right after."""
    name = cfg["name"]
    if name == "unet":
        return UNet(in_channels=cfg.get("in_channels", 1), out_channels=1)
    if name == "resnet_unet":
        return ResNetUNet(pretrained=cfg["pretrained"] and load_pretrained, freeze=cfg["freeze"])
    raise ValueError(f"unknown model: {name}")
