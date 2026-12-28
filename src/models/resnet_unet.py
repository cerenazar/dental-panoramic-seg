"""Model B: U-Net with a torchvision ResNet-34 encoder and a hand-written decoder.

Skips     : conv1 (64, H/2), layer1 (64, H/4), layer2 (128, H/8), layer3 (256, H/16)
Bottleneck: layer4 (512, H/32)
Decoder   : 5 blocks (256-128-64-32-16), each ConvTranspose2d x2 -> concat skip (if any) -> DoubleConv
Freezing  : none | partial (conv1+bn1+layer1) | full (whole encoder). Frozen BN layers stay in eval mode,
            otherwise their running statistics would keep changing although the weights do not.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.unet import DoubleConv, count_params  # noqa: E402

ENCODER = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")
FROZEN = {"none": (), "partial": ("conv1", "bn1", "layer1"), "full": ENCODER}


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = self.up(x)
        return self.conv(x if skip is None else torch.cat([skip, x], dim=1))


class ResNetUNet(nn.Module):
    def __init__(self, pretrained: bool = True, freeze: str = "none", out_channels: int = 1):
        super().__init__()
        if freeze not in FROZEN:
            raise ValueError(f"unknown freeze level: {freeze}")
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        for name in ENCODER:  # avgpool and fc are dropped
            setattr(self, name, getattr(net, name))
        self.relu, self.pool = nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1)

        self.decoders = nn.ModuleList([
            UpBlock(512, 256, 256), UpBlock(256, 128, 128), UpBlock(128, 64, 64),
            UpBlock(64, 64, 32), UpBlock(32, 0, 16)])
        self.head = nn.Conv2d(16, out_channels, kernel_size=1)

        self.frozen = FROZEN[freeze]
        for name in self.frozen:
            getattr(self, name).requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        for name in self.frozen:
            getattr(self, name).eval()
        return self

    def param_groups(self, lr: float, encoder_lr: float) -> list[dict]:
        enc = [p for n in ENCODER for p in getattr(self, n).parameters() if p.requires_grad]
        dec = [*self.decoders.parameters(), *self.head.parameters()]
        groups = [{"params": dec, "lr": lr}]
        return groups + ([{"params": enc, "lr": encoder_lr}] if enc else [])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            raise ValueError(f"input H, W must be divisible by 32, got {h}x{w}")
        s0 = self.relu(self.bn1(self.conv1(x)))
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        x = self.layer4(s3)
        for dec, skip in zip(self.decoders, (s3, s2, s1, s0, None)):
            x = dec(x, skip)
        return self.head(x)  # logits


# --------------------------------------------------------------------------- #
# Smoke test: python src/models/resnet_unet.py   (random weights, no download)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 128, 256)
    for freeze in FROZEN:
        m = ResNetUNet(pretrained=False, freeze=freeze).train()
        enc = sum(p.numel() for n in ENCODER for p in getattr(m, n).parameters())
        total, trainable = count_params(m), count_params(m, trainable_only=True)
        print(f"{freeze:8s} total {total / 1e6:.2f} M | encoder {enc / 1e6:.2f} M | "
              f"decoder {(total - enc) / 1e6:.2f} M | trainable {trainable / 1e6:.2f} M")
        groups = m.param_groups(1e-3, 1e-4)
        assert sum(p.numel() for g in groups for p in g["params"]) == trainable, "optimizer misses parameters"
        before = {k: v.clone() for k, v in m.state_dict().items()}
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        y = m(x)
        assert y.shape == (2, 1, 128, 256)
        y.square().mean().backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad), "dead branch"
        opt.step()
        for k, v in m.state_dict().items():  # frozen weights AND BN statistics must not move
            if k.split(".")[0] in m.frozen:
                assert torch.equal(v, before[k]), f"frozen tensor changed: {k}"
        for n in set(ENCODER) - set(m.frozen):
            assert any(not torch.equal(v, before[k]) for k, v in m.state_dict().items() if k.split(".")[0] == n), n
    print("[smoke] ResNetUNet OK")
