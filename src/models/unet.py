"""Model A: U-Net written from scratch (Ronneberger et al., 2015), BN variant.

Encoder : 4 levels of DoubleConv (32-64-128-256) + 2x2 max-pool
Bottleneck: DoubleConv 512 at H/16
Decoder : ConvTranspose2d (x2) -> concat skip -> DoubleConv
Head    : 1x1 conv -> 1 channel of logits (sigmoid is applied in loss/metrics)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(3x3 conv -> BN -> ReLU) x 2. bias=False because BN's shift makes it redundant."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    """Learned x2 upsampling, then fuse with the encoder skip of the same resolution."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch * 2, out_ch)  # upsampled + skip channels

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 features: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.depth = len(features)

        self.encoders = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            ch = f
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.decoders = nn.ModuleList(
            Up(f * 2, f) for f in reversed(features)
        )
        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        factor = 2 ** self.depth
        if h % factor or w % factor:
            raise ValueError(f"input H, W must be divisible by {factor}, got {h}x{w}")

        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip)
        return self.head(x)  # logits


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# --------------------------------------------------------------------------- #
# Smoke test: python src/models/unet.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import time

    torch.manual_seed(0)
    model = UNet(in_channels=1, out_channels=1)
    n = count_params(model)
    print(f"UNet parameters: {n:,} ({n / 1e6:.2f} M)")

    # 1) Forward: output must have the input's spatial size, 1 logit channel
    x = torch.randn(2, 1, 256, 512)
    t0 = time.perf_counter()
    y = model(x)
    print(f"forward {tuple(x.shape)} -> {tuple(y.shape)} in {time.perf_counter() - t0:.2f}s (CPU)")
    assert y.shape == (2, 1, 256, 512)

    # 2) Shapes along the way: print encoder/bottleneck resolutions
    with torch.no_grad():
        h = x
        for i, enc in enumerate(model.encoders):
            h = enc(h); print(f"  enc{i + 1}: {tuple(h.shape[1:])}"); h = model.pool(h)
        print(f"  bottleneck: {tuple(model.bottleneck(h).shape[1:])}")

    # 3) Backward: every parameter must receive a gradient (no dead branches)
    y.mean().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for: {missing}"

    # 4) Bad input size must fail loudly
    try:
        model(torch.randn(1, 1, 250, 512))
        raise AssertionError("expected ValueError for 250x512")
    except ValueError as e:
        print(f"  size check OK: {e}")

    print("[smoke] UNet OK")
