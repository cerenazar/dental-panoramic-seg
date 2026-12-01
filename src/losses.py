"""Loss functions on logits, written by hand (course rule #1).

- bce_with_logits: numerically stable  max(x,0) - x*y + log(1 + exp(-|x|))
- soft_dice_loss : 1 - (2*sum(p*g) + s) / (sum(p) + sum(g) + s), per image, p = sigmoid(x)
- BCEDiceLoss    : w_bce * BCE + w_dice * Dice (equal weights by default)

Losses are computed in float32 even under AMP (log/exp in fp16 lose precision).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def bce_with_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    x, y = logits.float(), target.float()
    loss = x.clamp(min=0) - x * y + torch.log1p(torch.exp(-x.abs()))
    return loss.mean()


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Per-image soft Dice loss, averaged over the batch. Shapes: (B,1,H,W)."""
    p = torch.sigmoid(logits.float()).flatten(1)
    g = target.float().flatten(1)
    inter = (p * g).sum(dim=1)
    dice = (2 * inter + smooth) / (p.sum(dim=1) + g.sum(dim=1) + smooth)
    return (1 - dice).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, w_bce: float = 1.0, w_dice: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.w_bce, self.w_dice, self.smooth = w_bce, w_dice, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = logits.new_zeros((), dtype=torch.float32)
        if self.w_bce:
            loss = loss + self.w_bce * bce_with_logits(logits, target)
        if self.w_dice:
            loss = loss + self.w_dice * soft_dice_loss(logits, target, self.smooth)
        return loss


def build_loss(name: str) -> nn.Module:
    """'bce' (D3 ablation) or 'bce_dice' (default)."""
    if name == "bce":
        return BCEDiceLoss(w_bce=1.0, w_dice=0.0)
    if name == "bce_dice":
        return BCEDiceLoss(w_bce=1.0, w_dice=1.0)
    raise ValueError(f"unknown loss: {name}")


# --------------------------------------------------------------------------- #
# Unit tests: python src/losses.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import math

    import torch.nn.functional as F

    torch.manual_seed(0)

    # 1) Our BCE matches PyTorch's reference implementation (used ONLY as a test oracle)
    x = torch.randn(4, 1, 32, 64) * 5
    y = (torch.rand(4, 1, 32, 64) > 0.7).float()
    ours, ref = bce_with_logits(x, y), F.binary_cross_entropy_with_logits(x, y)
    assert torch.allclose(ours, ref, atol=1e-6), (ours, ref)

    # 2) Hand-computed BCE: x=0 -> p=0.5 -> loss = log 2 regardless of y
    assert math.isclose(bce_with_logits(torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)).item(), math.log(2), rel_tol=1e-6)

    # 3) Numerical stability: extreme logits give finite, correct losses
    big = torch.tensor([[[[100.0, -100.0]]]])
    assert torch.isfinite(bce_with_logits(big, torch.tensor([[[[0.0, 1.0]]]])))           # wrong & confident -> 100
    assert math.isclose(bce_with_logits(big, torch.tensor([[[[0.0, 1.0]]]])).item(), 100.0, rel_tol=1e-6)
    assert bce_with_logits(big, torch.tensor([[[[1.0, 0.0]]]])).item() < 1e-6              # right & confident -> 0

    # 4) Soft Dice: perfect confident prediction -> ~0, inverted -> ~1
    g = (torch.rand(2, 1, 32, 64) > 0.8).float()
    perfect = (g * 2 - 1) * 30                          # +30 on tooth, -30 on background
    assert soft_dice_loss(perfect, g).item() < 1e-3
    assert soft_dice_loss(-perfect, g).item() > 0.99

    # 5) Hand-computed soft Dice with smooth=0: p=0.5 everywhere on 4 px, g has 2 ones
    #    dice = 2*(0.5*2) / (0.5*4 + 2) = 2/4 = 0.5 -> loss 0.5
    gl = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]]]])
    assert math.isclose(soft_dice_loss(torch.zeros_like(gl), gl, smooth=0).item(), 0.5, rel_tol=1e-6)

    # 6) Gradients flow through the combined loss and are finite
    logits = torch.randn(2, 1, 32, 64, requires_grad=True)
    BCEDiceLoss()(logits, g).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # 7) Works with fp16 logits (AMP): computed in fp32
    assert BCEDiceLoss()(x.half(), y).dtype == torch.float32

    print("[test] losses OK: BCE vs oracle, log2 case, stability, soft Dice cases, gradients, fp16")
