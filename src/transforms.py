"""Paired image+mask augmentations, written with plain torch (no torchvision).

All geometric ops (flip, rotation, scale) are folded into ONE 2x3 affine matrix
so the image is resampled only once (less blur). The same matrix is applied to
image (bilinear) and mask (nearest -> stays binary).

Randomness comes from torch's RNG, which DataLoader seeds per worker.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _uniform(lo: float, hi: float) -> float:
    return lo + (hi - lo) * torch.rand(()).item()


def affine_theta(angle_deg: float, scale: float, hflip: bool, h: int, w: int) -> torch.Tensor:
    """Build the 2x3 matrix that maps OUTPUT normalized coords to INPUT normalized coords.

    Rotation must happen in pixel space; in normalized space it becomes
    D^-1 R D with D = diag(W/2, H/2), otherwise non-square images get sheared.
    """
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    rot = torch.tensor([[c, -s * h / w],
                        [s * w / h, c]], dtype=torch.float32)
    m = rot / scale                      # sampling grid shrinks -> content grows when scale > 1
    if hflip:
        m = m @ torch.diag(torch.tensor([-1.0, 1.0]))  # mirror x of output coords
    return torch.cat([m, torch.zeros(2, 1)], dim=1)


def apply_affine(img: torch.Tensor, mask: torch.Tensor, theta: torch.Tensor):
    """img: (C,H,W) float, mask: (1,H,W) float {0,1}. Out-of-image regions -> 0."""
    grid = F.affine_grid(theta.unsqueeze(0), [1, *img.shape], align_corners=False)
    img = F.grid_sample(img.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    mask = F.grid_sample(mask.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0]
    return img, mask


class PairedAugment:
    """Training-only augmentation. Expects image in [0,1] (before normalization)."""

    def __init__(self, hflip_p: float = 0.5, max_rot_deg: float = 10.0,
                 scale_range: tuple[float, float] = (0.9, 1.1),
                 brightness: float = 0.1, contrast: float = 0.1):
        self.hflip_p = hflip_p
        self.max_rot_deg = max_rot_deg
        self.scale_range = scale_range
        self.brightness = brightness
        self.contrast = contrast

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        _, h, w = img.shape
        theta = affine_theta(
            angle_deg=_uniform(-self.max_rot_deg, self.max_rot_deg),
            scale=_uniform(*self.scale_range),
            hflip=torch.rand(()).item() < self.hflip_p,
            h=h, w=w,
        )
        img, mask = apply_affine(img, mask, theta)

        # Photometric: image only. Contrast around the image mean, then additive brightness.
        mean = img.mean()
        img = (img - mean) * _uniform(1 - self.contrast, 1 + self.contrast) + mean
        img = img + _uniform(-self.brightness, self.brightness)
        return img.clamp(0.0, 1.0), mask


# --------------------------------------------------------------------------- #
# Smoke test: python src/transforms.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)
    H, W = 256, 512

    # 1) Identity matrix must reproduce the input exactly
    img = torch.rand(1, H, W)
    mask = (torch.rand(1, H, W) > 0.8).float()
    i2, m2 = apply_affine(img, mask, affine_theta(0, 1.0, False, H, W))
    assert torch.allclose(i2, img, atol=1e-4) and torch.equal(m2, mask), "identity failed"

    # 2) Flip matrix must equal torch.flip
    i3, m3 = apply_affine(img, mask, affine_theta(0, 1.0, True, H, W))
    assert torch.allclose(i3, img.flip(-1), atol=1e-4) and torch.equal(m3, mask.flip(-1)), "flip failed"

    # 3) Aspect-corrected rotation: a 90 deg turn of a centered square stays a square
    #    (without the H/W correction it would become a 2:1 rectangle)
    sq = torch.zeros(1, H, W); sq[:, 96:160, 224:288] = 1.0       # 64x64 square
    _, rot = apply_affine(sq, sq, affine_theta(90, 1.0, False, H, W))
    ys, xs = torch.nonzero(rot[0], as_tuple=True)
    hh, ww = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
    assert abs(hh - 64) <= 1 and abs(ww - 64) <= 1, f"rotation sheared the square: {hh}x{ww}"

    # 4) Random augmentation keeps shapes, value range and a binary mask
    aug = PairedAugment()
    for _ in range(20):
        ia, ma = aug(img, mask)
        assert ia.shape == img.shape and ma.shape == mask.shape
        assert ia.min() >= 0 and ia.max() <= 1
        assert set(ma.unique().tolist()) <= {0.0, 1.0}, "mask is no longer binary"

    print("[smoke] transforms OK: identity, flip, aspect-correct rotation, binary mask")
