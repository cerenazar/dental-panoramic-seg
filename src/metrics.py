"""Segmentation metrics, computed PER IMAGE on binarized predictions.

pred = sigmoid(logit) > threshold  (threshold 0.5 <=> logit > 0)

- Dice = 2|P∩G| / (|P|+|G|)
- IoU  = |P∩G| / |P∪G|            ( = Dice / (2 - Dice) )
- HD95 = max( P95 d(∂P→∂G), P95 d(∂G→∂P) )  in pixels, boundary-to-boundary
- pixel accuracy: informational only (dominated by background)

Edge-case conventions (stated in the report):
- both P and G empty           -> Dice = IoU = 1, HD95 = 0
- exactly one of P, G empty    -> Dice = IoU = 0, HD95 = image diagonal (worst case)
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage


def binarize(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return torch.sigmoid(logits.float()) > threshold


def dice_iou(pred: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """pred, gt: bool/0-1 tensors (B,1,H,W) or (B,H,W). Returns per-image (B,) Dice and IoU."""
    p = pred.bool().flatten(1); g = gt.bool().flatten(1)
    inter = (p & g).sum(1).float()
    ps, gs = p.sum(1).float(), g.sum(1).float()
    union = ps + gs - inter
    both_empty = (ps + gs) == 0
    dice = torch.where(both_empty, torch.ones_like(inter), 2 * inter / (ps + gs).clamp(min=1))
    iou = torch.where(both_empty, torch.ones_like(inter), inter / union.clamp(min=1))
    return dice, iou


def _boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels of the mask that touch the background (4-connectivity)."""
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(2, 1), border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th-percentile symmetric Hausdorff distance in pixels for one 2D image."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float(math.hypot(*pred.shape))
    bp, bg = _boundary(pred), _boundary(gt)
    # EDT of the complement gives, at every pixel, the distance to the nearest boundary pixel
    dt_to_g = ndimage.distance_transform_edt(~bg)
    dt_to_p = ndimage.distance_transform_edt(~bp)
    d_pg = dt_to_g[bp]  # each pred-boundary pixel -> nearest gt boundary
    d_gp = dt_to_p[bg]
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def pixel_accuracy(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return (pred.bool().flatten(1) == gt.bool().flatten(1)).float().mean(1)


def compute_metrics(logits: torch.Tensor, gt: torch.Tensor, threshold: float = 0.5,
                    with_hd95: bool = True) -> dict[str, list[float]]:
    """Per-image metrics for a batch. logits/gt: (B,1,H,W). Returns lists of length B."""
    pred = binarize(logits, threshold)
    gt = gt.bool()
    dice, iou = dice_iou(pred, gt)
    out = {"dice": dice.tolist(), "iou": iou.tolist(), "pixel_acc": pixel_accuracy(pred, gt).tolist()}
    if with_hd95:
        p_np, g_np = pred[:, 0].cpu().numpy(), gt[:, 0].cpu().numpy()
        out["hd95"] = [hd95(p, g) for p, g in zip(p_np, g_np)]
    return out


# --------------------------------------------------------------------------- #
# Unit tests: python src/metrics.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    def close(a, b, tol=1e-6):
        return abs(float(a) - float(b)) < tol

    # 1) Hand-computed Dice/IoU on a 4x4 grid:
    #    P has 4 px, G has 6 px, overlap 3  ->  Dice = 6/10 = 0.6, IoU = 3/7
    P = torch.zeros(1, 4, 4, dtype=torch.bool); G = torch.zeros(1, 4, 4, dtype=torch.bool)
    P[0, 0, 0:4] = True                                # row 0: 4 px
    G[0, 0, 1:4] = True; G[0, 1, 0:3] = True           # 3 in row 0 (overlap) + 3 in row 1
    d, i = dice_iou(P, G)
    assert close(d, 0.6) and close(i, 3 / 7), (d, i)
    assert close(i, d / (2 - d)), "IoU = Dice/(2-Dice) identity broken"

    # 2) Edge cases
    E = torch.zeros(1, 4, 4, dtype=torch.bool)
    assert close(dice_iou(E, E)[0], 1.0) and close(dice_iou(E, G)[0], 0.0)
    # "all background" model: Dice 0 although pixel accuracy is high (the earlier question)
    assert close(pixel_accuracy(E, G), 10 / 16)

    # 3) HD95 hand cases
    a = np.zeros((20, 30), bool); b = np.zeros((20, 30), bool)
    a[5, 5] = True; b[5, 12] = True
    assert close(hd95(a, b), 7.0)                      # single pixels 7 px apart
    sq = np.zeros((64, 64), bool); sq[20:40, 20:40] = True
    assert close(hd95(sq, sq), 0.0)                    # identical -> 0
    assert close(hd95(sq, np.zeros_like(sq)), math.hypot(64, 64))  # empty pred -> diagonal

    # 4) HD95 equals a brute-force O(N*M) reference on random blobs
    rng = np.random.default_rng(0)
    for _ in range(5):
        p = ndimage.binary_dilation(rng.random((40, 60)) > 0.97, iterations=2)
        g = ndimage.binary_dilation(rng.random((40, 60)) > 0.97, iterations=2)
        bp, bg = np.argwhere(_boundary(p)), np.argwhere(_boundary(g))
        D = np.sqrt(((bp[:, None, :] - bg[None, :, :]) ** 2).sum(-1))
        ref = max(np.percentile(D.min(1), 95), np.percentile(D.min(0), 95))
        assert close(hd95(p, g), ref, 1e-6), (hd95(p, g), ref)

    # 5) compute_metrics end-to-end on logits
    logits = (torch.from_numpy(sq).float() * 2 - 1)[None, None] * 10
    m = compute_metrics(logits, torch.from_numpy(sq)[None, None])
    assert close(m["dice"][0], 1) and close(m["iou"][0], 1) and close(m["hd95"][0], 0)

    print("[test] metrics OK: hand Dice/IoU, identity, edge cases, HD95 hand + brute-force, end-to-end")
