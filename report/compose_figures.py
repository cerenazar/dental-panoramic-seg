"""Compose report figures: model diagrams and rows cropped from the Grad-CAM sheets written by src/gradcam.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
RUNS = {"A": "d1_unet_s0", "B": "d1_resunet_imagenet_s0"}
XS, Y0, STEP, W, H = (99, 466, 833), 30, 229.6, 359, 179  # panel geometry of gradcam_test.png


def panel(model: str, image_id: int, col: int):
    """Crop one panel (0 X-ray, 1 prediction, 2 CAM); also returns that image's CSV row."""
    run = ROOT / "results" / RUNS[model]
    df = pd.read_csv(run / "gradcam_test.csv")
    shown = pd.concat([df.head(5), df.tail(5)]).reset_index(drop=True)
    row = shown.index[shown.id == image_id][0]
    y = round(Y0 + row * STEP)
    return Image.open(run / "gradcam_test.png").convert("RGB").crop((XS[col], y, XS[col] + W, y + H)), shown.loc[row]


def tr(v: float, n: int = 3) -> str:
    return f"{v:.{n}f}".replace(".", ",")


def grid(cells, titles, labels, out, figsize, fs):
    fig, axes = plt.subplots(len(cells), len(titles), figsize=figsize, constrained_layout=True, squeeze=False)
    for r, row in enumerate(cells):
        for c, (img, text) in enumerate(row):
            ax = axes[r][c]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
            if r == 0: ax.set_title(titles[c], fontsize=fs + 1, color=INK)
            ax.set_xlabel(text, fontsize=fs, color=MUTED)
        axes[r][0].set_ylabel(labels[r], fontsize=fs, color=INK)
    fig.savefig(out, dpi=200); plt.close(fig)


def worst():
    cells, ids = [], (511, 448, 443, 495)
    for i in ids:
        row = [(panel("A", i, 0)[0], "")]
        for m in "AB":
            for col in (1, 2):
                img, s = panel(m, i, col)
                row.append((img, f"Dice {tr(s.dice)}" if col == 1 else f"diş içi pay {tr(s.energy_in_teeth, 2)}"))
        cells.append(row)
    grid(cells, ["Röntgen", "A: tahmin", "A: Grad-CAM", "B: tahmin", "B: Grad-CAM"], [f"no {i}" for i in ids],
         OUT / "test" / "worst.png", (14, 7.4), 17)


def best():
    cells = []
    for m, i in (("A", 564), ("B", 72)):
        row = []
        for col in range(3):
            img, s = panel(m, i, col)
            row.append((img, ("", f"Dice {tr(s.dice)}", f"diş içi pay {tr(s.energy_in_teeth, 2)}")[col]))
        cells.append(row)
    grid(cells, ["Röntgen", "Tahmin", "Grad-CAM"], ["Model A\nno 564", "Model B\nno 72"], OUT / "test" / "best.png", (10.5, 4.7), 15)


def models():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), constrained_layout=True)
    a_enc = [("32", "H"), ("64", "H/2"), ("128", "H/4"), ("256", "H/8")]
    b_enc = [("conv1: 64", "H/2"), ("layer1: 64", "H/4"), ("layer2: 128", "H/8"), ("layer3: 256", "H/16")]
    specs = [("Model A: sıfırdan U-Net, 7,76 M", a_enc, ("512", "H/16"), ["32", "64", "128", "256"], BLUE, "çıkış: 1×1 evrişim"),
             ("Model B: ResNet-34 kodlayıcı, 24,35 M", b_enc, ("layer4: 512", "H/32"), ["32", "64", "128", "256"], ORANGE,
              "+ 16 filtreli blok (H), 1×1 evrişim")]
    for ax, (title, enc, bott, dec, color, note) in zip(axes, specs):
        def box(x, y, text, fc, ec, w=2.45):
            ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
            ax.text(x + w / 2, y + 0.31, text, ha="center", va="center", fontsize=9.5, linespacing=1.0, color=INK)
        arrow = dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=0, shrinkB=0)
        tint = matplotlib.colors.to_rgba(color, 0.18)
        for k, ((f, res), d) in enumerate(zip(enc, dec)):
            y, xl, xr = 4 - k, 0.35 * k, 8 - 0.35 * k
            box(xl, y, f"{f}\n{res}", tint, color); box(xr, y, f"{d}\n{res}", "white", INK)
            ax.annotate("", (xr - 0.06, y + 0.31), (xl + 2.51, y + 0.31), arrowprops={**arrow, "ls": "--"})
            nx, ny = (0.35 * (k + 1) + 1.15, y - 0.36) if k < 3 else (4.3, 0.64)
            ax.annotate("", (nx, ny), (xl + 1.15 + (0.35 if k < 3 else 0.6), y - 0.04), arrowprops=arrow)
            sx = 8 - 0.35 * (k + 1) + 1.15 if k < 3 else 6.0
            ax.annotate("", (xr + 1.15 - (0.35 if k < 3 else 0.6), y - 0.04), (sx, (y - 0.36) if k < 3 else 0.64), arrowprops=arrow)
        box(3.9, 0, f"{bott[0]}\n{bott[1]}", tint, color, 2.5)
        ax.text(5.15, 4.42, "atlamalı bağlantı", ha="center", fontsize=9, color=MUTED)
        ax.text(10.3, 4.78, note, ha="right", fontsize=9, color=MUTED); ax.text(0, 4.78, "girdi 256×512", fontsize=9, color=MUTED)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK); ax.set_xlim(-0.2, 10.5); ax.set_ylim(-0.15, 5.1); ax.axis("off")
    fig.savefig(OUT / "models.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    worst(); best(); models()
