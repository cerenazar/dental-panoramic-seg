# AI Usage Declaration

This project used AI assistance (Claude Code). This file tracks, per file, where
AI help was used, to be declared in the final report.

| File | AI assistance | Notes |
|---|---|---|
| `src/utils.py` | Written with Claude Code | Seeding, device, env logging; reviewed by Ceren |
| `.gitignore`, `requirements.txt` | Written with Claude Code | Project skeleton |
| `scripts/data_stats.py` | Written with Claude Code | Resolution + tooth-pixel ratio stats |
| `scripts/check_duplicates.py` | Written with Claude Code | MD5 + thumbnail correlation; pairs verified visually |
| `scripts/make_splits.py` | Written with Claude Code | Seed-42 70/15/15 split; duplicate-handling decision made by Ceren |
| `src/transforms.py` | Written with Claude Code | Paired affine augmentation in plain torch + smoke tests |
| `src/dataset.py` | Written with Claude Code | TeethDataset, train-only normalization stats, visual check |
| `src/models/unet.py` | Written with Claude Code | Model A U-Net (7.76 M params) + smoke test |
| `src/losses.py` | Written with Claude Code | Hand-written stable BCE, soft Dice, BCE+Dice + unit tests |
| `src/metrics.py` | Written with Claude Code | Per-image Dice/IoU/HD95 + hand-computed and brute-force tests |
| `src/train.py`, `src/models/__init__.py`, `configs/d1_unet.yaml` | Written with Claude Code | Training loop, early stopping, overfit-one-batch + smoke modes |
| `src/visualize.py` | Written with Claude Code | Learning curves + validation prediction overlays |
| `src/models/resnet_unet.py`, `configs/d1_resunet_*.yaml`, `configs/d2_*.yaml` | Written with Claude Code | Model B: torchvision ResNet-34 encoder, hand-written decoder, freezing + smoke test |
| `src/baseline_otsu.py`, `src/evaluate.py` | Written with Claude Code | Otsu baseline, seed summaries, one-time test evaluation, Wilcoxon |
| `src/gradcam.py` | Written with Claude Code | Grad-CAM for segmentation + energy ratios |
| `scripts/run_experiments.py` | Written with Claude Code | Runs D1-D5 in order, derives D3/D4/D5 configs from the validation winners |
| `scripts/analyze_results.py` | Written with Claude Code | Report figures, bootstrap intervals, exploratory comparisons (Holm) |
| `report/` (code and text) | Written with Claude Code | Final report and slides: text, derivations, layout |
| `notebooks/colab_runner.ipynb` | Written with Claude Code | Runs configs only: Kaggle download, integrity check, training |

_Updated as the project progresses._
