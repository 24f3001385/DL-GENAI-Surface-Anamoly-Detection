# SurfaceGuard AI — Industrial Surface Defect Detection

Deep Learning & Generative AI Project (T3-2026) | BS in Data Science and Applications, IIT Madras

## Overview

This project detects and segments four types of defects on industrial steel surfaces. It explores custom U-Net architectures, pretrained encoders, loss functions, class-imbalance handling, pseudo-labeling, test-time augmentation (TTA), and ensembling using PyTorch.

The selected final inference pipeline is **Ensemble V4**, a three-model U-Net ensemble. The project also includes independent scratch and pretrained model training experiments.

## Dataset

| Property | Details |
|---|---|
| Competition | SurfaceGuard AI: Industrial Surface Anomaly Detection |
| Training images | 11,393 |
| Test images | 3,000 |
| Image dimensions | 128 × 800 (height × width) |
| Defect classes | `defect_a`, `defect_b`, `defect_c`, `defect_d` |
| Task | Multi-label pixel-level segmentation |
| Submission | Run-length encoded (RLE) masks; 12,000 rows |


## Methodology

1. Decode RLE annotations into four binary masks per image and analyze class imbalance.
2. Normalize grayscale images; generate percentile-stretched, CLAHE and high-pass views for the pseudo-RGB branch.
3. Train scratch and pretrained segmentation models. The EfficientNet-B3 experiment uses an 80/20 stratified split (seed 42), BCE + positive-pair Dice loss, AdamW, cosine scheduling and flip augmentation.
4. Compare validation performance and tune class-specific thresholds, mask areas and confidence gates.
5. Average the selected model probabilities with four-view TTA and encode final masks as RLE.

## Experiments and results

| Experiment branch | Main approach | Reported public LB |
|---|---|---:|
| `experiment/scratch-unet-baseline` | Custom U-Net from scratch | 0.47452 |
| `experiment/pretrained-resnet34` | ImageNet-pretrained ResNet34 U-Net | 0.67378 |
| `experiment/pairwise-dice-ensemble` | ResNet34 pairwise Dice and ensemble experiments | — |
| `experiment/efficientnet-b3` | EfficientNet-B3 U-Net | 0.66496 |
| `experiment/resnext50` | ResNeXt50 U-Net | 0.65369* |
| `experiment/segformer-b2` | MiT-B2 encoder segmentation | 0.67303 |
| `experiment/se-resnext50-pseudolabeling` | Auxiliary classification, EMA and pseudo-label fine-tuning | 0.70089** |
| **Selected Ensemble V4** | **ResNet34 + EfficientNet-B3 + ResNeXt50** | **0.70061** |

- Best historical public leaderboard score: **0.70768** (four-model ensemble, audit v25).
- Course cutoff: **0.65**.
- The original ResNet34 U-Net scored 0.67378.


See [model results and W&B run links](results/model_results.md) for validation metrics and experimental observations.

## Final inference: Ensemble V4

| Model | Input | Weight |
|---|---|---:|
| ResNet34 U-Net | Grayscale (1 channel) | 1/3 |
| EfficientNet-B3 U-Net | Grayscale (1 channel) | 1/3 |
| ResNeXt50-32x4d U-Net | Pseudo-RGB (3 channels) | 1/3 |

The ensemble uses original, horizontal-flip, vertical-flip and combined-flip views. Flipped predictions are restored to the original orientation before averaging.

| Class | Probability threshold | Minimum mask area (pixels) | Confidence gate |
|---|---:|---:|---:|
| A | 0.4 | 100 | 0.0 |
| B | 0.3 | 200 | 0.0 |
| C | 0.4 | 200 | 0.8 |
| D | 0.3 | 400 | 0.6 |

The submission implementation retains masks only when pixel probability, total predicted area and maximum confidence satisfy the configured strict comparisons. Empty masks are encoded as a single space (`" "`). Scratch U-Net is an independent baseline, not a member of Ensemble V4.

## Evaluation

The historical local competition-score implementation is:

**Score = 0.70 × Foreground Dice + 0.20 × FP Score + 0.10 × Empty Accuracy**

Foreground Dice measures overlap on ground-truth-positive image/class pairs. FP Score is implemented locally as one minus the mean false-positive pixel fraction on empty pairs. Empty Accuracy measures the fraction of ground-truth-empty pairs predicted as empty. The local implementation has not been independently verified against the remote evaluator.

## Repository organization

```text
.
├── README.md
├── requirements.txt
├── notebooks/           # Training experiments and final inference notebook
├── scripts/
│   ├── config.py        # Shared configuration
│   ├── dataset.py       # Dataset loading and preprocessing
│   ├── models.py        # Model definitions
│   ├── train.py         # EfficientNet-B3 training
│   ├── metrics.py       # Evaluation metrics
│   ├── rle_utils.py     # RLE encoding and decoding
│   ├── checkpoints.py   # Checkpoint loading
│   └── inference.py     # Ensemble V4 inference
├── results/
│   └── model_results.md
└── reports/             # Final technical report (when added)
```

This is the intended consolidated repository layout. Historical work is retained in branches `milestone-1` through `milestone-5` and the seven experiment branches listed above. 

## Experiment tracking

[Registered W&B project: 24f3001385-t32026](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026)

Representative training runs:

- [Scratch U-Net](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/73vfzo1m)
- [Pretrained ResNet34 U-Net](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/orhnp80r)
- [EfficientNet-B3 U-Net](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/nipavi18)

Further run links and metrics are documented in [results/model_results.md](results/model_results.md). W&B records for the non-SE ResNeXt50 and SegFormer-B2 experiments were not identified in the supplied run audit.

## Key observations and limitations

- Transfer learning and pairwise Dice improved recorded foreground segmentation metrics relative to early scratch runs, though empty-mask accuracy and evaluation conventions varied.
- EfficientNet-B3's recorded local score increased from 0.738651 to 0.762151 after postprocessing; its separately logged TTA score was 0.749590.
- Ensembling improved the reported public leaderboard results over the listed standalone models.
- Rare defects, false positives and the gap between local validation and public leaderboard performance remain important limitations. More consistent held-out evaluation and calibration are possible future improvements.

## Academic context

This repository documents the D&G course project, including milestones, experiments, training code, inference and results. Competition data and checkpoints should be accessed through their authorized Kaggle locations.
