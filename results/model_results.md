# Model Results and Experiment Tracking

Industrial Surface Defect Detection — D&G Project

## 1. Individual model results

| GitHub experiment branch | Epochs | Final logged Dice | Final empty accuracy | Best raw official validation score | Postprocessed validation score | W&B run |
|---|---:|---:|---:|---:|---:|---|
| `experiment/scratch-unet-baseline` | 20 | 0.321054 | 0.824228 | — | — | [73vfzo1m](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/73vfzo1m) |
| `experiment/pretrained-resnet34` | 30 | 0.433051 | 0.944375 | — | — | [orhnp80r](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/orhnp80r) |
| `experiment/pairwise-dice-ensemble` (ResNet34 pairwise training) | 30 | 0.563153 | 0.675175 | — | — | [g4pjdm1a](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/g4pjdm1a) |
| `experiment/efficientnet-b3` | 30 | 0.677345 | 0.648730 | 0.738651 | 0.762151 | [nipavi18](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/nipavi18) |
| `experiment/se-resnext50-pseudolabeling` (base training) | 36 | 0.634098 | 0.625147 | 0.706646 | — | [dw74notj](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/dw74notj) |
| Same branch (pseudo-label fine-tuning) | 14 | 0.656064 | 0.638958 | 0.722833 | — | [emvku2cw](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/emvku2cw) |

**Metric notes:** A dash means unavailable in the records. The earlier runs log `val_dice_pos` and `val_empty_acc`, whereas later runs log `foreground_dice` and `empty_accuracy`. Identical implementations, averaging and validation splits have not been established. Final-epoch metrics and best-epoch scores are deliberately separate. IoU, precision, recall and F1 were not logged in the inspected W&B records.

Additional relevant records: the modified scratch baseline [xga1oc10](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/xga1oc10) records final Dice 0.307992 and empty accuracy 0.671749. The pairwise ResNet34 run with brightness/contrast flag [3p7pz74g](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/3p7pz74g) records final Dice 0.562332 and empty accuracy 0.664933. The second 14-epoch pseudo-label run [cormxry4](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026/runs/cormxry4) records best official score 0.723284 at logged epoch 7.

## 2. Reported Kaggle public leaderboard results

| Model / strategy | Public LB |
|---|---:|
| Original ResNet34 U-Net | 0.67378 |
| EfficientNet-B3 U-Net | 0.66496 |
| ResNeXt50 U-Net (Exp 12) | 0.65369 |
| SegFormer-B2 / MiT-B2 U-Net | 0.67303 |
| **Ensemble V4 (selected final inference)** | **0.70061** |
| Four-model ensemble with pseudo-fine-tuned SE-ResNeXt50 (Phase 2B) | 0.70089 |

## 3. Final inference

Ensemble V4 equally averages ResNet34 U-Net (grayscale), EfficientNet-B3 U-Net (grayscale) and ResNeXt50-32x4d U-Net (pseudo-RGB). It uses four-view test-time augmentation and class-specific postprocessing. The scratch baseline is an independent training experiment, not a member of the final ensemble. The selected notebook's exact fresh leaderboard result is not established in the available records.

## 4. Main observations

- Pairwise Dice improved recorded positive-mask Dice relative to the earlier batch Dice ResNet34 runs, but reduced empty-mask accuracy. These are not fully controlled comparisons.
- EfficientNet-B3 postprocessing improved its recorded validation score from 0.738651 to 0.762151. Its separately logged TTA score was 0.749590.
- The two full pseudo-label fine-tuning runs recorded higher best validation scores than the base SE-ResNeXt50 run; exact validation equivalence and checkpoint lineage are not established.
- Ensemble V4 outperformed the reported standalone public scores listed above.

W&B course project: [24f3001385-t32026](https://wandb.ai/ankushwaha-indian-institute-of-technology-madras/24f3001385-t32026).
