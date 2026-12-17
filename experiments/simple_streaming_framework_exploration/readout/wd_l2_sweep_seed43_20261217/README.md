# L2 normalization before the three error-state heads

Can weaker regularization restore performance with unit-norm inputs?

| Configuration | Input to all three heads |
|---|---|
| WD | Original pooled vector |
| L2 WD 0.001 | Unit vector after pooling, epsilon 1e-12 |
| L2 WD 0.0001 | Same |
| L2 WD 0 | Same |

The Step probability is detached in both transitions.

| Parameter | Setting |
|---|---|
| Generator | Frozen Qwen3.8-27B |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Inputs | Original text features, exponential pooling with coefficient 3 |
| History | Ordered retained original step IDs only in all splits, labels only as targets |
| Heads | Three fresh linear heads on the current step |
| Objective | Step BCE + Prefix BCE |
| Adam | Learning rate 0.001, weight decay selected on VAL |
| Batch | Whole trajectories to at least 256 positions, except final batch |
| Epochs | Up to 100, patience 10 |
| Selection | Select decay and epoch by VAL mean AUROC, then AP, then lower BCE |
| Evaluation | One frozen TEST pass per domain. Independent saved-score checks. Extra model replay waived by user instruction. |

Status 3/3 domains verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| L2 WD 0.01 | 56.195 | 78.988 | 56.021 | 63.735 |
| L2 reduced WD | 91.401 | 88.954 | 87.167 | 89.174 |
| Change vs original (pp) | -0.004 | -1.172 | -0.214 | -0.463 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| L2 WD 0.01 | 61.633 | 82.775 | 57.425 | 67.278 |
| L2 reduced WD | 93.855 | 92.103 | 91.273 | 92.410 |
| Change vs original (pp) | -0.105 | -1.087 | -0.331 | -0.508 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| L2 WD 0.01 | 44.037 | 75.550 | 55.629 | 58.405 |
| L2 reduced WD | 85.913 | 86.095 | 86.020 | 86.009 |
| Change vs original (pp) | 0.222 | -1.250 | -0.181 | -0.403 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| L2 WD 0.01 | 80.726 | 80.718 | 72.793 | 78.079 |
| L2 reduced WD | 85.838 | 89.930 | 78.028 | 84.599 |
| Change vs original (pp) | -0.353 | -0.658 | 0.493 | -0.173 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| L2 WD 0.01 | 90.206 | 87.604 | 93.396 | 90.402 |
| L2 reduced WD | 94.474 | 94.639 | 95.949 | 95.020 |
| Change vs original (pp) | -0.525 | -0.406 | 1.296 | 0.122 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| L2 WD 0.01 | 45.954 | 53.025 | 57.528 | 52.169 |
| L2 reduced WD | 54.166 | 70.990 | 64.750 | 63.302 |
| Change vs original (pp) | 0.275 | -1.672 | -0.102 | -0.500 |

## Validation sweep

Each cell gives the mean Step and Prefix AUROC (%) at the best epoch. Bold marks the selected decay. Only the selected model enters TEST.

| Decay | Logic | Fact | Science |
|---|---:|---:|---:|
| 0.001 | 79.985 (epoch 73) | 84.837 (epoch 92) | 75.067 (epoch 32) |
| 0.0001 | 86.583 (epoch 100) | 87.694 (epoch 99) | 78.435 (epoch 49) |
| 0 | **90.442 (epoch 100)** | **88.896 (epoch 100)** | **80.103 (epoch 47)** |
