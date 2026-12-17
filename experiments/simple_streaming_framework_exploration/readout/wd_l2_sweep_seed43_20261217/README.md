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

Status 1/3 domains verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.126 |  |  |
| L2 WD 0.01 |  | 78.988 |  |  |
| L2 reduced WD |  | 88.954 |  |  |
| Change vs original (pp) |  | -1.172 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 93.191 |  |  |
| L2 WD 0.01 |  | 82.775 |  |  |
| L2 reduced WD |  | 92.103 |  |  |
| Change vs original (pp) |  | -1.087 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 87.344 |  |  |
| L2 WD 0.01 |  | 75.550 |  |  |
| L2 reduced WD |  | 86.095 |  |  |
| Change vs original (pp) |  | -1.250 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.588 |  |  |
| L2 WD 0.01 |  | 80.718 |  |  |
| L2 reduced WD |  | 89.930 |  |  |
| Change vs original (pp) |  | -0.658 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 95.045 |  |  |
| L2 WD 0.01 |  | 87.604 |  |  |
| L2 reduced WD |  | 94.639 |  |  |
| Change vs original (pp) |  | -0.406 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 72.663 |  |  |
| L2 WD 0.01 |  | 53.025 |  |  |
| L2 reduced WD |  | 70.990 |  |  |
| Change vs original (pp) |  | -1.672 |  |  |

## Validation sweep

Each cell gives the mean Step and Prefix AUROC (%) at the best epoch. Bold marks the selected decay. Only the selected model enters TEST.

| Decay | Logic | Fact | Science |
|---|---:|---:|---:|
| 0.001 |  | 84.837 (epoch 92) |  |
| 0.0001 |  | 87.694 (epoch 99) |  |
| 0 |  | **88.896 (epoch 100)** |  |
