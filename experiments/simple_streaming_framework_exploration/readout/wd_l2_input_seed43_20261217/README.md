# L2 normalization before the three error-state heads

Does removing the magnitude of each pooled step improve generalization?

| Configuration | Input to all three heads |
|---|---|
| WD | Original pooled vector |
| L2 input | Unit vector after pooling, epsilon 1e-12 |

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
| Adam | Learning rate 0.001, weight decay 0.01 |
| Batch | Whole trajectories to at least 256 positions, except final batch |
| Epochs | Up to 100, patience 10 |
| Selection | VAL mean AUROC, then AP, then lower BCE |
| Evaluation | One frozen TEST pass per domain. Independent saved-score checks. Extra model replay waived by user instruction. |

Status 1/3 domains verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 90.126 |  |  |
| L2 input |  | 78.988 |  |  |
| Change (pp) |  | -11.138 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 93.191 |  |  |
| L2 input |  | 82.775 |  |  |
| Change (pp) |  | -10.415 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 87.344 |  |  |
| L2 input |  | 75.550 |  |  |
| Change (pp) |  | -11.795 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 90.588 |  |  |
| L2 input |  | 80.718 |  |  |
| Change (pp) |  | -9.870 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 95.045 |  |  |
| L2 input |  | 87.604 |  |  |
| Change (pp) |  | -7.441 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 72.663 |  |  |
| L2 input |  | 53.025 |  |  |
| Change (pp) |  | -19.638 |  |  |
