# Full gradients through the error-state filter

Does allowing Prefix loss to update the Step head improve error tracking after the first error?

| Configuration | Prefix gradient into Step |
|---|---|
| WD (historical) | Blocked |
| Full gradient | Current and previous retained steps via both state paths |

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

Status 2/3 domains verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 91.404 | 90.126 |  |  |
| Full gradient | 86.240 | 88.653 |  |  |
| Change (pp) | -5.164 | -1.473 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 93.960 | 93.191 |  |  |
| Full gradient | 88.242 | 92.533 |  |  |
| Change (pp) | -5.719 | -0.658 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 85.690 | 87.344 |  |  |
| Full gradient | 81.766 | 85.131 |  |  |
| Change (pp) | -3.925 | -2.213 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 86.191 | 90.588 |  |  |
| Full gradient | 83.919 | 90.104 |  |  |
| Change (pp) | -2.272 | -0.484 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 94.999 | 95.045 |  |  |
| Full gradient | 92.753 | 95.183 |  |  |
| Change (pp) | -2.246 | 0.138 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 53.890 | 72.663 |  |  |
| Full gradient | 51.522 | 69.678 |  |  |
| Change (pp) | -2.368 | -2.985 |  |  |
