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

Status 3/3 domains verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 | 89.637 |
| L2 input | 56.195 | 78.988 | 56.021 | 63.735 |
| Change (pp) | -35.209 | -11.138 | -31.359 | -25.902 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 93.960 | 93.191 | 91.604 | 92.918 |
| L2 input | 61.633 | 82.775 | 57.425 | 67.278 |
| Change (pp) | -32.327 | -10.415 | -34.179 | -25.640 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 85.690 | 87.344 | 86.201 | 86.412 |
| L2 input | 44.037 | 75.550 | 55.629 | 58.405 |
| Change (pp) | -41.654 | -11.795 | -30.572 | -28.007 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 | 84.771 |
| L2 input | 80.726 | 80.718 | 72.793 | 78.079 |
| Change (pp) | -5.466 | -9.870 | -4.742 | -6.692 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 94.999 | 95.045 | 94.652 | 94.899 |
| L2 input | 90.206 | 87.604 | 93.396 | 90.402 |
| Change (pp) | -4.792 | -7.441 | -1.256 | -4.496 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 53.890 | 72.663 | 64.852 | 63.802 |
| L2 input | 45.954 | 53.025 | 57.528 | 52.169 |
| Change (pp) | -7.937 | -19.638 | -7.324 | -11.633 |
