# Qwen full-gradient ablation

The fixed layers were selected by the original WD model. The full-gradient model selects only the epoch. All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 90.126 |  |  |
| Full gradient |  | 88.653 |  |  |
| Change (pp) |  | -1.473 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 93.191 |  |  |
| Full gradient |  | 92.533 |  |  |
| Change (pp) |  | -0.658 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 87.344 |  |  |
| Full gradient |  | 85.131 |  |  |
| Change (pp) |  | -2.213 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 90.588 |  |  |
| Full gradient |  | 90.104 |  |  |
| Change (pp) |  | -0.484 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 95.045 |  |  |
| Full gradient |  | 95.183 |  |  |
| Change (pp) |  | 0.138 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD |  | 72.663 |  |  |
| Full gradient |  | 69.678 |  |  |
| Change (pp) |  | -2.985 |  |  |
