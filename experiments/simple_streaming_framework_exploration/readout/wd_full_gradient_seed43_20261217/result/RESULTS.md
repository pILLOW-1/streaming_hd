# Qwen full-gradient ablation

The fixed layers were selected by the original WD model. The full-gradient model selects only the epoch. All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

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
