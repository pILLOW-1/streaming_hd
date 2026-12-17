# Qwen L2-normalized ablation

The fixed layers were selected by the original WD model. The L2-normalized model selects only the epoch. All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 91.404 | 90.126 |  |  |
| L2 input | 56.195 | 78.988 |  |  |
| Change (pp) | -35.209 | -11.138 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 93.960 | 93.191 |  |  |
| L2 input | 61.633 | 82.775 |  |  |
| Change (pp) | -32.327 | -10.415 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 85.690 | 87.344 |  |  |
| L2 input | 44.037 | 75.550 |  |  |
| Change (pp) | -41.654 | -11.795 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 86.191 | 90.588 |  |  |
| L2 input | 80.726 | 80.718 |  |  |
| Change (pp) | -5.466 | -9.870 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 94.999 | 95.045 |  |  |
| L2 input | 90.206 | 87.604 |  |  |
| Change (pp) | -4.792 | -7.441 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 53.890 | 72.663 |  |  |
| L2 input | 45.954 | 53.025 |  |  |
| Change (pp) | -7.937 | -19.638 |  |  |
