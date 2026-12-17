# Qwen L2-normalized ablation

The fixed layers were selected by the original WD model. The L2-normalized model selects only the epoch. All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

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
