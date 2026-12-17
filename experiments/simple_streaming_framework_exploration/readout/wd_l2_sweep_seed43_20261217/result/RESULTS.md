# Qwen L2-normalized ablation

The fixed layers were selected by the original WD model. The L2-normalized model selects weight decay and epoch on VAL. All positives enter both comparisons. Negatives are split by prior positive Prefix history. Means are unweighted across domains.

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
