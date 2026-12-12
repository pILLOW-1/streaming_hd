# Token-level Delta memory on VAL

Overall / pre / post AUROC (%). Both outputs use the same selected epoch per domain. Changes use unrounded values. No TEST inference.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current step WD 0.01 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Token Delta | 94.42 / 95.75 / 89.99 | 89.88 / 93.05 / 87.03 | 84.36 / 89.90 / 83.17 |
| Change (pp) | 0.00 / 0.00 / 0.00 | -0.23 / -0.43 / -0.06 | +0.01 / +0.01 / +0.01 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current step WD 0.01 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Token Delta | 86.29 / 90.83 / 58.64 | 88.56 / 93.90 / 63.84 | 74.56 / 93.74 / 64.42 |
| Change (pp) | -0.42 / -0.34 / -0.88 | -0.35 / +0.21 / -2.95 | +0.51 / +1.20 / +0.15 |

## Selection checks

The maxima below describe the training curves only. Selection uses one epoch per domain for both tasks.

| Domain | Selected / total epochs | Highest Step post | Highest Prefix post | Norms of token scorers (new, correction, re-entry) |
|---|---:|---:|---:|---|
| Logic | 13 / 23 | 90.85 | 58.64 | 7.96e-07, 1.17e-06, 3.16e-06 |
| Factuality | 3 / 13 | 87.58 | 66.64 | 0.0881, 0.0223, 0.00548 |
| Science | 3 / 13 | 83.17 | 64.42 | 0.0121, 0.00918, 0.000804 |

Scorer norms alone do not determine attention entropy or the contribution of the memory branch. The original 64-layer search is used only to fix reference layers here.
