# Adjacent last-token concat with linear transition heads

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 85.84 | 91.43 |  | 89.93 |
| Error-state filter (adjacent retained-step last-token concat; stop-gradient; trajectory batch) |  | 84.33 | 91.00 |  | 89.45 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 77.90 | 85.78 |  | 90.32 |
| Error-state filter (adjacent retained-step last-token concat; stop-gradient; trajectory batch) |  | 77.02 | 85.70 |  | 90.30 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both arms use Adam weight decay 0.0001. The control transitions read adjacent step pools. This variant feeds the transition heads the last tokens of those same two retained steps. [Control results](../../error_state_filter_adjacent_step_heads_20261209/result/RESULTS.md)

## Change from the adjacent pooled-step control

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Concat linear Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.AdjacentLastTokenFilter.json) | 35 / 14 | -1.50 | -0.88 | 65.33 | 63.42 | -1.91 |
| [Logic](Logic.AdjacentLastTokenFilter.json) | 48 / 9 | -0.43 | -0.08 | 54.74 | 54.45 | -0.29 |
| [Factuality](Factuality.AdjacentLastTokenFilter.json) | 50 / 5 | -0.47 | -0.02 | 70.05 | 70.85 | +0.80 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Concat linear rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.AdjacentLastTokenFilter.json) | 2897 | 16151 | 56.51 | 56.69 | +0.18 |
| [Logic](Logic.AdjacentLastTokenFilter.json) | 286 | 865 | 43.29 | 50.24 | +6.95 |
| [Factuality](Factuality.AdjacentLastTokenFilter.json) | 157 | 1515 | 61.39 | 56.71 | -4.69 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
