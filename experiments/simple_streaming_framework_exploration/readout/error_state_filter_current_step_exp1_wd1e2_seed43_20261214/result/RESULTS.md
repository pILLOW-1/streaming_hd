# Current-step Exp-1 at WD 0.01

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step Exp-1; stop-gradient; trajectory batch; weight decay 1e-2) | 92.22 | 90.07 | 87.21 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step Exp-1; stop-gradient; trajectory batch; weight decay 1e-2) | 86.24 | 90.24 | 77.73 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The new detector uses exponent 1 in place of 3 for all three current-step heads. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Exp1WD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.Exp1WD1e2.json) | 48 / 13 | +0.82 | +0.05 | 53.89 | 53.79 | -0.10 |
| [Factuality](Factuality.Exp1WD1e2.json) | 47 / 8 | -0.06 | -0.35 | 72.66 | 71.31 | -1.36 |
| [Science](Science.Exp1WD1e2.json) | 47 / 3 | -0.17 | +0.20 | 64.85 | 64.93 | +0.08 |

## VAL correction AUROC from the selected checkpoint

Exp-1 uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Exp-1 rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.Exp1WD1e2.json) | 286 | 865 | 44.16 | 43.98 | -0.18 |
| [Factuality](Factuality.Exp1WD1e2.json) | 157 | 1515 | 61.61 | 62.62 | +1.01 |
| [Science](Science.Exp1WD1e2.json) | 2897 | 16151 | 57.86 | 57.70 | -0.16 |

## Step decomposition on TEST

| Domain | WD pre | Exp-1 pre | Delta pre | WD post | Exp-1 post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 94.74 | +0.78 | 85.69 | 86.60 | +0.91 |
| Factuality | 93.19 | 93.30 | +0.11 | 87.34 | 87.13 | -0.21 |
| Science | 91.60 | 91.81 | +0.20 | 86.20 | 85.93 | -0.27 |

## Prefix decomposition on TEST

| Domain | WD pre | Exp-1 pre | Delta pre | WD post | Exp-1 post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 95.09 | +0.09 | 53.89 | 53.79 | -0.10 |
| Factuality | 95.04 | 94.94 | -0.10 | 72.66 | 71.31 | -1.36 |
| Science | 94.65 | 95.01 | +0.36 | 64.85 | 64.93 | +0.08 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | Exp-1 lost | WD no hit yet | Exp-1 no hit yet | WD post | Exp-1 post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 238 | 171 | 902 | 1001 | 59.51 | 58.86 |
| Factuality | 80 | 87 | 601 | 583 | 66.79 | 67.44 |
| Science | 5702 | 5328 | 6873 | 7237 | 64.28 | 64.19 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
