# Adjacent-step concat at WD 0.01

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (adjacent-step concat; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.17 | 85.99 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (adjacent-step concat; stop-gradient; trajectory batch; weight decay 1e-2) | 85.92 | 90.33 | 77.98 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Only the two event heads read the previous retained step alongside the current step. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | AdjacentConcatWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.AdjacentConcatWD1e2.json) | 48 / 13 | 0.00 | -0.27 | 53.89 | 52.17 | -1.72 |
| [Factuality](Factuality.AdjacentConcatWD1e2.json) | 47 / 9 | +0.05 | -0.26 | 72.66 | 70.65 | -2.01 |
| [Science](Science.AdjacentConcatWD1e2.json) | 34 / 3 | -1.39 | +0.45 | 64.85 | 65.16 | +0.31 |

## VAL correction AUROC from the selected checkpoint

Concat uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Concat rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.AdjacentConcatWD1e2.json) | 286 | 865 | 44.16 | 53.56 | +9.40 |
| [Factuality](Factuality.AdjacentConcatWD1e2.json) | 157 | 1515 | 61.61 | 60.04 | -1.56 |
| [Science](Science.AdjacentConcatWD1e2.json) | 2897 | 16151 | 57.86 | 57.14 | -0.72 |

## Step decomposition on TEST

| Domain | WD pre | Concat pre | Delta pre | WD post | Concat post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 93.96 | 0.00 | 85.69 | 85.69 | 0.00 |
| Factuality | 93.19 | 92.74 | -0.45 | 87.34 | 87.85 | +0.50 |
| Science | 91.60 | 91.16 | -0.44 | 86.20 | 84.55 | -1.65 |

## Prefix decomposition on TEST

| Domain | WD pre | Concat pre | Delta pre | WD post | Concat post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 95.13 | +0.13 | 53.89 | 52.17 | -1.72 |
| Factuality | 95.04 | 95.22 | +0.18 | 72.66 | 70.65 | -2.01 |
| Science | 94.65 | 95.28 | +0.63 | 64.85 | 65.16 | +0.31 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | Concat lost | WD no hit yet | Concat no hit yet | WD post | Concat post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 238 | 139 | 902 | 1041 | 59.51 | 57.42 |
| Factuality | 80 | 2 | 601 | 497 | 66.79 | 64.53 |
| Science | 5702 | 5017 | 6873 | 7384 | 64.28 | 64.55 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
