# Adjacent-step concat at WD 0.01

1 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (adjacent-step concat; stop-gradient; trajectory batch; weight decay 1e-2) |  | 90.17 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (adjacent-step concat; stop-gradient; trajectory batch; weight decay 1e-2) |  | 90.33 |  |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Only the two event heads read the previous retained step alongside the current step. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | AdjacentConcatWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Factuality](Factuality.AdjacentConcatWD1e2.json) | 47 / 9 | +0.05 | -0.26 | 72.66 | 70.65 | -2.01 |

## VAL correction AUROC from the selected checkpoint

Concat uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Concat rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Factuality](Factuality.AdjacentConcatWD1e2.json) | 157 | 1515 | 61.61 | 60.04 | -1.56 |

## Step decomposition on TEST

| Domain | WD pre | Concat pre | Delta pre | WD post | Concat post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 93.19 | 92.74 | -0.45 | 87.34 | 87.85 | +0.50 |

## Prefix decomposition on TEST

| Domain | WD pre | Concat pre | Delta pre | WD post | Concat post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 95.04 | 95.22 | +0.18 | 72.66 | 70.65 | -2.01 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | Concat lost | WD no hit yet | Concat no hit yet | WD post | Concat post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 80 | 2 | 601 | 497 | 66.79 | 64.53 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
