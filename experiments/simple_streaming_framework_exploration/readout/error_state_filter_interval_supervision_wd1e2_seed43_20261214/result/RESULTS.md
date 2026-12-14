# Current-step interval supervision at WD 0.01

1 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step interval supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 90.13 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step interval supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 90.55 |  |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Interval adds multi-step transition supervision on TRAIN only. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Interval Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Factuality](Factuality.Interval.json) | 47 / 8 | 0.00 | -0.03 | 72.66 | 72.49 | -0.18 |

## VAL correction AUROC from the selected checkpoint

interval supervision uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | interval supervision rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Factuality](Factuality.Interval.json) | 157 | 1515 | 61.61 | 60.62 | -0.99 |

## Step decomposition on TEST

| Domain | WD pre | interval supervision pre | Delta pre | WD post | interval supervision post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 93.19 | 93.19 | 0.00 | 87.34 | 87.34 | 0.00 |

## Prefix decomposition on TEST

| Domain | WD pre | interval supervision pre | Delta pre | WD post | interval supervision post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 95.04 | 95.05 | 0.00 | 72.66 | 72.49 | -0.18 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | interval supervision lost | WD no hit yet | interval supervision no hit yet | WD post | interval supervision post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 80 | 84 | 601 | 569 | 66.79 | 66.60 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
