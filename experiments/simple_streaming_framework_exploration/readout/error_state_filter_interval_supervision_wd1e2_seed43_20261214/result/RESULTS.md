# Current-step interval supervision at WD 0.01

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step interval supervision; stop-gradient; trajectory batch; weight decay 1e-2) | 91.60 | 90.13 | 86.04 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step interval supervision; stop-gradient; trajectory batch; weight decay 1e-2) | 86.62 | 90.55 | 78.72 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Interval adds multi-step transition supervision on TRAIN only. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Interval Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.Interval.json) | 48 / 9 | +0.19 | +0.43 | 53.89 | 54.56 | +0.67 |
| [Factuality](Factuality.Interval.json) | 47 / 8 | 0.00 | -0.03 | 72.66 | 72.49 | -0.18 |
| [Science](Science.Interval.json) | 34 / 14 | -1.34 | +1.19 | 64.85 | 66.05 | +1.20 |

## VAL correction AUROC from the selected checkpoint

interval supervision uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | interval supervision rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.Interval.json) | 286 | 865 | 44.16 | 50.53 | +6.37 |
| [Factuality](Factuality.Interval.json) | 157 | 1515 | 61.61 | 60.62 | -0.99 |
| [Science](Science.Interval.json) | 2897 | 16151 | 57.86 | 55.92 | -1.94 |

## Step decomposition on TEST

| Domain | WD pre | interval supervision pre | Delta pre | WD post | interval supervision post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 93.94 | -0.02 | 85.69 | 86.36 | +0.67 |
| Factuality | 93.19 | 93.19 | 0.00 | 87.34 | 87.34 | 0.00 |
| Science | 91.60 | 90.79 | -0.82 | 86.20 | 84.72 | -1.48 |

## Prefix decomposition on TEST

| Domain | WD pre | interval supervision pre | Delta pre | WD post | interval supervision post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 95.37 | +0.37 | 53.89 | 54.56 | +0.67 |
| Factuality | 95.04 | 95.05 | 0.00 | 72.66 | 72.49 | -0.18 |
| Science | 94.65 | 95.82 | +1.17 | 64.85 | 66.05 | +1.20 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | interval supervision lost | WD no hit yet | interval supervision no hit yet | WD post | interval supervision post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 238 | 89 | 902 | 930 | 59.51 | 57.56 |
| Factuality | 80 | 84 | 601 | 569 | 66.79 | 66.60 |
| Science | 5702 | 2143 | 6873 | 9638 | 64.28 | 65.62 |

## Sensitivity to the starting state on VAL

For intervals beginning at or after the first positive retained Prefix, hold subsequent observations fixed. Report the mean absolute product of (1-q)(1-rho-eta) across the interval, as a percentage. This equals the mean absolute difference in end probabilities from U and R. Each available interval has equal weight within a length. This diagnostic did not affect selection.

| Domain | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 81.820 | 69.015 | 50.681 | 29.527 | 11.701 | 2.061 |
| Factuality | 59.703 | 38.267 | 17.874 | 4.966 | 0.466 | 0.005 |
| Science | 84.385 | 71.999 | 53.609 | 31.669 | 13.084 | 3.300 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
