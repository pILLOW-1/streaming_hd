# Current-step hysteresis at WD 0.01

2 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step hysteresis; stop-gradient; trajectory batch; weight decay 1e-2) | 91.81 | 90.13 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step hysteresis; stop-gradient; trajectory batch; weight decay 1e-2) | 86.62 | 90.37 |  |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Hysteresis projects the conditional unresolved share onto learned bounds before writing new errors. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Hysteresis Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.Hysteresis.json) | 48 / 11 | +0.41 | +0.43 | 53.89 | 55.55 | +1.66 |
| [Factuality](Factuality.Hysteresis.json) | 47 / 8 | 0.00 | -0.22 | 72.66 | 70.80 | -1.86 |

## VAL correction AUROC from the selected checkpoint

hysteresis uses one minus the upper bound as a correction score. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | hysteresis rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.Hysteresis.json) | 286 | 865 | 44.16 | 45.45 | +1.29 |
| [Factuality](Factuality.Hysteresis.json) | 157 | 1515 | 61.61 | 60.84 | -0.77 |

## Step decomposition on TEST

| Domain | WD pre | hysteresis pre | Delta pre | WD post | hysteresis post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 94.10 | +0.14 | 85.69 | 86.70 | +1.01 |
| Factuality | 93.19 | 93.19 | 0.00 | 87.34 | 87.34 | 0.00 |

## Prefix decomposition on TEST

| Domain | WD pre | hysteresis pre | Delta pre | WD post | hysteresis post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 95.09 | +0.09 | 53.89 | 55.55 | +1.66 |
| Factuality | 95.04 | 95.24 | +0.19 | 72.66 | 70.80 | -1.86 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | hysteresis lost | WD no hit yet | hysteresis no hit yet | WD post | hysteresis post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 238 | 150 | 902 | 896 | 59.51 | 57.81 |
| Factuality | 80 | 73 | 601 | 543 | 66.79 | 66.10 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
