# Current-step E3 duration at WD 0.01

2 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step E3 duration; stop-gradient; trajectory batch; weight decay 1e-2) | 90.48 | 90.13 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step E3 duration; stop-gradient; trajectory batch; weight decay 1e-2) | 84.32 | 90.73 |  |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. E3 trains on prior gold Prefix ages and evaluates using predicted ages only. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | E3 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.E3.json) | 34 / 21 | -0.92 | -1.87 | 53.89 | 55.18 | +1.29 |
| [Factuality](Factuality.E3.json) | 47 / 8 | 0.00 | +0.14 | 72.66 | 72.33 | -0.33 |

## VAL correction AUROC from the selected checkpoint

E3 duration uses the duration-adjusted correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | E3 duration rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.E3.json) | 286 | 865 | 44.16 | 52.38 | +8.22 |
| [Factuality](Factuality.E3.json) | 157 | 1515 | 61.61 | 63.08 | +1.47 |

## Step decomposition on TEST

| Domain | WD pre | E3 duration pre | Delta pre | WD post | E3 duration post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 93.03 | -0.93 | 85.69 | 84.79 | -0.90 |
| Factuality | 93.19 | 93.19 | 0.00 | 87.34 | 87.34 | 0.00 |

## Prefix decomposition on TEST

| Domain | WD pre | E3 duration pre | Delta pre | WD post | E3 duration post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 92.27 | -2.73 | 53.89 | 55.18 | +1.29 |
| Factuality | 95.04 | 95.30 | +0.25 | 72.66 | 72.33 | -0.33 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | E3 duration lost | WD no hit yet | E3 duration no hit yet | WD post | E3 duration post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 238 | 52 | 902 | 962 | 59.51 | 60.59 |
| Factuality | 80 | 44 | 601 | 586 | 66.79 | 66.31 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
