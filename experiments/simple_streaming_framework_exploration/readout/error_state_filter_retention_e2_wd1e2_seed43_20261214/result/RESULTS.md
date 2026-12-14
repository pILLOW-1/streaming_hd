# E2 state retention

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step heads; E2 state retention; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.09 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step heads; E2 state retention; stop-gradient; trajectory batch; weight decay 1e-2) | 85.90 | 90.60 | 77.83 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Only E2 adds a retention penalty during training. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | RetentionE2WD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.RetentionE2WD1e2.json) | 48 / 13 | 0.00 | -0.29 | 53.89 | 53.10 | -0.79 |
| [Factuality](Factuality.RetentionE2WD1e2.json) | 47 / 8 | 0.00 | +0.02 | 72.66 | 72.69 | +0.03 |
| [Science](Science.RetentionE2WD1e2.json) | 47 / 14 | -0.29 | +0.29 | 64.85 | 64.05 | -0.81 |

## VAL correction AUROC from the selected checkpoint

E2 uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | E2 rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.RetentionE2WD1e2.json) | 286 | 865 | 44.16 | 45.44 | +1.27 |
| [Factuality](Factuality.RetentionE2WD1e2.json) | 157 | 1515 | 61.61 | 61.96 | +0.35 |
| [Science](Science.RetentionE2WD1e2.json) | 2897 | 16151 | 57.86 | 57.06 | -0.79 |

## Step decomposition on TEST

| Domain | WD pre | E2 pre | Delta pre | WD post | E2 post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 93.96 | 0.00 | 85.69 | 85.69 | 0.00 |
| Factuality | 93.19 | 93.19 | 0.00 | 87.34 | 87.34 | 0.00 |
| Science | 91.60 | 91.92 | +0.32 | 86.20 | 85.74 | -0.46 |

## Prefix decomposition on TEST

| Domain | WD pre | E2 pre | Delta pre | WD post | E2 post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 94.85 | -0.15 | 53.89 | 53.10 | -0.79 |
| Factuality | 95.04 | 95.06 | +0.01 | 72.66 | 72.69 | +0.03 |
| Science | 94.65 | 96.43 | +1.78 | 64.85 | 64.05 | -0.81 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | E2 lost | WD no hit yet | E2 no hit yet | WD post | E2 post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 238 | 195 | 902 | 989 | 59.51 | 59.00 |
| Factuality | 80 | 64 | 601 | 591 | 66.79 | 66.76 |
| Science | 5702 | 4502 | 6873 | 8087 | 64.28 | 63.70 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
