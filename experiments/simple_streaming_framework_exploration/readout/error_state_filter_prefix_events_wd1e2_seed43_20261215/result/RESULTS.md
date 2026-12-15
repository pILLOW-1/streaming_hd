# Prefix event heads at WD 0.01

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (prefix event heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.60 | 90.13 | 87.38 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (prefix event heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.63 | 90.53 | 78.60 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The new detector uses retained prefix pooling at rate 0.003 for both event heads. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | PrefixEventsWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.PrefixEventsWD1e2.json) | 48 / 9 | +0.19 | +0.44 | 53.89 | 54.41 | +0.52 |
| [Factuality](Factuality.PrefixEventsWD1e2.json) | 47 / 4 | +0.01 | -0.06 | 72.66 | 71.93 | -0.73 |
| [Science](Science.PrefixEventsWD1e2.json) | 47 / 3 | 0.00 | +1.07 | 64.85 | 65.64 | +0.79 |

## VAL correction AUROC from the selected checkpoint

E1 uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous retained-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | E1 rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.PrefixEventsWD1e2.json) | 286 | 865 | 44.16 | 53.94 | +9.78 |
| [Factuality](Factuality.PrefixEventsWD1e2.json) | 157 | 1515 | 61.61 | 64.02 | +2.42 |
| [Science](Science.PrefixEventsWD1e2.json) | 2897 | 16151 | 57.86 | 56.60 | -1.26 |

## Step decomposition on TEST

| Domain | WD pre | E1 pre | Delta pre | WD post | E1 post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 93.94 | -0.02 | 85.69 | 86.36 | +0.67 |
| Factuality | 93.19 | 93.25 | +0.06 | 87.34 | 87.30 | -0.04 |
| Science | 91.60 | 91.60 | 0.00 | 86.20 | 86.20 | 0.00 |

## Prefix decomposition on TEST

| Domain | WD pre | E1 pre | Delta pre | WD post | E1 post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 95.42 | +0.42 | 53.89 | 54.41 | +0.52 |
| Factuality | 95.04 | 95.15 | +0.11 | 72.66 | 71.93 | -0.73 |
| Science | 94.65 | 96.09 | +1.44 | 64.85 | 65.64 | +0.79 |

## VAL retention at threshold 0.5

Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.

| Domain | WD lost | E1 lost | WD no hit yet | E1 no hit yet | WD post | E1 post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 238 | 8 | 902 | 972 | 59.51 | 57.89 |
| Factuality | 80 | 66 | 601 | 577 | 66.79 | 65.59 |
| Science | 5702 | 3564 | 6873 | 8539 | 64.28 | 64.87 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
