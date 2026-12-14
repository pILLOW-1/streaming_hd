# Direction of Prefix transitions

1 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.38 | 91.40 |  | 90.13 |
| Error-state filter (current-step heads; transition CE; stop-gradient; trajectory batch; weight decay 1e-2) |  |  |  |  | 90.13 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.53 | 86.19 |  | 90.59 |
| Error-state filter (current-step heads; transition CE; stop-gradient; trajectory batch; weight decay 1e-2) |  |  |  |  | 90.65 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The added objective is a unit-weight cross-entropy over Break, Hold and Repair from the original transition masses. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | TransitionCEWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Factuality](Factuality.TransitionCEWD1e2.json) | 47 / 8 | 0.00 | +0.06 | 72.66 | 72.65 | -0.01 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Transition CE rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Factuality](Factuality.TransitionCEWD1e2.json) | 157 | 1515 | 61.61 | 61.56 | -0.05 |

## Step decomposition on TEST

| Domain | WD pre | CE pre | Delta pre | WD post | CE post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 93.19 | 93.19 | 0.00 | 87.34 | 87.34 | 0.00 |

## Prefix decomposition on TEST

| Domain | WD pre | CE pre | Delta pre | WD post | CE post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 95.04 | 95.12 | +0.08 | 72.66 | 72.65 | -0.01 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
