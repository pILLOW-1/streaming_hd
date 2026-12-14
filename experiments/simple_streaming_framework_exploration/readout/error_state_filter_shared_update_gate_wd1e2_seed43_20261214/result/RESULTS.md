# Shared update gate

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step heads; shared update gate; stop-gradient; trajectory batch; weight decay 1e-2) | 91.84 | 90.23 | 85.73 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step heads; shared update gate; stop-gradient; trajectory batch; weight decay 1e-2) | 86.67 | 90.61 | 78.57 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. A learned sigmoid gate initialized at 0.05 scales both event rates. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | SharedUpdateGateWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.SharedUpdateGateWD1e2.json) | 48 / 8 | +0.44 | +0.48 | 53.89 | 55.95 | +2.06 |
| [Factuality](Factuality.SharedUpdateGateWD1e2.json) | 47 / 6 | +0.11 | +0.02 | 72.66 | 72.83 | +0.16 |
| [Science](Science.SharedUpdateGateWD1e2.json) | 35 / 8 | -1.65 | +1.03 | 64.85 | 66.74 | +1.89 |

## VAL correction AUROC from the selected checkpoint

The learned correction score is alpha times rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Effective gated rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.SharedUpdateGateWD1e2.json) | 286 | 865 | 44.16 | 43.12 | -1.04 |
| [Factuality](Factuality.SharedUpdateGateWD1e2.json) | 157 | 1515 | 61.61 | 59.61 | -1.99 |
| [Science](Science.SharedUpdateGateWD1e2.json) | 2897 | 16151 | 57.86 | 58.33 | +0.48 |

## Step decomposition on TEST

| Domain | WD pre | Gate pre | Delta pre | WD post | Gate post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 93.96 | 93.96 | 0.00 | 85.69 | 87.10 | +1.41 |
| Factuality | 93.19 | 93.18 | -0.01 | 87.34 | 87.56 | +0.22 |
| Science | 91.60 | 89.74 | -1.86 | 86.20 | 84.61 | -1.59 |

## Prefix decomposition on TEST

| Domain | WD pre | Gate pre | Delta pre | WD post | Gate post | Delta post |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 95.00 | 95.05 | +0.05 | 53.89 | 55.95 | +2.06 |
| Factuality | 95.04 | 95.03 | -0.01 | 72.66 | 72.83 | +0.16 |
| Science | 94.65 | 94.53 | -0.13 | 64.85 | 66.74 | +1.89 |

## Fixed versus learned update speed

The [5% control](../../logic_fact_slow05_test_seed43_20261214/result/README.md) reused WD checkpoints. The learned gate was trained from scratch with independent layer selection. Changes include training and selection effects.

| Domain | Fixed Prefix | Learned Prefix | Change (pp) | Fixed post | Learned post | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 86.79 | 86.67 | -0.12 | 55.40 | 55.95 | +0.56 |
| Factuality | 90.44 | 90.61 | +0.17 | 70.38 | 72.83 | +2.44 |
| Science | 78.70 | 78.57 | -0.14 | 65.91 | 66.74 | +0.83 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
