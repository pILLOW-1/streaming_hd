# Step BCE and C/U/R state CE

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; C/U/R state CE) |  | 87.29 | 91.23 |  | 90.11 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; C/U/R state CE) |  | 77.58 | 86.13 |  | 90.15 |

Both arms use the same heads, retained-step history and Adam weight decay 0.0001. The new arm replaces Prefix BCE with C/U/R state CE. [Control results](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md)

## Change from the marginal BCE control

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | State CE Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepCURStateCE.json) | 47 / 3 | 0.00 | +0.54 | 64.55 | 64.17 | -0.38 |
| [Logic](Logic.CurrentStepCURStateCE.json) | 48 / 5 | +0.91 | +0.18 | 53.94 | 53.91 | -0.03 |
| [Factuality](Factuality.CurrentStepCURStateCE.json) | 47 / 8 | 0.00 | -0.44 | 72.74 | 71.99 | -0.75 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | State CE rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepCURStateCE.json) | 2897 | 16151 | 57.88 | 57.04 | -0.84 |
| [Logic](Logic.CurrentStepCURStateCE.json) | 286 | 865 | 47.36 | 52.33 | +4.96 |
| [Factuality](Factuality.CurrentStepCURStateCE.json) | 157 | 1515 | 62.56 | 60.23 | -2.33 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
