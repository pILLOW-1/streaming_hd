# Error-state filter with conditional likelihood

1 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) |  | 87.16 | 90.81 | 93.80 | 90.11 |
| Error-state filter (conditional CE; trajectory batch) |  |  |  |  | 90.11 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) |  | 77.61 | 86.08 | 91.88 | 90.61 |
| Error-state filter (conditional CE; trajectory batch) |  |  |  |  | 90.48 |

The matched control uses the same stopped-gradient filter with marginal Step and Prefix BCE. [Control results](../../error_state_filter_stopgrad_trajectory_seed43_20261208/result/RESULTS.md)

## Change from the matched control

Differences are percentage points, computed before rounding. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Conditional CE Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Factuality](Factuality.ErrorStateFilterConditionalCETrajectory.json) | 47 / 8 | -0.00 | -0.13 | 72.75 | 72.05 | -0.70 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Conditional CE rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Factuality](Factuality.ErrorStateFilterConditionalCETrajectory.json) | 157 | 1515 |  | 63.02 |  |

Control VAL correction scores were unavailable in the saved archives for Factuality (NOT_SAVED).

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
