# Error-state filter with conditional likelihood

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) |  | 87.16 | 90.81 | 93.80 | 90.11 |
| Error-state filter (conditional CE; trajectory batch) |  | 87.30 | 90.32 |  | 90.11 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) |  | 77.61 | 86.08 | 91.88 | 90.61 |
| Error-state filter (conditional CE; trajectory batch) |  | 77.58 | 85.96 |  | 90.48 |

The matched control uses the same stopped-gradient filter with marginal Step and Prefix BCE. [Control results](../../error_state_filter_stopgrad_trajectory_seed43_20261208/result/RESULTS.md)

## Change from the matched control

Differences are percentage points, computed before rounding. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Conditional CE Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Logic](Logic.ErrorStateFilterConditionalCETrajectory.json) | 48 / 13 | -0.49 | -0.11 | 54.93 | 54.34 | -0.59 |
| [Factuality](Factuality.ErrorStateFilterConditionalCETrajectory.json) | 47 / 8 | 0.00 | -0.13 | 72.75 | 72.05 | -0.70 |
| [Science](Science.ErrorStateFilterConditionalCETrajectory.json) | 47 / 3 | +0.14 | -0.03 | 64.66 | 64.43 | -0.24 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Conditional CE rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Logic](Logic.ErrorStateFilterConditionalCETrajectory.json) | 286 | 865 |  | 47.48 |  |
| [Factuality](Factuality.ErrorStateFilterConditionalCETrajectory.json) | 157 | 1515 |  | 63.02 |  |
| [Science](Science.ErrorStateFilterConditionalCETrajectory.json) | 2897 | 16151 |  | 57.95 |  |

Control VAL correction scores were unavailable in the saved archives for Logic (NOT_SAVED), Factuality (NOT_SAVED), Science (NOT_SAVED).

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
