# Error-state filter with direct correction and re-entry supervision

5 of 5 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | **80.51** | **87.16** | 90.81 | **93.80** | **90.11** |
| Error-state filter (stop-gradient; trajectory batch) + correction and re-entry supervision | **80.51** | 86.01 | **91.23** | 93.64 | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | **67.05** | **77.61** | **86.08** | 91.88 | **90.61** |
| Error-state filter (stop-gradient; trajectory batch) + correction and re-entry supervision | 66.44 | 75.79 | 85.54 | **92.72** | 90.58 |

The historical reference used marginal Step and Prefix BCE and all earlier original steps, including steps without retained labels, as detector history. The event-supervised detector uses only retained steps. Both the history policy and loss changed. [Control results](../../error_state_filter_stopgrad_trajectory_seed43_20261208/result/RESULTS.md)

## Change from the historical reference

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Event supervision Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.ErrorStateFilterEventSupervisionTrajectory.json) | 48 / 1 | -1.14 | -1.82 | 64.66 | 61.76 | -2.90 |
| [Logic](Logic.ErrorStateFilterEventSupervisionTrajectory.json) | 48 / 5 | +0.42 | -0.53 | 54.93 | 53.12 | -1.80 |
| [Factuality](Factuality.ErrorStateFilterEventSupervisionTrajectory.json) | 47 / 8 | 0.00 | -0.02 | 72.75 | 72.47 | -0.28 |
| [Multi-hop](Multi-hop.ErrorStateFilterEventSupervisionTrajectory.json) | 46 / 8 | -0.16 | +0.85 | 72.34 | 74.54 | +2.19 |
| [Math](Math.ErrorStateFilterEventSupervisionTrajectory.json) | 35 / 5 | -0.00 | -0.61 | 59.51 | 59.08 | -0.43 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Event supervision rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.ErrorStateFilterEventSupervisionTrajectory.json) | 2897 | 16151 |  | 57.90 |  |
| [Logic](Logic.ErrorStateFilterEventSupervisionTrajectory.json) | 286 | 865 |  | 52.73 |  |
| [Factuality](Factuality.ErrorStateFilterEventSupervisionTrajectory.json) | 157 | 1515 |  | 60.82 |  |
| [Multi-hop](Multi-hop.ErrorStateFilterEventSupervisionTrajectory.json) | 472 | 5424 |  | 63.61 |  |
| [Math](Math.ErrorStateFilterEventSupervisionTrajectory.json) | 7303 | 44264 |  | 60.33 |  |

Control VAL correction scores were unavailable in the saved archives for Science (NOT_SAVED), Logic (NOT_SAVED), Factuality (NOT_SAVED).

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.

Multi-hop control rho: NOT_SAVED; no control-model replay.

Math control rho: NOT_SAVED; no control-model replay.
