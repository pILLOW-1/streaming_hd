# Error-state filter with three current-step event heads

5 of 5 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | **80.51** | 87.16 | **90.81** | **93.80** | **90.11** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | **87.29** | 90.32 | **93.80** | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | 67.05 | **77.61** | **86.08** | **91.88** | **90.61** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | 85.95 | 91.87 | 90.59 |

The historical reference used marginal Step and Prefix BCE and all earlier original steps, including steps without retained labels, as detector history. The simplified heads use current-step features and the detector advances on retained steps. Both runs use the same marginal BCE objective. [Control results](../../error_state_filter_stopgrad_trajectory_seed43_20261208/result/RESULTS.md)

## Change from the historical reference

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Current-step heads Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.ErrorStateFilterSimpleEventsTrajectory.json) | 47 / 3 | +0.14 | -0.57 | 64.66 | 64.55 | -0.11 |
| [Logic](Logic.ErrorStateFilterSimpleEventsTrajectory.json) | 48 / 13 | -0.49 | -0.13 | 54.93 | 53.94 | -0.98 |
| [Factuality](Factuality.ErrorStateFilterSimpleEventsTrajectory.json) | 47 / 8 | 0.00 | -0.01 | 72.75 | 72.74 | -0.02 |
| [Multi-hop](Multi-hop.ErrorStateFilterSimpleEventsTrajectory.json) | 48 / 7 | -0.00 | -0.00 | 72.34 | 72.37 | +0.02 |
| [Math](Math.ErrorStateFilterSimpleEventsTrajectory.json) | 49 / 6 | -0.19 | +1.33 | 59.51 | 61.03 | +1.52 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.ErrorStateFilterSimpleEventsTrajectory.json) | 2897 | 16151 |  | 57.88 |  |
| [Logic](Logic.ErrorStateFilterSimpleEventsTrajectory.json) | 286 | 865 |  | 47.36 |  |
| [Factuality](Factuality.ErrorStateFilterSimpleEventsTrajectory.json) | 157 | 1515 |  | 62.56 |  |
| [Multi-hop](Multi-hop.ErrorStateFilterSimpleEventsTrajectory.json) | 472 | 5424 |  | 66.32 |  |
| [Math](Math.ErrorStateFilterSimpleEventsTrajectory.json) | 7303 | 44264 |  | 46.99 |  |

Control VAL correction scores were unavailable in the saved archives for Science (NOT_SAVED), Logic (NOT_SAVED), Factuality (NOT_SAVED).

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.

Multi-hop control rho: NOT_SAVED; no control-model replay.

Math control rho: NOT_SAVED; no control-model replay.
