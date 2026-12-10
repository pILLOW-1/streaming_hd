# Delta error memory

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (delta error memory, sigmoid gates; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.38 | 91.40 |  | 90.12 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (delta error memory, sigmoid gates; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.49 | 86.19 |  | 90.58 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The experimental event heads use two 32-dimensional delta memories. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Delta memory Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.DeltaSigmoidMemoryWD1e2.json) | 47 / 3 | 0.00 | -0.05 | 64.85 | 64.84 | -0.01 |
| [Logic](Logic.DeltaSigmoidMemoryWD1e2.json) | 48 / 13 | 0.00 | 0.00 | 53.89 | 53.19 | -0.70 |
| [Factuality](Factuality.DeltaSigmoidMemoryWD1e2.json) | 47 / 8 | 0.00 | -0.01 | 72.66 | 72.67 | +0.01 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Delta memory rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.DeltaSigmoidMemoryWD1e2.json) | 2897 | 16151 | 57.86 | 57.87 | +0.02 |
| [Logic](Logic.DeltaSigmoidMemoryWD1e2.json) | 286 | 865 | 44.16 | 47.74 | +3.58 |
| [Factuality](Factuality.DeltaSigmoidMemoryWD1e2.json) | 157 | 1515 | 61.61 | 61.55 | -0.05 |

## Selected checkpoint validation diagnostics

| Domain | Epoch | Lambda correction | Lambda reentry | Gamma Step | Address AUROC | Raw correction AUROC | Modulated correction AUROC | State within accumulated errors | Step A_post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Factuality | 8 | 0.01812 | 0.01842 | -0.00687 | 57.95 | 61.54 | 61.55 | 67.09 | 87.08 |
| Logic | 13 | 0.02505 | 0.01783 | 0.00588 | 51.89 | 45.70 | 47.74 | 57.64 | 89.99 |
| Science | 3 | 0.02102 | 0.01796 | -0.01217 | 52.86 | 57.86 | 57.87 | 64.24 | 83.16 |

State within accumulated errors is Prefix AUROC where a retained Step error has occurred up to and including the current step. The linked JSON additionally reports the no-new-error subset and pair-weighted comparisons at the same count of prior Step errors. Correction AUROCs above use previous retained Prefix=1 and current Step=0; current Prefix=0 is positive. Each result JSON includes all epochs of the selected layer.

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
