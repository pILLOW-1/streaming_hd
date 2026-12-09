# Error-state filter with three current-step event heads

4 of 5 requested domains independently verified; Math pending.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **80.32** | **87.29** | **90.32** | 93.80 | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) |  | 87.16 | 89.86 | **93.80** | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | **85.95** | 91.87 | **90.59** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) |  | **77.60** | 85.65 | **91.89** | 90.58 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Adam weight decay is 0.001 in this arm and 0.0001 in the control. [Control results](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md)

## Change from Adam weight decay 0.0001

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Current-step heads Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepFilterWD1e3.json) | 46 / 3 | -0.13 | +0.56 | 64.55 | 64.67 | +0.12 |
| [Logic](Logic.CurrentStepFilterWD1e3.json) | 48 / 22 | -0.46 | -0.30 | 53.94 | 53.83 | -0.11 |
| [Factuality](Factuality.CurrentStepFilterWD1e3.json) | 47 / 8 | 0.00 | -0.02 | 72.74 | 72.62 | -0.11 |
| [Multi-hop](Multi-hop.CurrentStepFilterWD1e3.json) | 48 / 7 | +0.00 | +0.01 | 72.37 | 72.40 | +0.03 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepFilterWD1e3.json) | 2897 | 16151 | 57.88 | 57.52 | -0.36 |
| [Logic](Logic.CurrentStepFilterWD1e3.json) | 286 | 865 | 47.36 | 44.07 | -3.29 |
| [Factuality](Factuality.CurrentStepFilterWD1e3.json) | 157 | 1515 | 62.56 | 62.32 | -0.24 |
| [Multi-hop](Multi-hop.CurrentStepFilterWD1e3.json) | 472 | 5424 | 66.32 | 66.31 | -0.01 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.

Cetus Math/Multi-hop eligibility uses the immediately preceding retained original step. Bold compares unrounded AUROC; values are displayed to two decimals.
