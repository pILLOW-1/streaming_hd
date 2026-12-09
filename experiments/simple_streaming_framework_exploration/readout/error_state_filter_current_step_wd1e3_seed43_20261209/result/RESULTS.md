# Error-state filter with current-step event heads

5 of 5 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | **87.29** | **90.32** | 93.80 | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) | **80.43** | 87.16 | 89.86 | **93.80** | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | **85.95** | 91.87 | **90.59** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) | 68.07 | **77.60** | 85.65 | **91.89** | 90.58 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Adam weight decay is 0.001 in this arm and 0.0001 in the [accepted control](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md). Bold compares unrounded AUROC; values are displayed to two decimals.

## Change from Adam weight decay 0.0001

Differences are percentage points, computed before rounding on matching split identities and position counts. Prefix A_post uses all Prefix positives and negatives following an earlier positive retained Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Current Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Math](Math.CurrentStepFilterWD1e3.json) | 49 / 6 | +0.10 | -0.30 | 61.03 | 60.67 | -0.36 |
| [Science](Science.CurrentStepFilterWD1e3.json) | 46 / 3 | -0.13 | +0.56 | 64.55 | 64.67 | +0.12 |
| [Logic](Logic.CurrentStepFilterWD1e3.json) | 48 / 22 | -0.46 | -0.30 | 53.94 | 53.83 | -0.11 |
| [Multi-hop](Multi-hop.CurrentStepFilterWD1e3.json) | 48 / 7 | +0.00 | +0.01 | 72.37 | 72.40 | +0.03 |
| [Fact](Factuality.CurrentStepFilterWD1e3.json) | 47 / 8 | +0.00 | -0.02 | 72.74 | 72.62 | -0.11 |

## VAL correction AUROC from the selected checkpoint

Rho is evaluated on current Step=0 positions with immediately previous retained Prefix=1; current Prefix=0 identifies a correction. Scores are recomputed from saved VAL predictions only.

| Domain | Corrections | Continuations | Control rho AUROC | Current rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Math](Math.CurrentStepFilterWD1e3.json) | 7303 | 44264 | 46.99 | 47.29 | +0.30 |
| [Science](Science.CurrentStepFilterWD1e3.json) | 2897 | 16151 | 57.88 | 57.52 | -0.36 |
| [Logic](Logic.CurrentStepFilterWD1e3.json) | 286 | 865 | 47.36 | 44.07 | -3.29 |
| [Multi-hop](Multi-hop.CurrentStepFilterWD1e3.json) | 472 | 5424 | 66.32 | 66.31 | -0.01 |
| [Fact](Factuality.CurrentStepFilterWD1e3.json) | 157 | 1515 | 62.56 | 62.32 | -0.24 |

Each domain selects one checkpoint across all 64 layers using complete own VAL. Each selected checkpoint receives one TEST pass; extra model replay is waived. Earlier accepted domains are retained without refitting.
