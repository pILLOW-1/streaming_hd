# Error-state filter with current-step event heads

5 of 5 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | **93.80** | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | **81.05** | **87.38** | **91.40** | 93.55 | **90.13** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | 85.95 | 91.87 | **90.59** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | **77.53** | **86.19** | **92.55** | 90.59 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Adam weight decay is 0.01 in this arm and 0.0001 in the [accepted control](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md). Bold compares unrounded AUROC; values are displayed to two decimals.

## Change from Adam weight decay 0.0001

Differences are percentage points, computed before rounding on matching split identities and position counts. Prefix A_post uses all Prefix positives and negatives following an earlier positive retained Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Current Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Math](Math.CurrentStepFilterWD1e2.json) | 47 / 6 | +0.72 | -0.28 | 61.03 | 60.62 | -0.41 |
| [Science](Science.CurrentStepFilterWD1e2.json) | 47 / 3 | +0.09 | +0.49 | 64.55 | 64.85 | +0.30 |
| [Logic](Logic.CurrentStepFilterWD1e2.json) | 48 / 13 | +1.09 | +0.24 | 53.94 | 53.89 | -0.05 |
| [Multi-hop](Multi-hop.CurrentStepFilterWD1e2.json) | 48 / 20 | -0.25 | +0.67 | 72.37 | 74.22 | +1.86 |
| [Fact](Factuality.CurrentStepFilterWD1e2.json) | 47 / 8 | +0.02 | -0.01 | 72.74 | 72.66 | -0.07 |

## VAL correction AUROC from the selected checkpoint

Rho is evaluated on current Step=0 positions with immediately previous retained Prefix=1; current Prefix=0 identifies a correction. Scores are recomputed from saved VAL predictions only.

| Domain | Corrections | Continuations | Control rho AUROC | Current rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Math](Math.CurrentStepFilterWD1e2.json) | 7303 | 44264 | 46.99 | 46.50 | -0.49 |
| [Science](Science.CurrentStepFilterWD1e2.json) | 2897 | 16151 | 57.88 | 57.86 | -0.03 |
| [Logic](Logic.CurrentStepFilterWD1e2.json) | 286 | 865 | 47.36 | 44.16 | -3.20 |
| [Multi-hop](Multi-hop.CurrentStepFilterWD1e2.json) | 472 | 5424 | 66.32 | 67.46 | +1.14 |
| [Fact](Factuality.CurrentStepFilterWD1e2.json) | 157 | 1515 | 62.56 | 61.61 | -0.95 |

Each domain selects one checkpoint across all 64 layers using complete own VAL. Each selected checkpoint receives one TEST pass; extra model replay is waived. Earlier accepted domains are retained without refitting.
