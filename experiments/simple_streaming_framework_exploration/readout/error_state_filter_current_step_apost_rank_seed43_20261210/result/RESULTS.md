# Prefix A_post ranking on the current-step error-state filter

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (current-step heads; Prefix A_post pair ranking; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.16 | 91.15 |  | 89.47 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (current-step heads; Prefix A_post pair ranking; stop-gradient; trajectory batch; weight decay 1e-2) |  | 76.08 | 85.53 |  | 90.02 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. The ranking arm adds a unit-weight pairwise loss on final Prefix logits. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the marginal BCE control

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Ranking Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepPrefixAPostRankWD1e2.json) | 50 / 3 | -0.22 | -1.46 | 64.85 | 61.98 | -2.87 |
| [Logic](Logic.CurrentStepPrefixAPostRankWD1e2.json) | 46 / 5 | -0.26 | -0.66 | 53.89 | 52.89 | -1.00 |
| [Factuality](Factuality.CurrentStepPrefixAPostRankWD1e2.json) | 50 / 5 | -0.66 | -0.57 | 72.66 | 72.74 | +0.08 |

## TEST AUROC before and after an earlier positive Prefix

| Domain | Head | Control A_pre | Ranking A_pre | Change | Control A_post | Ranking A_post | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepPrefixAPostRankWD1e2.json) | Step | 91.60 | 90.79 | -0.82 | 86.20 | 86.14 | -0.06 |
| [Science](Science.CurrentStepPrefixAPostRankWD1e2.json) | Prefix | 94.65 | 95.11 | +0.46 | 64.85 | 61.98 | -2.87 |
| [Logic](Logic.CurrentStepPrefixAPostRankWD1e2.json) | Step | 93.96 | 93.76 | -0.21 | 85.69 | 85.31 | -0.38 |
| [Logic](Logic.CurrentStepPrefixAPostRankWD1e2.json) | Prefix | 95.00 | 94.43 | -0.57 | 53.89 | 52.89 | -1.00 |
| [Factuality](Factuality.CurrentStepPrefixAPostRankWD1e2.json) | Step | 93.19 | 92.18 | -1.01 | 87.34 | 87.00 | -0.34 |
| [Factuality](Factuality.CurrentStepPrefixAPostRankWD1e2.json) | Prefix | 95.04 | 94.31 | -0.73 | 72.66 | 72.74 | +0.08 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Current-step heads rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.CurrentStepPrefixAPostRankWD1e2.json) | 2897 | 16151 | 57.86 | 58.23 | +0.37 |
| [Logic](Logic.CurrentStepPrefixAPostRankWD1e2.json) | 286 | 865 | 44.16 | 55.13 | +10.97 |
| [Factuality](Factuality.CurrentStepPrefixAPostRankWD1e2.json) | 157 | 1515 | 61.61 | 60.81 | -0.79 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
