# Gated delta with transition supervision

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (gated delta with transition supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 85.70 | 91.60 |  | 90.13 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (gated delta with transition supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 75.67 | 86.74 |  | 90.73 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Three current-step heads q,g,v. rho=g*(1-v), eta=g*v. The gate receives direct transition supervision. [Control results](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md)

## Change from the current-step filter

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | GatedDeltaAuxWD1e2 Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.GatedDeltaAuxWD1e2.json) | 46 / 1 | -1.68 | -1.87 | 64.85 | 61.34 | -3.51 |
| [Logic](Logic.GatedDeltaAuxWD1e2.json) | 48 / 9 | +0.19 | +0.54 | 53.89 | 55.76 | +1.87 |
| [Factuality](Factuality.GatedDeltaAuxWD1e2.json) | 47 / 8 | 0.00 | +0.14 | 72.66 | 72.38 | -0.28 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Gated delta rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.GatedDeltaAuxWD1e2.json) | 2897 | 16151 | 57.86 | 58.54 | +0.68 |
| [Logic](Logic.GatedDeltaAuxWD1e2.json) | 286 | 865 | 44.16 | 47.42 | +3.26 |
| [Factuality](Factuality.GatedDeltaAuxWD1e2.json) | 157 | 1515 | 61.61 | 59.95 | -1.66 |

Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.
