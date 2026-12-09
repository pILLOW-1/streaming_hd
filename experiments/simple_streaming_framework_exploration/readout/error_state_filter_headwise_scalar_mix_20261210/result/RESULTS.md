# Head-specific 64-layer scalar mixtures

3 of 3 requested domains independently verified.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (head-specific 64-layer scalar mix; stop-gradient; trajectory batch) |  | 87.24 | 92.26 |  | 89.41 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (head-specific 64-layer scalar mix; stop-gradient; trajectory batch) |  | 77.28 | 86.34 |  | 89.76 |

Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both arms use Adam weight decay 0.0001. Each fusion head learns a separate convex mixture of all 64 TRAIN-standardized layers. The control selects one unstandardized layer on VAL. [Control results](../../error_state_filter_simple_events_seed43_20261208/result/RESULTS.md)

## Change from the current-step control

Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.

| Domain | Selected epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Fusion Prefix A_post | Δ Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| [Science](Science.HeadwiseScalarMix.json) | 5 | -0.06 | +0.24 | 64.55 | 64.15 | -0.40 |
| [Logic](Logic.HeadwiseScalarMix.json) | 11 | +1.95 | +0.39 | 53.94 | 54.53 | +0.58 |
| [Factuality](Factuality.HeadwiseScalarMix.json) | 8 | -0.70 | -0.84 | 72.74 | 70.54 | -2.20 |

## VAL correction AUROC from the selected checkpoint

The correction score is rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.

| Domain | Corrections | Continuations | Control rho AUROC | Fusion rho AUROC | Δ rho AUROC |
|---|---:|---:|---:|---:|---:|
| [Science](Science.HeadwiseScalarMix.json) | 2897 | 16151 | 57.88 | 50.67 | -7.22 |
| [Logic](Logic.HeadwiseScalarMix.json) | 286 | 865 | 47.36 | 45.60 | -1.77 |
| [Factuality](Factuality.HeadwiseScalarMix.json) | 157 | 1515 | 62.56 | 60.97 | -1.59 |

Each domain fits one joint 64-layer model and selects its epoch by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.

## Learned layer weights

Highest-weight layer and its weight for each head. All 64 weights for each head are in the linked domain acceptance file.

| Domain | Step | Correction | Re-entry |
|---|---:|---:|---:|
| Science | L48 (0.02043) | L44 (0.01715) | L1 (0.01629) |
| Factuality | L48 (0.01867) | L40 (0.01667) | L38 (0.01726) |
| Logic | L48 (0.01981) | L2 (0.01713) | L35 (0.01610) |
