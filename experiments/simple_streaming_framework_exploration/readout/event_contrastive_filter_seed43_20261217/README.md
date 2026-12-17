# Event-contrastive error-state filter

Can discrimination of correction and re-entry across trajectories improve post-error Prefix ranking? E0 uses the [accepted WD control](../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md).

| Configuration | Projection per event | Correction SupCon | Re-entry SupCon |
|---|---|---|---|
| E1 | 64 | No | No |
| E2 | 64 | Yes | No |
| E3 | 64 | No | Yes |
| E4 | 64 | Yes | Yes |

| Training parameter | Setting |
|---|---|
| Model | Qwen3.8-27B, separate domain fits, seed43 split |
| Layers | Logic 48, Fact 47, Science 47. Within-step exponential pooling (3). |
| History | Ordered retained_original_step_ids only, original generator context. Labels only for training targets, pair membership and evaluation. |
| Main objective | Joint Step and Prefix marginal BCE, stopped Step in recurrence. Train all heads from scratch. |
| Pair targets | Step-negative only. Previously unresolved predicts correction. Previously recovered predicts re-entry. |
| SupCon | Other trajectories within risk set. Require same and different labels. Mean over eligible anchors per head. Unit vectors, temperature 0.1, coefficient 0.1 per head. Empty terms skipped. |
| Optimizer | Adam, lr 0.001, weight decay 0.01, initialization and shuffle seed 42 |
| Batch | Complete shuffled trajectories through 256 positions with overflow |
| Selection | Up to 100 epochs, patience 10. VAL mean AUROC, AP, lower BCE independently for each arm. |
| Evaluation | One frozen TEST per fit. Saved prediction checks, no model replay by user instruction. Anchor counts at selected epoch list eligible rows, valid anchors and valid positive-class anchors. |

Status: 12/12 domain configurations verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 91.404 | 90.126 | 87.380 |
| E1 | 91.596 | 90.235 | 87.380 |
| E2 | 91.596 | 89.868 | 87.380 |
| E3 | 91.596 | 90.126 | 86.556 |
| E4 | 91.596 | 90.126 | 86.556 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 93.960 | 93.191 | 91.604 |
| E1 | 93.939 | 93.181 | 91.604 |
| E2 | 93.939 | 92.834 | 91.604 |
| E3 | 93.939 | 93.191 | 90.325 |
| E4 | 93.939 | 93.191 | 90.325 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 85.690 | 87.344 | 86.201 |
| E1 | 86.357 | 87.560 | 86.201 |
| E2 | 86.357 | 87.176 | 86.201 |
| E3 | 86.357 | 87.344 | 85.503 |
| E4 | 86.357 | 87.344 | 85.503 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 86.191 | 90.588 | 77.535 |
| E1 | 86.533 | 90.415 | 77.584 |
| E2 | 86.356 | 90.400 | 77.971 |
| E3 | 86.532 | 90.300 | 77.505 |
| E4 | 86.386 | 90.282 | 77.551 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 94.999 | 95.045 | 94.652 |
| E1 | 95.334 | 95.249 | 96.286 |
| E2 | 95.180 | 95.518 | 96.690 |
| E3 | 95.333 | 95.433 | 95.963 |
| E4 | 95.209 | 95.446 | 96.100 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 (WD) | 53.890 | 72.663 | 64.852 |
| E1 | 54.257 | 70.971 | 63.728 |
| E2 | 53.993 | 69.817 | 64.102 |
| E3 | 54.250 | 69.656 | 63.830 |
| E4 | 54.025 | 69.514 | 63.809 |
