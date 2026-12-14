# Qwen Science VAL · Selective updates

Frozen Step and original WD rates. The two learned multipliers only use retained current and preceding steps. Mean calibration is on the TRAIN holdout, so realized VAL rates can differ. Re-entry reconstructed from saved WD outputs, set to zero at negligible recovered mass. No TEST.

## Step AUROC (%)

| Arm | Science |
|---|---:|
| WD | 84.354 |
| fixed0.05 | 84.354 |
| fixed0.1 | 84.354 |
| risk | 84.354 |
| risk_05 | 84.354 |
| risk_rho | 84.354 |
| risk_eta | 84.354 |
| all | 84.354 |
| all_05 | 84.354 |
| all_rho | 84.354 |
| all_eta | 84.354 |

## Prefix AUROC (%)

| Arm | Science |
|---|---:|
| WD | 74.049 |
| fixed0.05 | 76.401 |
| fixed0.1 | 76.100 |
| risk | 75.687 |
| risk_05 | 76.485 |
| risk_rho | 76.010 |
| risk_eta | 76.312 |
| all | 75.709 |
| all_05 | 75.736 |
| all_rho | 75.317 |
| all_eta | 75.814 |

## Prefix pre AUROC (%)

| Arm | Science |
|---|---:|
| WD | 92.533 |
| fixed0.05 | 95.244 |
| fixed0.1 | 94.653 |
| risk | 94.270 |
| risk_05 | 94.632 |
| risk_rho | 94.786 |
| risk_eta | 94.934 |
| all | 94.315 |
| all_05 | 94.913 |
| all_rho | 93.960 |
| all_eta | 95.512 |

## Prefix post AUROC (%)

| Arm | Science |
|---|---:|
| WD | 64.279 |
| fixed0.05 | 66.442 |
| fixed0.1 | 66.294 |
| risk | 65.864 |
| risk_05 | 66.894 |
| risk_rho | 66.086 |
| risk_eta | 66.469 |
| all | 65.875 |
| all_05 | 65.600 |
| all_rho | 65.463 |
| all_eta | 65.402 |

## Correction AUROC (%)

| Arm | Science |
|---|---:|
| WD | 57.853 |
| fixed0.05 | 57.853 |
| fixed0.1 | 57.853 |
| risk | 59.880 |
| risk_05 | 59.933 |
| risk_rho | 59.933 |
| risk_eta | 57.853 |
| all | 59.375 |
| all_05 | 59.360 |
| all_rho | 59.360 |
| all_eta | 57.853 |

## Re-entry AUROC (%)

| Arm | Science |
|---|---:|
| WD | 57.882 |
| fixed0.05 | 57.882 |
| fixed0.1 | 57.882 |
| risk | 68.352 |
| risk_05 | 68.818 |
| risk_rho | 57.882 |
| risk_eta | 68.818 |
| all | 60.833 |
| all_05 | 60.834 |
| all_rho | 57.882 |
| all_eta | 60.834 |

## Threshold diagnostics

Eligible positions have a prior unresolved or recovered state and no new Step error. Stable flips count threshold crossings in either direction. Event hits require a crossing in the correct direction. Threshold 0.5.

| Arm | Stable flips (%) | Event hits (%) | Stable mean absolute change |
|---|---:|---:|---:|
| WD | 15.73 | 7.55 | 0.0921 |
| fixed0.05 | 1.25 | 0.81 | 0.0091 |
| fixed0.1 | 2.52 | 1.83 | 0.0123 |
| risk | 3.68 | 2.14 | 0.0244 |
| risk_05 | 2.06 | 1.08 | 0.0124 |
| risk_rho | 2.13 | 1.29 | 0.0114 |
| risk_eta | 1.50 | 0.42 | 0.0107 |
| all | 3.14 | 2.16 | 0.0146 |
| all_05 | 1.91 | 0.93 | 0.0121 |
| all_rho | 2.28 | 1.18 | 0.0122 |
| all_eta | 1.42 | 0.54 | 0.0097 |

## Offline mean-rate control

Unlabeled VAL means are diagnostic only. Columns show Prefix AUROC (%).

| Scale | Overall | Pre | Post |
|---|---:|---:|---:|
| 1.0 | 68.821 | 95.911 | 54.502 |
| 0.05 | 71.803 | 95.642 | 59.203 |
| 0.1 | 71.576 | 95.690 | 58.829 |

## Interpretation

Holding prior total error mass fixed, the coefficient on the previous unresolved probability is (1 − q)(1 − ρ − η). It was negative at 30,681 of 31,103 eligible steps. Dividing both rates by max(1, ρ + η) gave 74.57 overall, 92.89 pre and 64.88 post. A negative coefficient describes sensitivity, not an observed state flip.

The risk-calibrated gates improved over WD by 2.44 pp overall and 2.62 pp post. A uniform multiplier of 0.05 achieved most of this gain. Correctly directed threshold crossings dropped from 391 to 56 of 5,182 true changes. Better ranking alone does not establish timely tracking. All comparisons are exploratory.
