# Keep conditional recovery estimates inside their risk set

A proposal learned on previously affected examples estimates the active share among them. Applying that share to an entire prefix may create unresolved probability even when no error has occurred. Multiply the proposal by the prior history mass before each state update. The WD history mass is one minus the product of earlier no-new-error probabilities.

| Arm | Proposal and write fraction |
|---|---|
| WD | Original per-domain reference |
| Half | WD conditional carry, constant half |
| Relative | WD carry, absolute change of active share within the history mass |
| Inertia | WD carry, quarter plus half the relative change |
| Open | Unrestricted learned proposal and gate from the selective-write screen |
| Mean | Proposal times TRAIN mean prior over Step-negative positions |
| Bound | Proposal times each position's WD history mass |
| BoundConstant | Bound with mean TRAIN gate |
| BoundFast | Bound with complete replacement |
| Blend | Half Bound and half WD carry, learned gate |
| JointBound | Bound with separate history-matched Step readout and final probability floor |
| Hazard | Proposal times estimated cumulative first-error risk |
| Conservative | Proposal times smaller of WD and estimated history mass |

| Parameter | Value |
|---|---|
| Detector | Qwen WD 0.01, one frozen checkpoint per domain. Original generator features. Ordered retained steps, labels for objectives and evaluation only |
| Learning | Split43 TRAIN five-fold out-of-fold scores. Same event and matched Step fits as selective writing, 16384 pairs per history group, seed4317, ridge 300. Gate and proposal logistic ridge 20, intercept 0.001 |
| Hazard | Earlier clean histories, target current Prefix, offset Step logit, logistic residual penalty 30. Inference integrates predicted hazards only |
| State | WD Step plus its complement times the mixture of previous revised state and current proposal. Zero initial state. JointBound floor applied after recurrence |
| Evaluation | VAL only. Prioritize overall Step and Prefix, inspect pre/post changes. Math and Multi-hop fixed arms only while TRAIN OOF inaccessible. No TEST inference |
| Status | 5 domains with fixed controls, trained rows only where TRAIN available. VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Half | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Relative | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Inertia | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Open | 94.423 | 90.108 | 84.354 |  |  |
| Mean | 94.423 | 90.108 | 84.354 |  |  |
| Bound | 94.423 | 90.108 | 84.354 |  |  |
| BoundConstant | 94.423 | 90.108 | 84.354 |  |  |
| BoundFast | 94.423 | 90.108 | 84.354 |  |  |
| Blend | 94.423 | 90.108 | 84.354 |  |  |
| JointBound | 94.277 | 90.097 | 84.195 |  |  |
| Hazard | 94.423 | 90.108 | 84.354 |  |  |
| Conservative | 94.423 | 90.108 | 84.354 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Half | 86.971 | 89.065 | 74.989 | 69.023 | 92.744 |
| Relative | 86.930 | 89.141 | 76.235 | 67.262 | 92.717 |
| Inertia | 86.993 | 89.132 | 75.399 | 68.795 | 92.822 |
| Open | 83.479 | 88.946 | 74.878 |  |  |
| Mean | 84.409 | 88.368 | 74.423 |  |  |
| Bound | 86.440 | 89.176 | 75.124 |  |  |
| BoundConstant | 86.617 | 89.163 | 75.124 |  |  |
| BoundFast | 86.516 | 89.281 | 74.370 |  |  |
| Blend | 86.654 | 89.299 | 75.961 |  |  |
| JointBound | 86.443 | 89.180 | 75.124 |  |  |
| Hazard | 86.195 | 89.264 | 75.241 |  |  |
| Conservative | 86.396 | 89.260 | 75.118 |  |  |
