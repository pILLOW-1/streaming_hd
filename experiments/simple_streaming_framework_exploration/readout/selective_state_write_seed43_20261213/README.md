# History-matched Step readout and selective state writing

Estimate how much evidence for a new mistake survives comparison among steps with the same error history. Train a separate gate to distinguish state changes from persistence. Reuse one fixed detector per domain. This is a score-level adaptation of WD, using its frozen outputs as causal summaries. The revised state never feeds the frozen detector.

| Arm | Step | Prefix |
|---|---|---|
| WD | Original | Original |
| Discount | Subtract half asinh of eight times overlap of previous p and conditional carry | Recompose |
| Change | Original | Write conditional carry with absolute change from previous p |
| BothFixed | Discount | Change |
| Matched | Matched ranking residual | Recompose |
| Constant | Original | Mean TRAIN gate applied to conditional carry |
| Switch | Original | Learned gate applied to conditional carry |
| Joint | Matched | Switch |
| Reverse | Original | Complementary gate applied to conditional carry |
| Fresh | Original | Learned gate with learned proposal |
| JointFresh | Matched | Fresh |

| Parameter | Value |
|---|---|
| Source | Independent Qwen WD 0.01, split43. Frozen scores only. Original generator text. Ordered retained IDs. Targets only in training objectives and evaluation |
| Input | Step, Prefix, correction outputs, conditional carry, causal lags, prior peak and interactions. Scale on TRAIN and clip to five |
| Step | Five-fold TRAIN OOF, seed4317, 16384 pairs per history group, pair logistic residual, L2 penalty 300, half strength |
| Update | TRAIN OOF without new error and with earlier positive Prefix. Gate target is Prefix change. Proposal target is current Prefix. Logistic ridge penalty 20, intercept 0.001 |
| State | Revised Step plus its complement times the mixture of previous revised state and proposal. Zero initial state |
| Selection | VAL Step and Prefix overall with Prefix priority, inspect pre/post and flips. No TEST. Math and Multi-hop fixed controls only until TRAIN OOF is accessible |
| Status | 5 domains with fixed controls, trained rows only where TRAIN available. VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Discount | 93.879 | 89.510 | 83.422 | 79.695 | 92.610 |
| Change | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| BothFixed | 93.879 | 89.510 | 83.422 | 79.695 | 92.610 |
| Matched | 94.277 | 90.097 | 84.195 |  |  |
| Constant | 94.423 | 90.108 | 84.354 |  |  |
| Switch | 94.423 | 90.108 | 84.354 |  |  |
| Joint | 94.277 | 90.097 | 84.195 |  |  |
| Reverse | 94.423 | 90.108 | 84.354 |  |  |
| Fresh | 94.423 | 90.108 | 84.354 |  |  |
| JointFresh | 94.277 | 90.097 | 84.195 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Discount | 86.664 | 88.842 | 73.801 | 68.625 | 92.429 |
| Change | 86.498 | 89.148 | 76.181 | 67.169 | 92.707 |
| BothFixed | 86.419 | 89.120 | 75.771 | 68.498 | 92.532 |
| Matched | 86.675 | 88.851 | 74.001 |  |  |
| Constant | 86.966 | 89.285 | 75.894 |  |  |
| Switch | 86.812 | 89.254 | 75.797 |  |  |
| Joint | 86.844 | 89.225 | 75.759 |  |  |
| Reverse | 86.814 | 88.936 | 74.433 |  |  |
| Fresh | 83.479 | 88.946 | 74.878 |  |  |
| JointFresh | 83.238 | 88.985 | 74.870 |  |  |
