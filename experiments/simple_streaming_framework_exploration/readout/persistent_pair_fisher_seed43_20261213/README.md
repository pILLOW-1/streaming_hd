# Persistent pair Fisher

Fit a correction to the frozen log odds by contrasting persistent positives with two distinct sets of recovered negatives. Use a common label-free score path for all positions at inference. No state oracle is used at inference.

| Arm | Training contrast |
|---|---|
| WD | Frozen reference |
| Residual | Fixed slow filter with instantaneous correction |
| Stable | Persistence versus continued recovery |
| Repair | Persistence versus immediate repair |
| Both | Persistence versus all recovered |
| Mild | Both at 35 percent strength |
| Joint | Both plus all Step positives versus negatives |
| StepOnly | Step adjustment with Residual Prefix |
| Full | All Prefix positives versus negatives |

| Training parameter | Setting |
|---|---|
| Fit | Per-domain WD 0.01 seed 43 TRAIN five-fold out-of-fold predictions. Fit residual Fisher directions by pooled class covariance plus ridge .5 I. Subtract within-class covariance with reference log odds from the class-mean difference before solving. No model sharing |
| History | Ordered retained_original_step_ids only |
| Evaluation | Reused VAL only, labels for metrics only, no TEST or replay. Compare Step and Prefix overall and pre/post against WD. |
| Status | 3 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| Residual | 94.423 | 90.108 | 84.354 |  |  |
| Stable | 94.423 | 90.108 | 84.354 |  |  |
| Repair | 94.423 | 90.108 | 84.354 |  |  |
| Both | 94.423 | 90.108 | 84.354 |  |  |
| Mild | 94.423 | 90.108 | 84.354 |  |  |
| Joint | 94.192 | 90.033 | 84.129 |  |  |
| StepOnly | 94.192 | 90.033 | 84.129 |  |  |
| Full | 94.423 | 90.108 | 84.354 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| Residual | 87.017 | 89.046 | 74.932 |  |  |
| Stable | 86.472 | 87.909 | 75.284 |  |  |
| Repair | 84.115 | 88.372 | 62.149 |  |  |
| Both | 86.407 | 88.497 | 74.362 |  |  |
| Mild | 87.052 | 89.073 | 75.148 |  |  |
| Joint | 86.457 | 88.510 | 74.362 |  |  |
| StepOnly | 87.017 | 89.038 | 74.933 |  |  |
| Full | 86.260 | 89.089 | 75.182 |  |  |
