# Directional evidence lag

Do persistence and recovery need different response times? On each retained step, move the stored probability z toward inherited risk k = (p - q)/(1 - q) by gain g. Start from zero. Report u + (1-u) z after this update. u equals q unless specified. Store z or the reported probability for the next step.

| Configuration | Rising gain | Falling gain | Storage and adjustment |
|---|---|---|---|
| WD | | | Frozen current-step filter |
| Hold | 1 | .15 | z |
| Erase | .15 | 1 | z |
| CarryPulse | 1 | .15 | reported |
| ResetPulse | .15 | 1 | reported |
| Balanced | .4 | .4 | reported |
| Boundary | .15 | .15 | reported, add .85 times absolute gap between k and prior z to gain |
| Silent | .15 | .15 | reported, add .85 times min(1,4q) to gain |
| Joint | .15 | .15 | Boundary plus half asinh(8 times prior z times (1 - .5 rho)) added to Step logit |

| Training parameter | Setting |
|---|---|
| Fit | Frozen WD 0.01 per domain, seed 43, no refit |
| History | Ordered retained_original_step_ids only |
| Evaluation | Reused VAL only, labels for metrics only, no TEST or replay. Compare Step and Prefix overall and pre/post against WD. |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Hold | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Erase | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| CarryPulse | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| ResetPulse | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Balanced | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Boundary | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Silent | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Joint | 94.370 | 89.328 | 84.086 | 81.243 | 93.624 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Hold | 86.668 | 89.142 | 74.799 | 69.369 | 92.541 |
| Erase | 86.825 | 88.197 | 74.436 | 68.659 | 91.732 |
| CarryPulse | 86.790 | 89.292 | 75.528 | 68.963 | 92.574 |
| ResetPulse | 87.017 | 88.841 | 74.687 | 68.485 | 92.775 |
| Balanced | 86.999 | 89.108 | 75.185 | 68.977 | 92.784 |
| Boundary | 87.035 | 89.081 | 75.373 | 68.675 | 92.826 |
| Silent | 86.934 | 88.996 | 75.225 | 68.817 | 92.809 |
| Joint | 87.073 | 89.049 | 75.626 | 68.133 | 92.839 |
