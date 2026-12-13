# When does transition evidence warrant another update?

Repeated high event scores may describe the same evidence. Compare rising and falling transition logits with a constant half-rate control. The two complementary rate multipliers sum to one pointwise. Their realized state trajectories may differ in total turnover.

| Arm | Correction and re-entry rate multipliers |
|---|---|
| WD | Original filter |
| Half | 0.5 on both |
| Rise | Sigmoid of each event logit increase since the previous retained step |
| Fall | Complement of Rise |
| Repair | Rise only on correction, half on re-entry |
| Return | Half on correction, Rise only on re-entry |
| Edge | Twice the absolute deviation of Rise from half |
| Conflict | Twice own Rise times opposite Fall, capped at one. Half when previous event pair unavailable |

| Parameter | Value |
|---|---|
| Training | None. Qwen split43, one fixed WD 0.01 detector per domain. Step unchanged |
| Inputs | Retained original steps only. Original generator text. Labels only for metrics |
| Reconstruction | Recover re-entry using WD balance only where previous recovered mass times one minus Step is at least 0.001. Else anchor state at WD. Missing lag defaults to half. Require WD reconstruction max error below 0.001 |
| Evaluation | VAL only. Compare overall Prefix and post against WD and Half. No TEST |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Half | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Rise | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Fall | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Repair | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Return | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Edge | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Conflict | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Half | 86.901 | 89.114 | 74.903 | 69.128 | 92.736 |
| Rise | 86.353 | 88.919 | 73.594 | 68.048 | 92.591 |
| Fall | 86.813 | 89.257 | 74.291 | 68.103 | 92.645 |
| Repair | 86.658 | 88.861 | 74.327 | 68.351 | 92.684 |
| Return | 86.648 | 89.151 | 74.203 | 68.594 | 92.662 |
| Edge | 86.136 | 88.849 | 73.360 | 67.764 | 92.538 |
| Conflict | 84.897 | 88.792 | 71.982 | 66.554 | 92.313 |
