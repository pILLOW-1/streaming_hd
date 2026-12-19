# Frozen ReProbe with two linear transition heads

Test whether correction and re-entry can be learned on a stable ReProbe representation while preserving the baseline Step scores.

| Configuration | Step | Event input |
|---|---|---|
| RPStage2 | Frozen ReProbe, archived VAL and TEST scores | Frozen 512-dimensional masked mean |

| Parameter | Value |
|---|---|
| Model | Qwen, one independent detector per domain |
| ReProbe layer / epoch | Logic 47 / 2, Fact 48 / 1, Science 49 / 2 |
| Split and initialization seeds | 43 and 42 |
| Optimizer | Adam, LR 0.001, weight decay 0.01 |
| Batch | Complete shuffled trajectories to at least 256 positions |
| Loss | Prefix BCE only, 1,026 trainable parameters |
| Selection | Prefix VAL AUROC, AP, lower BCE. Patience 10, maximum 100 epochs. |

Only ordered retained_original_step_ids contribute on all splits. Original generator context and step IDs are preserved. Labels serve only as targets and evaluation strata. One frozen TEST per domain, no additional model replay per user instruction. VAL and TEST reuse the saved Step predictions, extracting the encoder features once for the new heads.

Status: 3/3 verified. Archived WD serves as reference.

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| ReProbe + frozen WD events | 91.563 | 88.944 | 88.676 |
| RPStage2 | 91.563 | 88.944 | 88.676 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| ReProbe + frozen WD events | 86.042 | 89.225 | 78.313 |
| RPStage2 | 86.059 | 88.689 | 77.529 |
