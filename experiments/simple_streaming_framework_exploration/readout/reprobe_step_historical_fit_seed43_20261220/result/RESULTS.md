# Qwen Step extraction ablations

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.622 | 88.875 | 87.084 | 89.194 |
| E1 | 92.054 | 88.614 | 87.796 | 89.488 |
| E2 | 91.975 | 89.264 | 87.673 | 89.637 |
| E3 | 90.819 | 89.375 | 87.998 | 89.397 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 93.930 | 89.485 | 84.612 | 89.342 |
| E1 | 94.070 | 89.276 | 85.350 | 89.565 |
| E2 | 93.983 | 89.064 | 84.906 | 89.318 |
| E3 | 93.649 | 90.049 | 85.674 | 89.791 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 4 | 1 | 2 |
| E1 | 2 | 1 | 1 |
| E2 | 2 | 2 | 2 |
| E3 | 2 | 2 | 1 |

## E3 replication check

Reference is the archived ReProbe Step selection (2026-12-15). Same training implementation does not guarantee bitwise reproducibility across GPUs.

| Domain | Layer | Reference epoch | Current epoch | Reference TEST (%) | Current TEST (%) | Delta (pp) | Identical native VAL file |
|---|---:|---:|---:|---:|---:|---:|---|
| Logic | 47 | 2 | 2 | 91.5635 | 90.8187 | -0.7448 | False |
| Factuality | 48 | 1 | 2 | 88.9441 | 89.3751 | +0.4310 | False |
| Science | 49 | 2 | 1 | 88.6756 | 87.9977 | -0.6779 | False |
