# Qwen Step extraction ablations

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.622 | 88.875 |  | 90.248 |
| E1 | 92.054 | 88.614 |  | 90.334 |
| E2 | 91.975 | 89.264 |  | 90.619 |
| E3 | 90.819 | 89.375 |  | 90.097 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 93.930 | 89.485 |  | 91.707 |
| E1 | 94.070 | 89.276 |  | 91.673 |
| E2 | 93.983 | 89.064 |  | 91.523 |
| E3 | 93.649 | 90.049 |  | 91.849 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 4 | 1 |  |
| E1 | 2 | 1 |  |
| E2 | 2 | 2 |  |
| E3 | 2 | 2 |  |

## E3 replication check

Reference is the archived ReProbe Step selection (2026-12-15). Same training implementation does not guarantee bitwise reproducibility across GPUs.

| Domain | Layer | Reference epoch | Current epoch | Reference TEST (%) | Current TEST (%) | Delta (pp) | Identical native VAL file |
|---|---:|---:|---:|---:|---:|---:|---|
| Logic | 47 | 2 | 2 | 91.5635 | 90.8187 | -0.7448 | False |
| Factuality | 48 | 1 | 2 | 88.9441 | 89.3751 | +0.4310 | False |
