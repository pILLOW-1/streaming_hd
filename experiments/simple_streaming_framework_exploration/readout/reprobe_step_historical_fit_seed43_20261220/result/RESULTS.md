# Qwen Step extraction ablations

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 88.875 |  | 88.875 |
| E1 |  | 88.614 |  | 88.614 |
| E2 |  | 89.264 |  | 89.264 |
| E3 |  | 89.375 |  | 89.375 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 89.485 |  | 89.485 |
| E1 |  | 89.276 |  | 89.276 |
| E2 |  | 89.064 |  | 89.064 |
| E3 |  | 90.049 |  | 90.049 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 |  | 1 |  |
| E1 |  | 1 |  |
| E2 |  | 2 |  |
| E3 |  | 2 |  |

## E3 replication check

Reference is the archived ReProbe Step selection (2026-12-15). Same training implementation does not guarantee bitwise reproducibility across GPUs.

| Domain | Layer | Reference epoch | Current epoch | Reference TEST (%) | Current TEST (%) | Delta (pp) | Identical native VAL file |
|---|---:|---:|---:|---:|---:|---:|---|
| Factuality | 48 | 1 | 2 | 88.9441 | 89.3751 | +0.4310 | False |
