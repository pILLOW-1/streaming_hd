# Qwen Step incremental evidence

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 89.091 |  | 89.091 |
| E1 |  | 83.783 |  | 83.783 |
| E2 |  | 88.298 |  | 88.298 |
| E3 |  | 87.116 |  | 87.116 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | 90.057 |  | 90.057 |
| E1 |  | 85.147 |  | 85.147 |
| E2 |  | 88.014 |  | 88.014 |
| E3 |  | 86.795 |  | 86.795 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 |  | 1 |  |
| E1 |  | 2 |  |
| E2 |  | 5 |  |
| E3 |  | 2 |  |

## E0 replication check

Reference is the archived ReProbe Step selection (2026-12-15). Same training implementation does not guarantee bitwise reproducibility across GPUs.

| Domain | Layer | Reference epoch | Current epoch | Reference TEST (%) | Current TEST (%) | Delta (pp) | Identical native VAL file |
|---|---:|---:|---:|---:|---:|---:|---|
| Factuality | 48 | 1 | 1 | 88.9441 | 89.0908 | +0.1467 | False |
