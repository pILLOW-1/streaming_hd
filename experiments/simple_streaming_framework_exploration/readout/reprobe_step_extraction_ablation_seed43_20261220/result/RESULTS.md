# Qwen Step extraction ablations

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.602 | 88.862 |  | 90.232 |
| E1 | 91.989 | 88.562 |  | 90.276 |
| E2 | 91.436 | 88.721 |  | 90.078 |
| E3 | 90.324 | 89.231 |  | 89.778 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 94.024 | 89.443 |  | 91.733 |
| E1 | 93.997 | 89.238 |  | 91.617 |
| E2 | 93.520 | 89.012 |  | 91.266 |
| E3 | 93.511 | 90.060 |  | 91.785 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 4 | 1 |  |
| E1 | 2 | 1 |  |
| E2 | 4 | 1 |  |
| E3 | 1 | 1 |  |
