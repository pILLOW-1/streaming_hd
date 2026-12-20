# Qwen Step extraction ablations

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.602 | 88.862 | 87.001 | 89.155 |
| E1 | 91.989 | 88.562 | 87.787 | 89.446 |
| E2 | 91.436 | 88.721 | 87.503 | 89.220 |
| E3 | 90.324 | 89.231 | 88.123 | 89.226 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 94.024 | 89.443 | 84.541 | 89.336 |
| E1 | 93.997 | 89.238 | 85.336 | 89.524 |
| E2 | 93.520 | 89.012 | 84.724 | 89.086 |
| E3 | 93.511 | 90.060 | 85.604 | 89.725 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 4 | 1 | 2 |
| E1 | 2 | 1 | 1 |
| E2 | 4 | 1 | 2 |
| E3 | 1 | 1 | 1 |
