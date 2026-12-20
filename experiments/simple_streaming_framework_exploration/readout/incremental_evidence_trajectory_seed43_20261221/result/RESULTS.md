# Qwen Step incremental evidence

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 85.776 | 87.417 | 82.579 | 85.257 |
| E2 | 90.073 | 87.550 | 84.165 | 87.263 |
| E3 | 89.800 | 88.188 | 84.383 | 87.457 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 | 88.833 | 87.562 | 79.434 | 85.276 |
| E2 | 91.148 | 88.462 | 81.587 | 87.066 |
| E3 | 91.871 | 87.898 | 81.747 | 87.172 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 | 19 | 10 | 8 |
| E2 | 10 | 14 | 8 |
| E3 | 9 | 15 | 8 |
