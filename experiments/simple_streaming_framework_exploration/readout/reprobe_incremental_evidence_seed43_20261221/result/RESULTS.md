# Qwen Step incremental evidence

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.927 | 89.091 | 87.998 | 89.672 |
| E1 | 87.932 | 83.783 | 81.336 | 84.350 |
| E2 | 87.978 | 88.298 | 87.071 | 87.783 |
| E3 | 89.333 | 87.116 | 86.738 | 87.729 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 93.693 | 90.057 | 85.674 | 89.808 |
| E1 | 87.940 | 85.147 | 78.209 | 83.766 |
| E2 | 90.416 | 88.014 | 84.449 | 87.626 |
| E3 | 92.087 | 86.795 | 83.543 | 87.475 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 2 | 1 | 1 |
| E1 | 5 | 2 | 5 |
| E2 | 5 | 5 | 2 |
| E3 | 1 | 2 | 3 |

## E0 replication check

Reference is the archived ReProbe Step selection (2026-12-15). Same training implementation does not guarantee bitwise reproducibility across GPUs.

| Domain | Layer | Reference epoch | Current epoch | Reference TEST (%) | Current TEST (%) | Delta (pp) | Identical native VAL file |
|---|---:|---:|---:|---:|---:|---:|---|
| Logic | 47 | 2 | 2 | 91.5635 | 91.9268 | +0.3633 | False |
| Factuality | 48 | 1 | 1 | 88.9441 | 89.0908 | +0.1467 | False |
| Science | 49 | 2 | 1 | 88.6756 | 87.9977 | -0.6779 | False |
