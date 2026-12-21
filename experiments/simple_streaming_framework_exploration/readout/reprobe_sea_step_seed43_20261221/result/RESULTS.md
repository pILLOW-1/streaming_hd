# Qwen Step selective token interaction

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SEA | 91.426 | 88.422 | 87.961 | 89.270 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SEA | 93.798 | 89.581 | 85.702 | 89.694 |

## TEST Step AUROC change (pp)

Same-layer controls from [the standalone ReProbe control (E0)](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md). Single training seed.

| SEA minus reference | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| [Main-table ReProbe](../../reprobe_step_seed43_20261215/result/) | -0.137 | -0.522 | -0.715 | -0.458 |
| E0 | -0.500 | -0.668 | -0.037 | -0.402 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| SEA | 2 | 1 | 1 |
