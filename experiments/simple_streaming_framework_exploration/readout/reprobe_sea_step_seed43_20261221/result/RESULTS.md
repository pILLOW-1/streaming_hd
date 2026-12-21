# Qwen Step selective token interaction

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SEA |  | 88.422 |  | 88.422 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| SEA |  | 89.581 |  | 89.581 |

## TEST Step AUROC change (pp)

Same-layer controls from [the standalone ReProbe control (E0)](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md). Single training seed.

| SEA minus reference | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | -0.668 |  | -0.668 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| SEA |  | 1 |  |
