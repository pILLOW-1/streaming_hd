# Qwen Step conditional evidence ratio

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| CDR |  | 87.333 |  | 87.333 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| CDR |  | 86.703 |  | 86.703 |

## TEST Step AUROC change (pp)

Same-layer controls from [the incremental experiment](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md). Single training seed.

| CDR minus reference | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 |  | -1.757 |  | -1.757 |
| E2 |  | -0.964 |  | -0.964 |
| E3 |  | +0.218 |  | +0.218 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| CDR |  | 5 |  |
