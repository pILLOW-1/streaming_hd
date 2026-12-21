# Qwen Step conditional evidence ratio

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| CDR | 90.249 | 87.333 |  | 88.791 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| CDR | 91.443 | 86.703 |  | 89.073 |

## TEST Step AUROC change (pp)

Same-layer controls from [the incremental experiment](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md). Single training seed.

| CDR minus reference | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | -1.677 | -1.757 |  | -1.717 |
| E2 | +2.271 | -0.964 |  | +0.653 |
| E3 | +0.916 | +0.218 |  | +0.567 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| CDR | 5 | 5 |  |
