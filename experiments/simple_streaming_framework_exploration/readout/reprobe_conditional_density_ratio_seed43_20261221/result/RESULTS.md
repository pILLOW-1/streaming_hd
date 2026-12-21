# Qwen Step conditional evidence ratio

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| CDR | 90.249 | 87.333 | 86.893 | 88.159 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| CDR | 91.443 | 86.703 | 84.080 | 87.409 |

## TEST Step AUROC change (pp)

Same-layer controls from [the incremental experiment](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md). Single training seed.

| CDR minus reference | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | -1.677 | -1.757 | -1.105 | -1.513 |
| E2 | +2.271 | -0.964 | -0.179 | +0.376 |
| E3 | +0.916 | +0.218 | +0.155 | +0.430 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| CDR | 5 | 5 | 3 |
