# Qwen Step contextual token LSE

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LSE | 91.656 | 89.268 | 88.757 | 89.894 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LSE | 94.318 | 89.897 | 85.747 | 89.987 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| LSE | 2 | 1 | 2 |

## Learned temperatures

- Logic 1.009204
- Factuality 1.007858
- Science 1.051093

## Matched training controls

Saved E0 from [the historical-training rerun](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md) uses the same layers, seeds, optimizer and schedule. The archived column is the original layer search. Hardware and numerical differences can affect checkpoint selection. Single run per domain.

| Domain | Archived ReProbe | E0 rerun | LSE | vs E0 (pp) |
|---|---:|---:|---:|---:|
| Logic | 91.563 | 91.927 | 91.656 | -0.270 |
| Factuality | 88.944 | 89.091 | 89.268 | +0.177 |
| Science | 88.676 | 87.998 | 88.757 | +0.760 |
