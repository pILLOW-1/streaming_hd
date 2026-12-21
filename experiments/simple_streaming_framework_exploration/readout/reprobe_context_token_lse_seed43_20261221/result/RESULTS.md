# Qwen Step contextual token LSE

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LSE |  | 89.268 |  | 89.268 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| LSE |  | 89.897 |  | 89.897 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| LSE |  | 1 |  |

## Learned temperatures

- Factuality 1.007858

## Matched training controls

Saved E0 from [the historical-training rerun](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md) uses the same layers, seeds, optimizer and schedule. The archived column is the original layer search. Hardware and numerical differences can affect checkpoint selection. Single run per domain.

| Domain | Archived ReProbe | E0 rerun | LSE | vs E0 (pp) |
|---|---:|---:|---:|---:|
| Factuality | 88.944 | 89.091 | 89.268 | +0.177 |
