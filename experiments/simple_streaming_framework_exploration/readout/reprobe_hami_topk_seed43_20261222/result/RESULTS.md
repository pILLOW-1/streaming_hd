# Qwen Step HaMI Top-K with ReProbe

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| HaMITopK |  | 88.418 |  | 88.418 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| HaMITopK |  | 89.700 |  | 89.700 |

## TEST Step AUROC change (pp)

Same-layer controls from [the standalone ReProbe control (E0)](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md). Single training seed.

| HaMITopK minus reference | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| [Main-table ReProbe](../../reprobe_step_seed43_20261215/result/) |  | -0.526 |  | -0.526 |
| E0 |  | -0.673 |  | -0.673 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| HaMITopK | | | |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| HaMITopK |  | 1 |  |
