# Qwen Step HaMI Top-K with ReProbe

Means cover completed domains only. Prefix is outside this experiment.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| HaMITopK | 91.412 | 88.418 | 87.826 | 89.219 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| HaMITopK | 94.009 | 89.700 | 85.018 | 89.575 |

## TEST Step AUROC change (pp)

Same-layer controls from [the standalone ReProbe control (E0)](../../reprobe_incremental_evidence_seed43_20261221/result/RESULTS.md). Single training seed.

| HaMITopK minus reference | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| [Main-table ReProbe](../../reprobe_step_seed43_20261215/result/) | -0.151 | -0.526 | -0.850 | -0.509 |
| E0 | -0.514 | -0.673 | -0.172 | -0.453 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| HaMITopK | | | |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| HaMITopK | 5 | 1 | 2 |
