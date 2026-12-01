# Correction/continuation linear probes

TRAIN-fitted feature scaling and L2 C1 logistic regression;100 LBFGS iterations. All64 layers/input/domain audited; four VAL-selected frozen heads each evaluated on TEST once. No original detector retraining or TEST-based selection.

## TRAIN AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| e_t linear probe | | | 100.00 | | 100.00 |
| c_t linear probe | | | 99.68 | | 99.99 |

## VAL AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| e_t linear probe | | | 56.31 | | 64.29 |
| c_t linear probe | | | 58.91 | | 69.80 |

## TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| e_t linear probe | | | 50.78 | | 58.87 |
| c_t linear probe | | | 57.87 | | 56.27 |

Selected layers: {"Logic": {"e": 2, "c": 1}, "Factuality": {"e": 36, "c": 39}}.

Fits reaching the iteration cap: 256/256; results describe this fixed solver budget, not a proof of intrinsic linear inseparability or a mechanism conclusion.
