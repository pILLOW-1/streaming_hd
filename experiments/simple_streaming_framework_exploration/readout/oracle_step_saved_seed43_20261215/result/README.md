# Qwen TEST Step oracle

Only the current Step prediction is replaced by its target. The two frozen transition heads keep their outputs. This is an offline intervention, not a deployable score. Original IDs, targets, baseline AUROC and reconstructed scores were checked against the WD archive. No layer selection or tuning.

## Step AUROC (%)

| Configuration | Logic | Fact | Science | Math | Multi-hop | Mean |
|---|---:|---:|---:|---:|---:|---:|
| WD | 91.40 | 90.13 | 87.38 | 81.05 | 93.55 | 88.70 |
| Oracle Step | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Change (pp) | 8.60 | 9.87 | 12.62 | 18.95 | 6.45 | 11.30 |

## Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Math | Multi-hop | Mean |
|---|---:|---:|---:|---:|---:|---:|
| WD | 86.19 | 90.59 | 77.53 | 68.10 | 92.55 | 82.99 |
| Oracle Step | 89.27 | 95.25 | 80.06 | 68.97 | 92.87 | 85.29 |
| Change (pp) | 3.08 | 4.66 | 2.53 | 0.88 | 0.33 | 2.29 |

## Prefix A_pre AUROC (%)

| Configuration | Logic | Fact | Science | Math | Multi-hop | Mean |
|---|---:|---:|---:|---:|---:|---:|
| WD | 95.00 | 95.04 | 94.65 | 96.92 | 97.13 | 95.75 |
| Oracle Step | 97.38 | 99.32 | 99.46 | 99.94 | 99.88 | 99.20 |
| Change (pp) | 2.38 | 4.27 | 4.81 | 3.02 | 2.75 | 3.45 |

## Prefix A_post AUROC (%)

| Configuration | Logic | Fact | Science | Math | Multi-hop | Mean |
|---|---:|---:|---:|---:|---:|---:|
| WD | 53.89 | 72.66 | 64.85 | 60.62 | 74.22 | 65.25 |
| Oracle Step | 59.52 | 78.90 | 65.69 | 60.93 | 64.87 | 65.98 |
| Change (pp) | 5.63 | 6.24 | 0.84 | 0.32 | -9.35 | 0.74 |

A_pre compares all positive prefixes to negatives before any earlier positive prefix. A_post uses the remaining negatives. Some positive prefixes precede the first positive retained Step, so setting Step to the target does not ensure perfect pre-error ranking.
