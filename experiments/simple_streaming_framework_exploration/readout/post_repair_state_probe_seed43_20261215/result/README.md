# Post-repair state evidence on Qwen VAL

A positive is unresolved and a negative is recovered. All rows have a prior positive Prefix and no current Step error. State AUROC differs from Prefix A_post. No TEST or replay.

## All eligible positions

| Domain | WD | Linear | Combined |
|---|---:|---:|---:|
| Science | 64.67 | 63.38 | 65.23 |
| Logic | 59.46 | 55.08 | 59.07 |
| Factuality | 67.29 | 63.37 | 67.12 |

## matched

| Domain | Lag | Matched recovered rows | Pairs | WD | Linear | Combined |
|---|---|---:|---:|---:|---:|---:|
| Science | 0 | 2867 | 383297 | 45.00 | 44.36 | 44.41 |
| Science | 1 | 1549 | 135505 | 47.03 | 44.84 | 45.75 |
| Science | 2 | 945 | 67608 | 50.88 | 48.54 | 50.06 |
| Science | 3-5 | 1628 | 91907 | 52.03 | 49.95 | 51.33 |
| Science | 6+ | 2889 | 306572 | 54.57 | 53.63 | 54.67 |
| Logic | 0 | 270 | 5624 | 46.46 | 54.52 | 48.58 |
| Logic | 1 | 145 | 2176 | 40.95 | 49.13 | 42.10 |
| Logic | 2 | 78 | 1408 | 42.68 | 50.50 | 44.60 |
| Logic | 3-5 | 106 | 1644 | 47.14 | 48.36 | 47.02 |
| Logic | 6+ | 19 | 300 | 39.33 | 40.67 | 38.33 |
| Factuality | 0 | 154 | 4209 | 57.04 | 50.44 | 55.69 |
| Factuality | 1 | 73 | 1621 | 53.98 | 53.24 | 52.81 |
| Factuality | 2 | 23 | 428 | 55.61 | 44.16 | 48.13 |
| Factuality | 3-5 | 27 | 612 | 50.49 | 52.45 | 50.82 |
| Factuality | 6+ | 5 | 122 | 43.44 | 54.10 | 41.80 |

## conditional

| Domain | Lag | Matched recovered rows | Pairs | WD | Linear | Combined |
|---|---|---:|---:|---:|---:|---:|
| Science | 0 | 2675 | 77318 | 50.09 | 47.62 | 48.10 |
| Science | 1 | 1344 | 26386 | 50.52 | 45.60 | 46.62 |
| Science | 2 | 787 | 13196 | 51.43 | 47.28 | 48.23 |
| Science | 3-5 | 1262 | 17125 | 51.75 | 48.42 | 49.42 |
| Science | 6+ | 2486 | 63112 | 53.25 | 51.25 | 52.15 |
| Logic | 0 | 217 | 1343 | 51.08 | 55.99 | 55.32 |
| Logic | 1 | 107 | 506 | 48.02 | 55.73 | 51.38 |
| Logic | 2 | 58 | 364 | 39.56 | 53.02 | 46.98 |
| Logic | 3-5 | 75 | 362 | 52.21 | 46.41 | 50.28 |
| Logic | 6+ | 9 | 40 | 30.00 | 47.50 | 32.50 |
| Factuality | 0 | 127 | 551 | 54.08 | 48.64 | 51.91 |
| Factuality | 1 | 51 | 195 | 52.31 | 44.62 | 46.15 |
| Factuality | 2 | 17 | 51 | 56.86 | 49.02 | 52.94 |
| Factuality | 3-5 | 17 | 83 | 48.19 | 59.04 | 51.81 |
| Factuality | 6+ | 2 | 15 | 13.33 | 40.00 | 33.33 |

## missed matched

| Domain | Lag | Matched recovered rows | Pairs | WD | Linear | Combined |
|---|---|---:|---:|---:|---:|---:|
| Science | 0 | 1638 | 330742 | 39.98 | 40.55 | 39.53 |
| Science | 1 | 764 | 115794 | 43.85 | 41.37 | 42.13 |
| Science | 2 | 455 | 55920 | 46.47 | 45.07 | 45.57 |
| Science | 3-5 | 685 | 71911 | 47.25 | 45.84 | 46.38 |
| Science | 6+ | 1642 | 250521 | 53.02 | 51.77 | 52.92 |
| Logic | 0 | 58 | 1210 | 17.11 | 37.44 | 18.43 |
| Logic | 1 | 22 | 384 | 24.48 | 32.29 | 22.92 |
| Logic | 2 | 8 | 137 | 20.44 | 35.04 | 18.25 |
| Logic | 3-5 | 12 | 102 | 42.16 | 9.80 | 15.69 |
| Logic | 6+ | 2 | 12 | 0.00 | 16.67 | 0.00 |
| Factuality | 0 | 91 | 2550 | 40.39 | 40.67 | 39.92 |
| Factuality | 1 | 45 | 996 | 38.76 | 45.38 | 38.96 |
| Factuality | 2 | 15 | 322 | 49.38 | 39.13 | 42.24 |
| Factuality | 3-5 | 21 | 486 | 41.15 | 48.56 | 43.62 |
| Factuality | 6+ | 5 | 122 | 43.44 | 54.10 | 41.80 |

Matched comparisons use position, length and prior positive count bins. Conditional also matches WD probability bins of width 0.1. Missed restricts recovered examples to WD >= 0.5 at correction. Repeated controls and correlated steps mean pair counts are not independent sample sizes. Later groups select longer surviving episodes.

No consistent gain across domains. Science improves slightly in the aggregate, with little incremental signal after matching. The fixed sum is a diagnostic and has no independence guarantee.
