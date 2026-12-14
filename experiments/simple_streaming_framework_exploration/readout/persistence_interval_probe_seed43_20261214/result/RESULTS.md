# Interval survival on held-out trajectories

VAL AUROC (%), weighted by comparable pairs within lags 2, 4, 8, 16, 32 and 64. Lag 1 serves as a D3 = D4 check. The JSON files include all lags, sample counts and matched coverage. These diagnostics do not score Step or Prefix directly.

## Initially unresolved / matched

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| D1 | 61.82 | 51.06 | 52.62 |
| D2 | 60.77 | 54.37 | 50.88 |
| D3 | 52.19 | 51.74 | 50.46 |
| D4 | 51.83 | 52.27 | 50.19 |
| D5 | 61.89 | 54.86 | 50.19 |

## Initially unresolved / lag only

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| D1 | 60.61 | 59.06 | 57.53 |
| D2 | 60.53 | 60.79 | 56.57 |
| D3 | 51.71 | 47.39 | 50.19 |
| D4 | 51.22 | 47.72 | 50.08 |
| D5 | 60.80 | 60.43 | 55.88 |

## Initially recovered / matched

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| D1 | 64.64 | 34.54 | 59.45 |
| D2 | 65.79 | 36.79 | 60.13 |
| D3 | 52.82 | 49.83 | 51.57 |
| D4 | 51.90 | 51.24 | 50.77 |
| D5 | 65.09 | 38.03 | 60.10 |

## Initially recovered / lag only

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| D1 | 69.43 | 33.13 | 60.39 |
| D2 | 69.24 | 34.26 | 60.35 |
| D3 | 53.11 | 52.46 | 50.44 |
| D4 | 51.81 | 54.73 | 50.31 |
| D5 | 68.64 | 35.65 | 60.60 |

## Coverage and incremental value

D5 minus D2 isolates the addition of the interval summary to a linear endpoint probe, subject to regularization. The summary is order insensitive. A shared probe over U and R can learn opposing associations. Matching uses labels only for evaluation.

| Domain | Start | Matched windows / eligible | Stable before matching | Pairs | D5 minus D2 (pp) |
|---|---|---:|---:|---:|---:|
| Logic | U | 3712 / 5081 | 2699 | 27625 | +1.12 |
| Logic | R | 4095 / 5734 | 2305 | 56899 | -0.70 |
| Factuality | U | 4005 / 6540 | 5435 | 30967 | +0.50 |
| Factuality | R | 665 / 1029 | 272 | 3550 | +1.24 |
| Science | U | 94031 / 111171 | 68701 | 6008373 | -0.69 |
| Science | R | 54149 / 69919 | 23177 | 3166320 | -0.03 |

U denotes unresolved. R denotes recovered. Counts refer to windows, not independent trajectories. When every eligible interval changes state, AUROC is undefined.

## Matched AUROC by lag

| Domain | Start | Lag | Stable / total | Matched pairs | D1 | D2 | D3 | D4 | D5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logic | U | 1 | 908 / 1194 | 7048 | 56.38 | 52.33 | 50.87 | 50.87 | 54.07 |
| Logic | R | 1 | 1044 / 1306 | 8242 | 55.18 | 54.94 | 49.31 | 49.31 | 53.55 |
| Logic | U | 2 | 772 / 1168 | 7988 | 61.17 | 59.25 | 51.89 | 54.06 | 59.04 |
| Logic | R | 2 | 875 / 1286 | 11324 | 59.48 | 60.66 | 56.76 | 55.88 | 61.70 |
| Logic | U | 4 | 649 / 1119 | 6946 | 61.93 | 61.53 | 54.33 | 54.18 | 63.33 |
| Logic | R | 4 | 653 / 1244 | 13444 | 60.66 | 60.93 | 51.99 | 52.17 | 60.26 |
| Logic | U | 8 | 536 / 1031 | 5606 | 67.43 | 65.57 | 51.30 | 50.75 | 67.93 |
| Logic | R | 8 | 429 / 1154 | 14602 | 63.67 | 65.50 | 51.07 | 51.68 | 64.29 |
| Logic | U | 16 | 412 / 866 | 3973 | 61.94 | 60.71 | 52.50 | 49.94 | 62.60 |
| Logic | R | 16 | 235 / 989 | 11631 | 68.81 | 69.77 | 51.76 | 50.39 | 69.20 |
| Logic | U | 32 | 240 / 598 | 2099 | 50.64 | 54.88 | 56.74 | 50.50 | 54.65 |
| Logic | R | 32 | 94 / 703 | 5342 | 80.12 | 81.47 | 53.95 | 47.94 | 78.06 |
| Logic | U | 64 | 90 / 299 | 1013 | 57.75 | 53.41 | 34.06 | 34.35 | 53.21 |
| Logic | R | 64 | 19 / 358 | 556 | 55.94 | 61.15 | 49.82 | 39.03 | 61.33 |
| Factuality | U | 1 | 1753 / 1910 | 7595 | 54.10 | 56.87 | 54.14 | 54.14 | 56.83 |
| Factuality | R | 1 | 229 / 358 | 2036 | 44.50 | 44.11 | 54.47 | 54.47 | 45.63 |
| Factuality | U | 2 | 1599 / 1821 | 9557 | 53.50 | 57.06 | 50.16 | 51.32 | 56.54 |
| Factuality | R | 2 | 147 / 332 | 1934 | 38.21 | 42.04 | 54.50 | 54.50 | 43.38 |
| Factuality | U | 4 | 1390 / 1645 | 9011 | 52.82 | 56.36 | 55.83 | 54.68 | 56.28 |
| Factuality | R | 4 | 78 / 286 | 1041 | 30.64 | 30.64 | 46.69 | 47.45 | 31.60 |
| Factuality | U | 8 | 1084 / 1335 | 6641 | 47.75 | 52.37 | 48.43 | 53.26 | 53.82 |
| Factuality | R | 8 | 32 / 217 | 403 | 21.84 | 26.05 | 37.22 | 48.88 | 29.03 |
| Factuality | U | 16 | 740 / 930 | 3121 | 50.59 | 52.13 | 51.87 | 47.13 | 52.36 |
| Factuality | R | 16 | 15 / 130 | 172 | 46.51 | 40.12 | 45.93 | 43.02 | 37.79 |
| Factuality | U | 32 | 438 / 533 | 1573 | 48.70 | 45.52 | 53.02 | 54.35 | 48.38 |
| Factuality | R | 32 | 0 / 52 | 0 |  |  |  |  |  |
| Factuality | U | 64 | 184 / 276 | 1064 | 39.85 | 45.39 | 49.62 | 46.05 | 51.32 |
| Factuality | R | 64 | 0 / 12 | 0 |  |  |  |  |  |
| Science | U | 1 | 17104 / 20001 | 599534 | 51.60 | 51.77 | 48.74 | 48.74 | 50.96 |
| Science | R | 1 | 9769 / 12603 | 576362 | 60.14 | 60.35 | 52.47 | 52.47 | 60.11 |
| Science | U | 2 | 15694 / 19917 | 791755 | 51.03 | 51.01 | 49.78 | 49.84 | 50.57 |
| Science | R | 2 | 8164 / 12541 | 748491 | 59.02 | 59.12 | 49.94 | 49.17 | 58.05 |
| Science | U | 4 | 14223 / 19753 | 955717 | 52.18 | 50.11 | 51.31 | 51.05 | 50.47 |
| Science | R | 4 | 6273 / 12419 | 813071 | 60.96 | 60.86 | 51.84 | 51.50 | 60.99 |
| Science | U | 8 | 12706 / 19416 | 1089259 | 51.83 | 50.96 | 50.60 | 50.34 | 50.51 |
| Science | R | 8 | 4360 / 12194 | 736465 | 60.02 | 61.30 | 52.75 | 52.39 | 61.12 |
| Science | U | 16 | 10826 / 18776 | 1177235 | 52.31 | 51.92 | 50.03 | 50.08 | 51.67 |
| Science | R | 16 | 2602 / 11755 | 512237 | 58.49 | 59.20 | 53.15 | 52.14 | 59.96 |
| Science | U | 32 | 8702 / 17614 | 1111308 | 52.94 | 49.63 | 48.96 | 49.46 | 48.48 |
| Science | R | 32 | 1321 / 10993 | 284569 | 58.39 | 60.49 | 50.96 | 47.66 | 61.45 |
| Science | U | 64 | 6550 / 15695 | 883099 | 55.49 | 51.69 | 52.48 | 50.46 | 49.35 |
| Science | R | 64 | 457 / 10017 | 71487 | 51.95 | 55.50 | 44.72 | 45.27 | 56.54 |
