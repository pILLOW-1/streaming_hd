# Event input pairs on Qwen

9/9 independently verified.

E0 is the [archived reference](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md). [E1](../../error_state_filter_prefix_events_wd1e2_seed43_20261215/result/RESULTS.md) reads the current prefix alone. E2 reads the current step and prefix, E3 the previous and current prefixes, E4 the current step and previous prefix. Differences use unrounded AUROC. Each detector has its own joint VAL selection.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.40 | 90.13 | 87.38 | 89.64 |
| E1 | 91.60 | 90.13 | 87.38 | 89.70 |
| E2 | 91.97 | 90.13 | 85.99 | 89.36 |
| E3 | 91.60 | 90.23 | 87.09 | 89.64 |
| E4 | 91.29 | 90.13 | 87.19 | 89.54 |
| E2 minus E0 (pp) | +0.57 | +0.00 | -1.39 | -0.27 |
| E3 minus E0 (pp) | +0.19 | +0.11 | -0.29 | +0.00 |
| E4 minus E0 (pp) | -0.11 | +0.00 | -0.19 | -0.10 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 93.96 | 93.19 | 91.60 | 92.92 |
| E1 | 93.94 | 93.25 | 91.60 | 92.93 |
| E2 | 94.43 | 93.19 | 91.16 | 92.93 |
| E3 | 93.94 | 93.18 | 91.92 | 93.01 |
| E4 | 93.99 | 93.19 | 91.82 | 93.00 |
| E2 minus E0 (pp) | +0.47 | -0.00 | -0.44 | +0.01 |
| E3 minus E0 (pp) | -0.02 | -0.01 | +0.32 | +0.10 |
| E4 minus E0 (pp) | +0.03 | -0.00 | +0.21 | +0.08 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.69 | 87.34 | 86.20 | 86.41 |
| E1 | 86.36 | 87.30 | 86.20 | 86.62 |
| E2 | 86.49 | 87.34 | 84.55 | 86.13 |
| E3 | 86.36 | 87.56 | 85.74 | 86.55 |
| E4 | 85.26 | 87.34 | 85.90 | 86.17 |
| E2 minus E0 (pp) | +0.79 | +0.00 | -1.65 | -0.29 |
| E3 minus E0 (pp) | +0.67 | +0.22 | -0.46 | +0.14 |
| E4 minus E0 (pp) | -0.43 | +0.00 | -0.30 | -0.24 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 86.19 | 90.59 | 77.53 | 84.77 |
| E1 | 86.63 | 90.53 | 78.60 | 85.25 |
| E2 | 84.69 | 90.26 | 77.59 | 84.18 |
| E3 | 86.52 | 90.39 | 78.39 | 85.10 |
| E4 | 85.67 | 90.24 | 74.47 | 83.46 |
| E2 minus E0 (pp) | -1.50 | -0.33 | +0.06 | -0.59 |
| E3 minus E0 (pp) | +0.33 | -0.20 | +0.85 | +0.33 |
| E4 minus E0 (pp) | -0.52 | -0.35 | -3.07 | -1.31 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 95.00 | 95.04 | 94.65 | 94.90 |
| E1 | 95.42 | 95.15 | 96.09 | 95.55 |
| E2 | 92.74 | 94.79 | 94.58 | 94.04 |
| E3 | 95.27 | 94.88 | 96.37 | 95.51 |
| E4 | 94.59 | 94.80 | 95.32 | 94.90 |
| E2 minus E0 (pp) | -2.26 | -0.25 | -0.07 | -0.86 |
| E3 minus E0 (pp) | +0.27 | -0.17 | +1.72 | +0.61 |
| E4 minus E0 (pp) | -0.41 | -0.24 | +0.67 | +0.00 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 53.89 | 72.66 | 64.85 | 63.80 |
| E1 | 54.41 | 71.93 | 65.64 | 63.99 |
| E2 | 55.19 | 72.04 | 65.01 | 64.08 |
| E3 | 54.45 | 72.34 | 65.06 | 63.95 |
| E4 | 52.97 | 71.88 | 59.02 | 61.29 |
| E2 minus E0 (pp) | +1.30 | -0.62 | +0.16 | +0.28 |
| E3 minus E0 (pp) | +0.56 | -0.32 | +0.21 | +0.15 |
| E4 minus E0 (pp) | -0.92 | -0.78 | -5.83 | -2.51 |

## Frozen selections

| Configuration | Domain | Layer | Epoch |
|---|---|---:|---:|
| [E2](Logic.E2.json) | Logic | 45 | 11 |
| [E2](Factuality.E2.json) | Factuality | 47 | 8 |
| [E2](Science.E2.json) | Science | 34 | 3 |
| [E3](Logic.E3.json) | Logic | 48 | 9 |
| [E3](Factuality.E3.json) | Factuality | 47 | 6 |
| [E3](Science.E3.json) | Science | 47 | 14 |
| [E4](Logic.E4.json) | Logic | 48 | 6 |
| [E4](Factuality.E4.json) | Factuality | 47 | 8 |
| [E4](Science.E4.json) | Science | 46 | 3 |
