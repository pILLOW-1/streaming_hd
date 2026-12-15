# Event input pairs on Qwen

3/9 independently verified.

E0 is the [archived reference](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md). [E1](../../error_state_filter_prefix_events_wd1e2_seed43_20261215/result/RESULTS.md) reads the current prefix alone. E2 reads the current step and prefix, E3 the previous and current prefixes, E4 the current step and previous prefix. Differences use unrounded AUROC. Each detector has its own joint VAL selection.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.40 | 90.13 | 87.38 | 89.64 |
| E1 | 91.60 | 90.13 | 87.38 | 89.70 |
| E2 |  | 90.13 |  |  |
| E3 |  | 90.23 |  |  |
| E4 |  | 90.13 |  |  |
| E2 minus E0 (pp) |  | +0.00 |  |  |
| E3 minus E0 (pp) |  | +0.11 |  |  |
| E4 minus E0 (pp) |  | +0.00 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 93.96 | 93.19 | 91.60 | 92.92 |
| E1 | 93.94 | 93.25 | 91.60 | 92.93 |
| E2 |  | 93.19 |  |  |
| E3 |  | 93.18 |  |  |
| E4 |  | 93.19 |  |  |
| E2 minus E0 (pp) |  | -0.00 |  |  |
| E3 minus E0 (pp) |  | -0.01 |  |  |
| E4 minus E0 (pp) |  | -0.00 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.69 | 87.34 | 86.20 | 86.41 |
| E1 | 86.36 | 87.30 | 86.20 | 86.62 |
| E2 |  | 87.34 |  |  |
| E3 |  | 87.56 |  |  |
| E4 |  | 87.34 |  |  |
| E2 minus E0 (pp) |  | +0.00 |  |  |
| E3 minus E0 (pp) |  | +0.22 |  |  |
| E4 minus E0 (pp) |  | +0.00 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 86.19 | 90.59 | 77.53 | 84.77 |
| E1 | 86.63 | 90.53 | 78.60 | 85.25 |
| E2 |  | 90.26 |  |  |
| E3 |  | 90.39 |  |  |
| E4 |  | 90.24 |  |  |
| E2 minus E0 (pp) |  | -0.33 |  |  |
| E3 minus E0 (pp) |  | -0.20 |  |  |
| E4 minus E0 (pp) |  | -0.35 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 95.00 | 95.04 | 94.65 | 94.90 |
| E1 | 95.42 | 95.15 | 96.09 | 95.55 |
| E2 |  | 94.79 |  |  |
| E3 |  | 94.88 |  |  |
| E4 |  | 94.80 |  |  |
| E2 minus E0 (pp) |  | -0.25 |  |  |
| E3 minus E0 (pp) |  | -0.17 |  |  |
| E4 minus E0 (pp) |  | -0.24 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 53.89 | 72.66 | 64.85 | 63.80 |
| E1 | 54.41 | 71.93 | 65.64 | 63.99 |
| E2 |  | 72.04 |  |  |
| E3 |  | 72.34 |  |  |
| E4 |  | 71.88 |  |  |
| E2 minus E0 (pp) |  | -0.62 |  |  |
| E3 minus E0 (pp) |  | -0.32 |  |  |
| E4 minus E0 (pp) |  | -0.78 |  |  |

## Frozen selections

| Configuration | Domain | Layer | Epoch |
|---|---|---:|---:|
| [E2](Factuality.E2.json) | Factuality | 47 | 8 |
| [E3](Factuality.E3.json) | Factuality | 47 | 6 |
| [E4](Factuality.E4.json) | Factuality | 47 | 8 |
