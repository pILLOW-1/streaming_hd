# Two timescales for recovery on Qwen

6/9 independently verified.

E0 is the [archived reference](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md). E1 slows all re-entry, E2 splits each recovery equally and E3 learns the split. Differences use unrounded AUROC. Each detector has its own joint VAL selection.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 91.40 | 90.13 | 87.38 | 89.64 |
| E1 | 91.68 | 90.13 |  |  |
| E2 | 91.40 | 90.13 |  |  |
| E3 | 91.40 | 90.13 |  |  |
| E1 minus E0 (pp) | +0.27 | +0.00 |  |  |
| E2 minus E0 (pp) | +0.00 | +0.00 |  |  |
| E3 minus E0 (pp) | +0.00 | +0.00 |  |  |
| E2 minus E1 (pp) | -0.27 | +0.00 |  |  |
| E3 minus E1 (pp) | -0.27 | +0.00 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 93.96 | 93.19 | 91.60 | 92.92 |
| E1 | 94.20 | 93.19 |  |  |
| E2 | 93.96 | 93.19 |  |  |
| E3 | 93.96 | 93.19 |  |  |
| E1 minus E0 (pp) | +0.24 | +0.00 |  |  |
| E2 minus E0 (pp) | +0.00 | +0.00 |  |  |
| E3 minus E0 (pp) | +0.00 | +0.00 |  |  |
| E2 minus E1 (pp) | -0.24 | +0.00 |  |  |
| E3 minus E1 (pp) | -0.24 | +0.00 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 85.69 | 87.34 | 86.20 | 86.41 |
| E1 | 86.03 | 87.34 |  |  |
| E2 | 85.69 | 87.34 |  |  |
| E3 | 85.69 | 87.34 |  |  |
| E1 minus E0 (pp) | +0.34 | +0.00 |  |  |
| E2 minus E0 (pp) | +0.00 | +0.00 |  |  |
| E3 minus E0 (pp) | +0.00 | +0.00 |  |  |
| E2 minus E1 (pp) | -0.34 | +0.00 |  |  |
| E3 minus E1 (pp) | -0.34 | +0.00 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 86.19 | 90.59 | 77.53 | 84.77 |
| E1 | 85.37 | 90.38 |  |  |
| E2 | 86.09 | 90.33 |  |  |
| E3 | 86.16 | 90.33 |  |  |
| E1 minus E0 (pp) | -0.82 | -0.21 |  |  |
| E2 minus E0 (pp) | -0.11 | -0.25 |  |  |
| E3 minus E0 (pp) | -0.03 | -0.25 |  |  |
| E2 minus E1 (pp) | +0.71 | -0.04 |  |  |
| E3 minus E1 (pp) | +0.78 | -0.04 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 95.00 | 95.04 | 94.65 | 94.90 |
| E1 | 93.66 | 95.03 |  |  |
| E2 | 94.50 | 94.88 |  |  |
| E3 | 94.61 | 94.88 |  |  |
| E1 minus E0 (pp) | -1.34 | -0.02 |  |  |
| E2 minus E0 (pp) | -0.50 | -0.17 |  |  |
| E3 minus E0 (pp) | -0.39 | -0.17 |  |  |
| E2 minus E1 (pp) | +0.84 | -0.15 |  |  |
| E3 minus E1 (pp) | +0.95 | -0.15 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E0 | 53.89 | 72.66 | 64.85 | 63.80 |
| E1 | 55.00 | 71.69 |  |  |
| E2 | 55.24 | 72.07 |  |  |
| E3 | 55.16 | 72.07 |  |  |
| E1 minus E0 (pp) | +1.11 | -0.97 |  |  |
| E2 minus E0 (pp) | +1.34 | -0.59 |  |  |
| E3 minus E0 (pp) | +1.27 | -0.59 |  |  |
| E2 minus E1 (pp) | +0.23 | +0.38 |  |  |
| E3 minus E1 (pp) | +0.15 | +0.38 |  |  |

## Frozen selections

| Configuration | Domain | Layer | Epoch | Slow fraction |
|---|---|---:|---:|---:|
| [E1](Logic.E1.json) | Logic | 40 | 12 | 1.00000 |
| [E1](Factuality.E1.json) | Factuality | 47 | 8 | 1.00000 |
| [E2](Logic.E2.json) | Logic | 48 | 13 | 0.50000 |
| [E2](Factuality.E2.json) | Factuality | 47 | 8 | 0.50000 |
| [E3](Logic.E3.json) | Logic | 48 | 13 | 0.47824 |
| [E3](Factuality.E3.json) | Factuality | 47 | 8 | 0.50274 |
