# Last decisive event on Qwen

Can direct retrieval of the latest Prefix change distinguish unresolved and recovered histories? The zero candidate represents no earlier change. Positive changes include re-entry. A change concerns the aggregate Prefix label, not a specific semantic error.

| Arm | Boundary features | Auxiliary supervision |
|---|---|---|
| E1 | Current candidate content and signed log-lag bias | None |
| E2 | Same as E1 | Last changed retained position and sign |
| E3 | E2 plus deviation from past mean | As E2 |
| E4 | E3 plus a shared 16-dimensional query and key match | As E2 |

| Training parameter | Setting |
|---|---|
| Split / seed | 43 / 42 |
| Step | Frozen WD 0.01, Logic 48, Fact 47, Science 47 |
| Event layer | H3 fixed depths, Logic and Fact 47, Science 34 |
| Pool | Fixed exponential within step |
| Batch | Shuffled whole trajectories until at least 256 positions |
| Loss | Step and Prefix BCE plus 0.1 times event CE on Step negatives where applicable |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Stopping | 100 epochs maximum, patience 10 |
| Selection | Mean VAL AUROC then mean AP then lower marginal BCE per arm and domain |
| Evaluation | One frozen TEST pass per arm. Independent replay waived. Verify saved scores and retained IDs. |

All splits use ordered retained original IDs. Generator text is unchanged. Labels only define targets and evaluation groups. Time counts retained positions. Independent fits per domain. This is an exploratory comparison on a reused benchmark.

Status 12/12 verified. [All metrics](result/RESULTS.md). TEST comparisons across arms are descriptive.

## Step TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 |
| E1 | 91.404 | 90.126 | 87.380 |
| E2 | 91.404 | 90.126 | 87.380 |
| E3 | 91.404 | 90.126 | 87.380 |
| E4 | 91.404 | 90.126 | 87.380 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 |
| E1 | 83.703 | 89.504 | 77.266 |
| E2 | 83.871 | 89.766 | 77.332 |
| E3 | 83.484 | 89.753 | 76.950 |
| E4 | 81.190 | 89.252 | 77.766 |
