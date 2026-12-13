# Qwen H3 event depth search

Test whether changing the common correction and re-entry layer improves post-error discrimination. Each domain has an independent detector.

| Arm | Step | Event inputs |
|---|---|---|
| WD | Frozen | Original current step |
| H3 fixed | Frozen | Current step, prior mean and onset contrast at layer 47 |
| H3 search | Frozen | Same features at one of layers 1 through 64 |

| Setting | Value |
|---|---|
| History | Ordered retained original step IDs only. Original generator context. Labels used as targets and metrics only |
| Step layer | Logic 48, Fact 47, saved WD scores |
| Inputs | Fixed exponential pools using WD loader, prior H3 layer 47 reused |
| Training | Split 43, seed 42, Adam 0.001, decay 0.01, full trajectories to 256 positions, marginal BCE |
| Epoch | Joint VAL AUROC then AP then lower BCE, 100 epochs, patience 10 |
| Layer | Maximize Prefix VAL post with overall at least WD and pre loss at most 0.5 pp. Fall back to best overall if empty. Ties by overall then lower layer |
| TEST | Once after freeze or reuse identical prior result. No model replay per user. Exploratory after prior TEST comparisons |
| Execution | Four workers per domain. Logic adds a fifth through layer 53 after measuring 8 GiB free against 2.86 GB peak. All workers share exclusive layer locks. |
| Status | 2 of 2 verified |

## Step TEST AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 91.404 | 90.126 |
| H3 fixed | 91.404 | 90.126 |
| H3 search | 91.404 | 90.126 |

## Prefix TEST AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 86.191 | 90.588 |
| H3 fixed | 85.880 | 90.365 |
| H3 search | 86.348 | 90.167 |
