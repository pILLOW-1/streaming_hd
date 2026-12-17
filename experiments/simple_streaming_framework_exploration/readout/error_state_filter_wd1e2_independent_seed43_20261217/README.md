# Independent Step and Prefix selection

Does selecting one checkpoint by mean validation AUROC constrain the current-step filter?

| Configuration | Step | Correction and re-entry |
|---|---|---|
| Original WD | Shared layer and epoch | Shared layer and epoch |
| Independent | Prior Step-only VAL winner from onset_h3_independent_seed43_20261215 | Fresh current-step linear heads using frozen Step scores |

| Parameter | Value |
|---|---|
| Qwen domains | Logic, Fact and Science separately |
| Split / fit seed | 43 / 42 |
| Representation | Exp-3 over original token states, retained original step IDs only |
| Batch | Whole trajectories to at least 256 positions |
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Epoch cap / patience | 100 / 10 |
| Objectives | Step BCE then Prefix BCE with Step detached |

Each stage searches depths 1-64 by its own VAL AUROC, then AP and lower BCE. Labels are targets only. Step selections are Logic 48/9, Fact 47/5 and Science 47/3 (depth/epoch). Reuse saved Step predictions. One TEST per frozen event pair. Independent replay waived by user. Historical TEST has been seen in prior studies.

Status 2/3 verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 |  |  |
| Independent | 91.596 | 89.868 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 |  |  |
| Independent | 93.939 | 92.834 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 |  |  |
| Independent | 86.357 | 87.176 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 |  |  |
| Independent | 86.692 | 90.557 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 |  |  |
| Independent | 95.256 | 95.541 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 |  |  |
| Independent | 55.282 | 70.513 |  |  |

## Selected event layer / epoch by Prefix VAL AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Independent | 34 / 6 | 63 / 1 |  |
