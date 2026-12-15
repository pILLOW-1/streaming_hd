# H3 with independently selected depths

Test whether a shared depth limits new-error detection and state tracking.

| Configuration | Step | Event heads |
|---|---|---|
| H3ind | Fresh linear head | Fresh H3 pair with frozen Step scores, prior mean and onset contrast |

| Training parameter | Value |
|---|---|
| Domains | Qwen Logic, Factuality, Science independently |
| Seeds | Split 43, training 42 |
| Pooling | Exp-3, ordered retained original steps only, original generator context |
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Batch | Whole trajectories to at least 256 positions |
| Epochs | 100 maximum, patience 10 |

Search layers 1-64 separately per stage by target VAL AUROC, AP, negative BCE and lower layer. Step BCE then Prefix BCE. Targets never enter features. One joint TEST after both selections. Independent replay waived.

Status: 3/3 domains verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 91.596 | 89.868 | 87.380 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 93.939 | 92.834 | 91.604 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 86.357 | 87.176 | 86.201 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 86.584 | 90.568 | 77.339 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 95.150 | 95.539 | 96.766 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 55.171 | 70.577 | 62.945 |
