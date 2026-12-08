# Error-state filter with conditional likelihood

This experiment tests whether separating new-error supervision from the conditional history update improves detection after the first error.

| Configuration | Step and state updates | Objective |
| --- | --- | --- |
| Matched control | Stop-gradient filter, whole-trajectory batches | Marginal Step and Prefix BCE |
| Conditional likelihood | Same Step and transition equations and gradient paths | Step BCE at every retained position and conditional history BCE at positions with Step = 0, summed and divided by all retained positions |

| Training parameter | Value |
| --- | --- |
| Model and domains | Qwen3.8-27B, Logic, Factuality, Science |
| Split and optimization seeds | 43 and 42 |
| Layers | 1 through 64 per domain, fitted independently |
| Batch | Shuffled complete trajectories, at least 256 retained positions when available |
| Optimizer | Adam, learning rate 0.001, weight decay 0.0001 |
| Epochs | Up to 100, patience 10 |

Select one checkpoint per domain by joint VAL AUROC, then mean AP and lower marginal BCE. Evaluate each selected checkpoint on TEST once. On VAL, measure correction AUROC using the correction probability at positions with previous original Prefix = 1 and current Step = 0. A correction has current Prefix = 0.

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) |  | 87.16 | 90.81 | 93.80 | 90.11 |
| Error-state filter (conditional CE; trajectory batch) |  | 87.30 | 90.32 |  | 90.11 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) |  | 77.61 | 86.08 | 91.88 | 90.61 |
| Error-state filter (conditional CE; trajectory batch) |  | 77.58 | 85.96 |  | 90.48 |
