# Current-step error-state filter with Adam weight decay 1e-3

Test whether stronger regularization improves generalization when the three event heads read a fixed representation of the current step.

| Configuration | Step and event features | Detector history |
|---|---|---|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) | Frozen within-step exponential pooling; separate linear sigmoid heads for new error, correction and re-entry | Ordered retained original step IDs on TRAIN, VAL and TEST; stop-gradient on the Step probability in both recursions |

| Training parameter | Setting |
|---|---|
| Model and domains | Qwen3.8-27B; Math, Science, Logic, Multi-hop and Fact |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, learning rate 0.001, weight decay 0.001 |
| Batch and loss | Whole shuffled trajectories to at least 256 retained positions; Step BCE plus Prefix BCE |
| Candidates | Layers 1–64 independently initialized and optimized |
| Early stopping | Up to 100 epochs, patience 10 |
| Selection | Highest VAL mean AUROC, then mean AP, then lower marginal BCE |
| Evaluation | One frozen TEST pass per domain, separate saved-prediction verification |

**Status** 4 of 5 requested domains independently verified; Math pending. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **80.32** | **87.29** | **90.32** | 93.80 | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) |  | 87.16 | 89.86 | **93.80** | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | **85.95** | 91.87 | **90.59** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) |  | **77.60** | 85.65 | **91.89** | 90.58 |
