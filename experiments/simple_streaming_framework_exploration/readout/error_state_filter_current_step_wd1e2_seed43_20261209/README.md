# Current-step error-state filter with Adam weight decay 1e-2

Test whether stronger regularization changes generalization when three event heads read a fixed current-step representation. Existing control results are reused.

| Configuration | Step and event features | Detector history |
|---|---|---|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | Original frozen within-step exponential pooling; independent biased linear sigmoid q, rho and eta heads | Ordered retained original step IDs on TRAIN, VAL and TEST; Step probability stopped in both state recursions; Prefix states retain trajectory gradients |

| Training parameter | Setting |
|---|---|
| Model and domains | Qwen3.8-27B; Math, Science, Logic, Multi-hop and Fact |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch and loss | Whole shuffled trajectories to at least 256 retained positions, overflow/tail kept; marginal Step BCE plus Prefix BCE |
| Candidates | Layers 1–64 independently initialized and optimized per domain |
| Early stopping | Up to 100 epochs, patience 10 |
| Selection | Highest own-VAL mean AUROC, then mean AP, then lower marginal BCE |
| Evaluation | Frozen selected TEST once per domain; independent saved-prediction verification, no model replay |

**Status** 5 of 5 requested domains independently verified. [Results](result/RESULTS.md). [Cetus Math/Multi-hop extension](extensions/cetus_math_multihop_20261209/README.md).

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | **93.80** | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | **81.05** | **87.38** | **91.40** | 93.55 | **90.13** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | 85.95 | 91.87 | **90.59** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | **77.53** | **86.19** | **92.55** | 90.59 |

DS/Gemma five-domain extension: [independently accepted results](extensions/cetus_ds_gemma_20261210/README.md).
