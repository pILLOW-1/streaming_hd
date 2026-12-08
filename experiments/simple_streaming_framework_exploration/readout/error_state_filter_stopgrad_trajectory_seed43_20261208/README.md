# Error-state filter with selective stop-gradient

Test whether separating new-error supervision from correction and re-entry supervision improves detection after an earlier error. The matched control is the full-gradient error-state filter.

| Configuration | Step readout | Prefix readout | Training objective |
|---|---|---|---|
| Fixed exponential (trajectory batch) | Linear Step pool | Conditional Prefix pool | Three-state cross entropy |
| Error-state filter (trajectory batch) | Current evidence and history match | Correction and re-entry filter | Step BCE plus Prefix BCE |
| Error-state filter (stop-gradient; trajectory batch) | Detach the previous Prefix probability and history match in the Step logit | Detach the current Step probability in both state transitions | Step BCE plus Prefix BCE |

The history score uses detached historical Step probabilities. Correction and re-entry retain gradients through the score to its trainable temperature. The two state probabilities carry gradients through the transition recurrence. The Step loss can still train its own linear head and interaction coefficient. For identical parameters and inputs, the full-gradient and stop-gradient models have identical forward equations.

| Training parameter | Setting |
|---|---|
| Model and data | Qwen3.8-27B, Logic, Factuality and Science, corrected seed43 question-family split |
| Input | Fixed exponential current-step pooling, all preceding original reasoning steps, labels only at retained positions |
| Scope | 64 independently initialized layer fits per domain |
| Batches | Shuffle complete trajectories, accumulate at least 256 supervised positions, keep the overflow and final batch |
| Training | Seed 42, Adam, learning rate 0.001, weight decay 0.0001, up to 100 epochs, patience 10 |
| Initialization | Same seed and heads as the full-gradient control, zero history coefficients, initial temperature 1 |
| Selection | Rank by joint mean VAL AUROC, then mean AP and lower marginal BCE |
| Evaluation | One frozen TEST evaluation after all 64 candidate layers per domain, then verify saved predictions |
| RunPod | Existing volume, up to four cards, total at most USD 3.56/hour for at most one hour |

**Status** 4 of 5 domains independently verified (three original domains plus the two-domain Cetus extension). [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | **80.57** | 85.84 | **91.18** | 93.77 | **90.11** |
| Error-state filter (full BPTT; trajectory batch) |  | 83.04 | 86.94 |  | 88.67 |
| Error-state filter (stop-gradient; trajectory batch) | 80.51 | **87.16** | 90.81 | **93.80** | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 65.34 | 77.67 | 85.03 | 91.02 | 89.14 |
| Error-state filter (full BPTT; trajectory batch) |  | **78.36** | 83.87 |  | 90.13 |
| Error-state filter (stop-gradient; trajectory batch) | **67.05** | 77.61 | **86.08** | **91.88** | **90.61** |

## Cetus Math and Multi-hop extension

[Protocol and domain status](extensions/cetus_math_multihop_20261208/README.md). The two additional domains retain the frozen model, stop-gradient and selection definitions; unfinished cells remain blank.
