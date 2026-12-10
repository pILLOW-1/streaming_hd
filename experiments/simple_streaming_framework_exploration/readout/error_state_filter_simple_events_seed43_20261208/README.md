# Error-state filter with three current-step event heads

This experiment asks whether the current reasoning step provides enough evidence for a new error, correction and re-entry when the previous predicted state defines which transition is possible.

| Configuration | Step | Correction and re-entry | State update |
|---|---|---|---|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | Linear sigmoid on current step-exp pooled features | Two independent linear sigmoids on the same features | Parameter-free recurrence over unresolved and recovered probabilities |

| Training parameter | Setting |
|---|---|
| Generator and split | Frozen Qwen3.8-27B, corrected seed43 |
| Domains | RunPod Logic, Factuality, Science. Cetus Math, Multi-hop |
| Candidate layers | 1–64, fit independently per domain |
| Input | Within-step fixed exponential pooling on frozen token features, ordered retained original step IDs |
| Trainable parameters | Three 5,120-dimensional linear heads with bias, 15,363 scalars per candidate |
| Loss | Mean Step BCE plus mean Prefix BCE on retained positions |
| Gradients | Detach Step probability where it enters both state updates. Backpropagate through the unresolved and recovered states across steps |
| Optimizer | Adam, learning rate 0.001, weight decay 0.0001, seed 42 |
| Batch | Complete shuffled trajectories accumulated to at least 256 retained steps, except the final batch |
| Early stopping | Up to 100 epochs, patience 10 |
| Selection | Highest joint mean VAL AUROC, then highest mean AP, then lowest mean marginal BCE |
| Evaluation | One frozen TEST pass per domain. Verify original step IDs, labels, coverage and metrics from saved predictions |

Let q, rho and eta denote the Step, correction and re-entry probabilities predicted from the current step. Each trajectory starts with unresolved probability p = 0 and recovered probability w = 0. The two state updates consume the previous values simultaneously. With a = stopgrad(q), the updated probabilities are p' = a + (1 − a)[p(1 − rho) + w eta] and w' = (1 − a)[p rho + w(1 − eta)]. The historical reference uses the same marginal objective and includes a similarity score in its heads. The simplified detector first selects the retained steps on all three splits. Its labels supply targets and its previous state comes from model predictions.

**Status** 5 of 5 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | **80.51** | 87.16 | **90.81** | **93.80** | **90.11** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | **87.29** | 90.32 | **93.80** | **90.11** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (stop-gradient; trajectory batch) | 67.05 | **77.61** | **86.08** | **91.88** | **90.61** |
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | 85.95 | 91.87 | 90.59 |

## Cetus Math and Multi-hop extension

[Protocol and domain status](extensions/cetus_math_multihop_20261208/README.md). The two additional domains retain the frozen model, stop-gradient and selection definitions; unfinished cells remain blank.

DS/Gemma five-domain extension: [independently accepted results](extensions/cetus_ds_gemma_20261209/README.md).
