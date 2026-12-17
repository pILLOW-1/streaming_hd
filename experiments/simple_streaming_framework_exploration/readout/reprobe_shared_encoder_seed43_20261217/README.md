# Shared ReProbe encoder for the error-state filter

Can the same within-step contextual features improve both new-error detection and state transitions?

| Configuration | Step, correction and re-entry inputs |
|---|---|
| WD 1e-2 | Fixed exponential pooling |
| Shared | 5120 to 512 projection, one bidirectional Transformer block with 16 heads and FFN 2048, masked mean |

| Training | Value |
|---|---|
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Split / training seed | 43 / 42 |
| Batch | Whole trajectories, target 256 retained steps |
| Selection | Mean VAL AUROC, AP, then lower BCE. Patience 10, limit 100 epochs |
| Layers | Logic 48, Fact 47, Science 47 |

Use ordered retained_original_step_ids on all splits. Generator features follow original text. Labels are targets only. Step and Prefix BCE train the shared encoder. Stop gradients through Step probability in the state recursion. Evaluate frozen TEST once. Independent model replay waived.

Status: [Verified results](result/RESULTS.md) for Logic, Factuality, Science.
