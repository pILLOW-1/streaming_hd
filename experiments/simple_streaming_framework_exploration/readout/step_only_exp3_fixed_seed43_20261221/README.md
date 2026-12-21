# Standalone Step at the WD filter layers
Measure Step performance with an independent stopping criterion at the original shared layers.

| Configuration | Representation | Readout |
|---|---|---|
| StepOnly | Original within-step Exp3 | One linear head |

| Parameter | Value |
|---|---|
| Qwen layers | Logic 48, Factuality 47, Science 47 |
| Split / fit seeds | 43 / 42 |
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Batch | Whole shuffled trajectories, 256 positions with overflow |
| Loss | Unweighted Step BCE |
| Cap / patience | 100 / 10 |

Use ordered retained_original_step_ids on all splits. Frozen features follow original text. Preserve original IDs. Labels only serve as targets and evaluation strata. Rank by Step VAL AUROC, AP and lower BCE. One frozen TEST per domain. Independent replay waived by user.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
