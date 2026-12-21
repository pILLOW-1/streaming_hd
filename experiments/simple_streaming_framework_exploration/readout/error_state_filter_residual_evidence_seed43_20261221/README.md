# Residual evidence aggregation
Test whether nonlinear evidence, interactions and pooling improve Step with unchanged event heads.

| Arm | Residual | Pooling |
|---|---|---|
| E1 | Token MLP | Exp3 |
| E2 | E1 plus within-step attention | Exp3 |
| E3 | E2 | Exp3 weighted log-mean-exp with learned inverse temperature |

| Training parameter | Value |
|---|---|
| Qwen layers | Logic 48, Factuality 47, Science 47 |
| Split / fit seeds | 43 / 42 |
| Token MLP / attention | 5120 to 128 to 128, GELU, four heads |
| Initialization | Zero residual readouts and inverse temperature |
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Batch | Whole trajectories, 256-position target |
| Loss | Step and Prefix BCE, detached Step in recurrence |
| Cap / patience | 100 / 10 |

Use ordered retained_original_step_ids on all splits. Frozen features follow original text. Preserve original IDs. Labels only serve as targets. Rank by mean VAL AUROC, AP and lower BCE. One frozen TEST per arm. Independent replay waived by user.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
