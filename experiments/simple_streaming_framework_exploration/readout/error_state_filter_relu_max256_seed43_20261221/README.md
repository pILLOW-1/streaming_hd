# Projected max pooling for Step
Test whether learning features before taking channel maxima improves the fixed-layer error-state filter. Adapt [Fujikawa and Sato, Sec. 5.1](https://arxiv.org/pdf/2605.08863) to retained steps. Keep the filter training recipe.

| Arm | Step | Events |
|---|---|---|
| Max256 | Linear 5120 to 256, ReLU, channel-wise max over tokens, linear readout | Original Exp3 linear heads |

| Training parameter | Value |
|---|---|
| Qwen layers | Logic 48, Factuality 47, Science 47 |
| Split / fit seeds | 43 / 42 |
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Batch | Whole trajectories, 256-position target |
| Loss | Step and Prefix BCE, detached Step in recurrence |
| Cap / patience | 100 / 10 |

Use ordered retained_original_step_ids on all splits. Frozen features follow original text. Preserve original IDs. Labels only serve as targets. Select by mean VAL AUROC, AP and lower BCE. One frozen TEST per domain. Independent replay waived by user.

Status: Logic, Factuality, Science verified. [Results](result/RESULTS.md)
