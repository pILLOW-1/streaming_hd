# Qwen residual within-step self-attention

Test whether within-step token interactions improve new-error and transition detection.

| Configuration | Step | Event heads |
|---|---|---|
| ResidualSelfAttention64 | Exp-3 within step | Same representation for both events |

One bidirectional self-attention head over each retained step. Use bias-free Q, K, V projections of width 64, scale by 1/8 and initialize the output projection to zero. Add the result to the unmodified 5120-dimensional token features before the original exponential pooling. Applying the output projection after pooling gives the same result by linearity. All three heads share attention. Only Step probabilities are detached in the filter. No FFN, LayerNorm or dropout.

| Training parameter | Value |
|---|---|
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, LR 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories to 256 positions with overflow |
| Loss | Mean Step BCE plus mean Prefix BCE, Step detached in recurrence |
| Schedule | 100 epochs maximum, patience 10 |

Use ordered retained_original_step_ids for all splits. Frozen features retain original context. Labels serve as targets only. Reset history at each trajectory. Select by mean VAL AUROC, AP and lower BCE. One frozen TEST on previously inspected splits. Independent replay waived by user instruction.

Status Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 91.404 | 90.126 | 87.380 | 89.637 |
| ResidualSelfAttention64 | 91.192 | 88.473 | 86.693 | 88.786 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| ResidualSelfAttention64 | 85.930 | 88.848 | 77.676 | 84.151 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 4 | [Metrics](result/Logic.json) |
| Factuality | 47 | 3 | [Metrics](result/Factuality.json) |
| Science | 47 | 8 | [Metrics](result/Science.json) |
