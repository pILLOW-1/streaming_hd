# Qwen five-layer token depth encoder

Test whether within-token changes across generator depth improve new-error and transition detection.

| Configuration | Step | Event heads |
|---|---|---|
| TokenDepth5 | Exp-3 within step | Same representation for both events |

Use layers 46-50 for Logic and 45-49 for Fact and Science. Each token uses a shared 5120 to 128 projection, learned depth positions and one four-head Transformer block (GELU, FFN 256, no dropout). Pool the last depth output with original within-step exponential weights. All three heads share the encoder. Step probabilities are detached in the recurrence. Shared projection uses BF16 on GPU.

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
| TokenDepth5 | 88.815 | 89.022 | 85.215 | 87.684 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| TokenDepth5 | 84.961 | 89.929 | 74.689 | 83.193 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 6 | [Metrics](result/Logic.json) |
| Factuality | 47 | 5 | [Metrics](result/Factuality.json) |
| Science | 47 | 1 | [Metrics](result/Science.json) |
