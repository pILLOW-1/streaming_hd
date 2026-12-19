# Qwen error-state filter with 512-position trajectory batches

Test whether larger batches improve the main filter while retaining complete trajectories.

| Configuration | Minimum retained steps | Trajectories |
|---|---|---|
| Trajectory512 | 512 | Shuffle, allow overflow and a smaller final batch |

| Training parameter | Value |
|---|---|
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, LR 0.001, weight decay 0.01 |
| Input and heads | Current-step exponential pooling with exponent 3, three linear heads |
| Loss | Mean Step BCE plus mean Prefix BCE, Step detached in recurrence |
| Schedule | 100 epochs maximum, patience 10 |

Use ordered retained_original_step_ids for detection on all splits. Frozen token features retain original text context. Labels serve as targets only. Select by mean VAL AUROC, AP and lower BCE. Evaluate frozen TEST once. Independent replay waived by user instruction.

Status Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Target steps | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| 128 | 91.268 | 89.878 | 86.794 | 89.313 |
| 256 | 91.404 | 90.126 | 87.380 | 89.637 |
| 512 | 91.526 | 90.337 | 87.335 | 89.733 |

## Prefix TEST AUROC (%)

| Target steps | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| 128 | 86.106 | 89.391 | 77.340 | 84.279 |
| 256 | 86.191 | 90.588 | 77.535 | 84.771 |
| 512 | 86.353 | 90.500 | 77.141 | 84.665 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 13 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 5 | [Metrics](result/Science.json) |
