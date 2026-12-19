# Qwen error-state filter with within-step mean pooling

Test whether uniform token weights improve detection over the fixed exponential mean.

| Configuration | Minimum retained steps | Trajectories |
|---|---|---|
| MeanPoolWD1e2 | 256 | Shuffle, allow overflow and a smaller final batch |

| Training parameter | Value |
|---|---|
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, LR 0.001, weight decay 0.01 |
| Input and heads | Current-step arithmetic mean over valid tokens only, three linear heads |
| Loss | Mean Step BCE plus mean Prefix BCE, Step detached in recurrence |
| Schedule | 100 epochs maximum, patience 10 |

Use ordered retained_original_step_ids for detection on all splits. Frozen token features retain original text context. Labels serve as targets only. Select by mean VAL AUROC, AP and lower BCE. Evaluate frozen TEST once. Independent replay waived by user instruction.

Status Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Pooling | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Exp-3 | 91.404 | 90.126 | 87.380 | 89.637 |
| Mean | 92.458 | 89.653 | 86.705 | 89.605 |

## Prefix TEST AUROC (%)

| Pooling | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Exp-3 | 86.191 | 90.588 | 77.535 | 84.771 |
| Mean | 86.380 | 89.846 | 77.732 | 84.653 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 13 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
