# Qwen error-state filter with Adam weight decay 0.1

Isolate the effect of increasing Adam weight decay from 0.01 to 0.1 at the original selected layers.

| Configuration | Minimum retained steps | Trajectories |
|---|---|---|
| CurrentStepFilterWD1e1 | 256 | Shuffle, allow overflow and a smaller final batch |

| Training parameter | Value |
|---|---|
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, LR 0.001, weight decay 0.1 |
| Input and heads | Current-step exponential pooling with exponent 3, three linear heads |
| Loss | Mean Step BCE plus mean Prefix BCE, Step detached in recurrence |
| Schedule | 100 epochs maximum, patience 10 |

Use ordered retained_original_step_ids for detection on all splits. Frozen token features retain original text context. Labels serve as targets only. Select by mean VAL AUROC, AP and lower BCE. Evaluate frozen TEST once. Independent replay waived by user instruction.

Status Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Weight decay | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| 0.01 | 91.404 | 90.126 | 87.380 | 89.637 |
| 0.1 | 91.381 | 89.565 | 86.687 | 89.211 |

## Prefix TEST AUROC (%)

| Weight decay | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| 0.01 | 86.191 | 90.588 | 77.535 | 84.771 |
| 0.1 | 84.852 | 89.897 | 75.084 | 83.278 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 8 | [Metrics](result/Logic.json) |
| Factuality | 47 | 14 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
