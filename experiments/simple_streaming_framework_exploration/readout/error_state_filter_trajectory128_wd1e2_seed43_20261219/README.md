# Qwen error-state filter with 128-position trajectory batches

Test whether more frequent updates improve the main filter while retaining complete trajectories.

| Configuration | Minimum retained steps | Trajectories |
|---|---|---|
| Trajectory128 | 128 | Shuffle, allow overflow and a smaller final batch |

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

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Trajectory128 | 91.27 | 89.88 | 86.79 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Trajectory128 | 86.11 | 89.39 | 77.34 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 6 | [Metrics](result/Logic.json) |
| Factuality | 47 | 3 | [Metrics](result/Factuality.json) |
| Science | 47 | 12 | [Metrics](result/Science.json) |
