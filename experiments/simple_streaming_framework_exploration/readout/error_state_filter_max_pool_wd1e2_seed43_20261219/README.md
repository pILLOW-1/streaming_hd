# Qwen error-state filter with within-step max pooling

Test whether coordinatewise token maxima preserve localized error evidence better than the fixed exponential mean.

| Configuration | Minimum retained steps | Trajectories |
|---|---|---|
| MaxPoolWD1e2 | 256 | Shuffle, allow overflow and a smaller final batch |

| Training parameter | Value |
|---|---|
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, LR 0.001, weight decay 0.01 |
| Input and heads | Current-step coordinatewise maxima over valid tokens only, three linear heads |
| Loss | Mean Step BCE plus mean Prefix BCE, Step detached in recurrence |
| Schedule | 100 epochs maximum, patience 10 |

Use ordered retained_original_step_ids for detection on all splits. Frozen token features retain original text context. Labels serve as targets only. Select by mean VAL AUROC, AP and lower BCE. Evaluate frozen TEST once. Independent replay waived by user instruction.

Status Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Pooling | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Exp-3 | 91.404 | 90.126 | 87.380 | 89.637 |
| Max | 91.616 | 87.880 | 85.859 | 88.451 |

## Prefix TEST AUROC (%)

| Pooling | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Exp-3 | 86.191 | 90.588 | 77.535 | 84.771 |
| Max | 85.271 | 88.472 | 74.692 | 82.812 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 22 | [Metrics](result/Logic.json) |
| Factuality | 47 | 7 | [Metrics](result/Factuality.json) |
| Science | 47 | 14 | [Metrics](result/Science.json) |
