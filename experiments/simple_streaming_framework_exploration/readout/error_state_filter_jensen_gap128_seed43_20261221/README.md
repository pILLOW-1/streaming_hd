# Qwen error-state filter with nonlinear aggregation residuals

Test whether evidence lost to cancellation during fixed pooling is useful. With normalized Exp3 weights a, e = sum(a*h). All heads add a bias-free linear readout of sum(a*ReLU(Wh+b)) - ReLU(We+b). The projection is shared. All three residual readouts start at zero.

| Configuration | Projection width | Batch |
|---|---|---|
| Jensen128 | 128 | Complete shuffled trajectories to at least 256 positions, retain remainder |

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

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 0.01 | 91.404 | 90.126 | 87.380 | 89.637 |
| Jensen128 | 91.404 | 90.126 | 87.379 | 89.636 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 0.01 | 86.191 | 90.588 | 77.535 | 84.771 |
| Jensen128 | 86.027 | 90.589 | 77.545 | 84.720 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 13 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
