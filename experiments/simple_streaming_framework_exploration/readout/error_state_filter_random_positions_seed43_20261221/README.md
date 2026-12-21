# Qwen error-state filter with random supervision batches

Test whether mixing supervision positions across trajectories improves generalization. Recompute each needed retained prefix with current weights and full event gradients. Only sampled positions enter both losses.

| Configuration | Batch size | Sampling |
|---|---|---|
| RandomPositions256 | 256 | Shuffle positions without replacement each epoch, retain final partial batch |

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

| Sampling | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Trajectory | 91.404 | 90.126 | 87.380 | 89.637 |
| RandomPositions256 | 91.023 | 90.378 | 87.389 | 89.597 |

## Prefix TEST AUROC (%)

| Sampling | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Trajectory | 86.191 | 90.588 | 77.535 | 84.771 |
| RandomPositions256 | 86.256 | 90.823 | 77.154 | 84.744 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 14 | [Metrics](result/Logic.json) |
| Factuality | 47 | 4 | [Metrics](result/Factuality.json) |
| Science | 47 | 17 | [Metrics](result/Science.json) |
