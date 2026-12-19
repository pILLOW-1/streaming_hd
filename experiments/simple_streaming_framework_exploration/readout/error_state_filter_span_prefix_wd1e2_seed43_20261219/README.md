# Qwen local window Step and prefix events

Test whether short error spans are easier to identify before averaging an entire step. Use the retained prefix for correction and re-entry.

| Configuration | Step | Event heads |
|---|---|---|
| SpanPrefix | Log-mean-exp of shared linear window logits at temperature 1 | E1 token exponential mean at rate 0.003 |

Use every stride-one window of widths 1, 4, 16, 64 and the full step, deduplicating widths and skipping oversized windows. Each window has equal weight. No window crosses a step boundary.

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
| SpanPrefix | 92.180 | 89.413 | 87.519 | 89.704 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 | 86.191 | 90.588 | 77.535 | 84.771 |
| SpanPrefix | 86.119 | 89.914 | 78.617 | 84.883 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 5 | [Metrics](result/Logic.json) |
| Factuality | 47 | 4 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
