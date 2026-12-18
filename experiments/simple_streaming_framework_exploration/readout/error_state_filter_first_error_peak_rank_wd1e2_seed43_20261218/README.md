# First-error peak ranking

Does ranking the first error above the strongest earlier false alarm improve early detection?

| Configuration | Features | Training change |
|---|---|---|
| Peak | Current retained step, fixed exp(3r) pooling | Add softplus(max prior Step logit minus Step logit at the first retained Prefix positive). Inference is unchanged. |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Heads | Original three linear heads. Stop Step gradients in the filter. |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Mean Step BCE plus mean Prefix BCE plus ranking with weight 1. Average ranking over eligible trajectories in each batch. All-clean and first-position onset trajectories contribute BCE only. |
| Schedule | Up to 100 epochs, patience 10 |

Use ordered retained_original_step_ids on all splits. Frozen token states retain original text context. Labels are training targets or evaluation groups only. Select by mean VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Peak | 83.38 | 85.82 | 79.37 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Peak | 84.23 | 88.99 | 76.23 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 5 | [Metrics](result/Logic.json) |
| Factuality | 47 | 14 | [Metrics](result/Factuality.json) |
| Science | 47 | 12 | [Metrics](result/Science.json) |

[Saved score diagnostics](result/diagnostics.json) compare WD and peak ranking at matched positions. The win rate requires the first positive to strictly exceed all earlier Step scores. Recall and early alarms use each model’s VAL-selected Step threshold.
