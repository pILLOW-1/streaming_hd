# Within-step weighted variance

Does token dispersion add new-error evidence beyond the weighted mean?

| Configuration | Features | Training change |
|---|---|---|
| Step variance | Current retained step, fixed exp(3r) pooling | Add u^T v to Step only. v is the elementwise weighted variance with the same normalized weights as the mean. Initialize u to zero. |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Heads | Linear Step on mean and variance. Linear events on mean only. Stop Step gradients in the filter. |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Mean Step BCE plus mean Prefix BCE |
| Schedule | Up to 100 epochs, patience 10 |

Use ordered retained_original_step_ids on all splits. Frozen token states retain original text context. Labels are training targets or evaluation groups only. Select by mean VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Step variance | 91.11 | 90.20 | 87.02 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Step variance | 85.82 | 90.52 | 77.41 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 13 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
