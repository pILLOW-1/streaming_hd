# Within-step token transitions and prefix events

Do local changes help detect new errors while longer context helps track previous errors?

| Configuration | Features | Training change |
|---|---|---|
| Transition + prefix | Current retained step, fixed exp(3r) pooling | Step adds a zero-initialized linear term on weighted absolute adjacent token differences. Use original weights from token 2 onward without renormalization. Single-token steps contribute zero. |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Heads | Linear Step on mean and changes. Events use all retained tokens through this step with normalized exp(-0.003 × token lag), reset per trajectory. Stop Step gradients in the filter. |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Mean Step BCE plus mean Prefix BCE |
| Schedule | Up to 100 epochs, patience 10 |

Use ordered retained_original_step_ids on all splits. Frozen token states retain original text context. Labels are training targets or evaluation groups only. Select by mean VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Transition + prefix | 91.60 | 90.10 | 87.02 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Transition + prefix | 86.17 | 90.61 | 77.98 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 9 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
