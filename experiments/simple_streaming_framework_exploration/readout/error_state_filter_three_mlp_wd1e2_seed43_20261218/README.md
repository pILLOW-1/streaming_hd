# Three independent MLP heads

Can nonlinear classifiers improve the fixed current-step representation?

| Configuration | Input | Heads |
|---|---|---|
| MLP | Frozen current-step exp(3r) pool | Separate 5120 to 512 to 1 MLPs with GELU, no dropout |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Step BCE plus Prefix BCE, detach Step in both state updates |
| Schedule | Up to 100 epochs, patience 10 |

Use only ordered retained_original_step_ids on all splits. Frozen token features keep original context. Labels are targets only. Select by joint mean VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| MLP | 90.20 | 89.79 | 85.98 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| MLP | 84.59 | 89.08 | 76.92 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 10 | [Metrics](result/Logic.json) |
| Factuality | 47 | 3 | [Metrics](result/Factuality.json) |
| Science | 47 | 8 | [Metrics](result/Science.json) |
