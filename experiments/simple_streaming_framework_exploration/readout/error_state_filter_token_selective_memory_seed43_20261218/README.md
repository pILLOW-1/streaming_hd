# Qwen token-level selective memory

Test whether carrying historical token evidence across retained steps helps distinguish unresolved errors from recovery.

| Configuration | Step | Correction and re-entry |
|---|---|---|
| Token selective memory | Fixed exponential pooling within the step | Two independent scalar write gates on frozen token states and two linear readouts at step ends |

| Training parameter | Setting |
|---|---|
| Layer | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Initialization | Zero gate weights, bias -log(128), zero initial memories |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch | Shuffled complete trajectories, target 256 retained steps with overflow |
| Loss | Step BCE + Prefix BCE, detached Step probability in the filter |
| Schedule | Maximum 100 epochs, patience 10 |

Train all heads from scratch separately per domain. Use only ordered retained_original_step_ids in all splits. Frozen states include original text context. Preserve original step IDs. Labels are targets only. Reset memories at trajectory boundaries. Select the epoch by mean VAL AUROC, then AP and lower BCE. One frozen TEST evaluation, saved predictions checked independently. Additional model replay waived. This TEST set has been examined before.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Token selective memory | 91.60 | 90.23 | 87.38 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Token selective memory | 86.81 | 89.86 | 76.37 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 9 | [Metrics](result/Logic.json) |
| Factuality | 47 | 7 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
