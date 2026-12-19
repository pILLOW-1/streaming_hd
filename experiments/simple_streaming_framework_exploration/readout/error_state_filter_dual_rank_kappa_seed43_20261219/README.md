# Dual Step ranking and conditional history supervision

Test whether ranking new errors against both negative groups improves Step while supervising history on Step-negative positions improves Prefix.

| Configuration | Step auxiliaries | Prefix auxiliary |
|---|---|---|
| DualRankKappa | Mean softplus of negative minus positive Step logits separately for 11 vs 00 and 11 vs 01 | Mean BCE of kappa against Prefix on Step negatives |

| Training parameter | Value |
|---|---|
| Model | Qwen, Logic 48, Fact 47, Science 47 |
| Split / fit seeds | 43 / 42 |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories to at least 256 positions, including final remainder |
| Objective | Step and Prefix BCE plus all three auxiliaries, unit weights. Skip empty groups. |
| Selection | Joint VAL mean AUROC, then AP, then lower BCE. At most 100 epochs, patience 10. |

Only ordered retained original step IDs enter the detector on each split. Original frozen token features, exp(3r) pooling and three linear heads. Stop Step gradients through the filter. Labels only define training targets and evaluation groups. Freeze before one TEST per domain, verify saved predictions. Additional replay waived. Previously inspected splits.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| DualRankKappa | 89.67 | 90.11 | 87.65 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| DualRankKappa | 86.22 | 90.47 | 77.47 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 3 | [Metrics](result/Logic.json) |
| Factuality | 47 | 5 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
