# E3 - head-specific linear token pooling

Test whether different token evidence is useful for new errors, corrections and re-entry.

| Configuration | Pool | Recurrence |
|---|---|---|
| E3 | Three independent 5120-d zero-initialized attention vectors. Within-step softmax on raw frozen tokens, no positional prior or MLP | Current-step filter, stop gradient on Step |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Optimizer | Adam, lr 0.001, decay 0.01 |
| Batch | Full shuffled trajectories targeting 256 positions with overflow |
| Loss | Marginal Step BCE + Prefix BCE |
| Schedule | 100 epochs maximum, patience 10 |
| Depth | 1 through 64 independently per Qwen domain |

Only ordered retained_original_step_ids participate on every split. Frozen token states retain original text context. Labels are targets only. Select by joint VAL mean AUROC, then AP and lower BCE. One frozen TEST per domain. Verify saved predictions, no additional replay. Previously inspected TEST split.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| E3 | 91.09 | 89.02 | 86.75 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| E3 | 85.76 | 89.93 | 77.82 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 40 | 10 | [Metrics](result/Logic.json) |
| Factuality | 47 | 5 | [Metrics](result/Factuality.json) |
| Science | 34 | 3 | [Metrics](result/Science.json) |
