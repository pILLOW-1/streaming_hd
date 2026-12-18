# History token retrieval

Test whether corrections and re-entry depend on earlier token evidence selected by the current step.

| Configuration | Pool | Recurrence |
|---|---|---|
| Retrieval | Step uses exp(3r). Each event uses independent 16-d queries from the current step and keys from all retained tokens through its end. Original values, scale 1/4. | Current-step filter, stop gradient on Step |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Optimizer | Adam, lr 0.001, decay 0.01 |
| Batch | Full shuffled trajectories targeting 256 positions with overflow |
| Loss | Marginal Step BCE + Prefix BCE |
| Schedule | 100 epochs maximum, patience 10 |
| Depth | 1 through 64 independently per Qwen domain |

Only ordered retained_original_step_ids participate on every split. Frozen token states retain original text context. Labels are targets only. Select by joint VAL mean AUROC, then AP and lower BCE. One frozen TEST per domain. Verify saved predictions, no additional replay. Previously inspected TEST split.

Status: Logic, Factuality accepted. Remaining domains pending.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Retrieval | 91.96 | 89.87 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Retrieval | 86.07 | 90.42 |  |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 46 | 11 | [Metrics](result/Logic.json) |
| Factuality | 47 | 5 | [Metrics](result/Factuality.json) |
