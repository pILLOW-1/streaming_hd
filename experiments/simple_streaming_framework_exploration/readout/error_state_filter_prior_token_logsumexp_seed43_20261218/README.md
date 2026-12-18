# Step-weighted history retrieval

Test whether corrections and re-entry depend on earlier token evidence selected by the current step.

| Configuration | Pool | Recurrence |
|---|---|---|
| LogSumExp | Step uses exp(3r). Add beta times logsumexp of scaled 16-d query-key scores plus log detached Step error probability over strictly prior retained tokens to each event logit. Empty history contributes zero. Separate beta values start at zero. | Current-step filter, stop gradient on Step |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Optimizer | Adam, lr 0.001, decay 0.01 |
| Batch | Full shuffled trajectories targeting 256 positions with overflow |
| Loss | Marginal Step BCE + Prefix BCE |
| Schedule | 100 epochs maximum, patience 10 |
| Depth | Logic 48, Fact 47, Science 47 fixed |

Only ordered retained_original_step_ids participate on every split. Frozen token states retain original text context. Labels are targets only. Select by joint VAL mean AUROC, then AP and lower BCE. One frozen TEST per domain. Verify saved predictions, no additional replay. Previously inspected TEST split.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| LogSumExp | 91.40 | 90.13 | 87.38 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| LogSumExp | 86.03 | 90.64 | 75.80 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 13 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
