# Predicted-state event supervision without marginal Prefix loss

Align training weights with the influence of each event on the current Prefix probability.

| Configuration | Features | Inference |
|---|---|---|
| Predicted | Fixed exp(3r) pooling within the current retained step, three linear heads | Original two-state filter using predicted probabilities only |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Optimizer | Adam, lr 0.001, decay 0.01 |
| Batch | Full shuffled trajectories targeting 256 positions with overflow |
| Loss | Sum Step BCE over all rows. Add correction BCE against 1-Prefix and re-entry BCE against Prefix weighted by detached (1-q_t)p_prev and (1-q_t)omega_prev respectively. No label masks. Divide total by all batch positions. No marginal Prefix BCE in training. |
| Schedule | 100 epochs maximum, patience 10 |
| Depth | Logic 48, Fact 47, Science 47 fixed |

Only ordered retained_original_step_ids participate on every split. Frozen token states retain original text context. Labels are targets only. Select by joint VAL mean AUROC, then AP and lower BCE. One frozen TEST per domain. Verify saved predictions, no additional replay. Previously inspected TEST split.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Predicted | 91.60 | 90.13 | 87.38 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Predicted | 85.49 | 90.30 | 77.26 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 9 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
