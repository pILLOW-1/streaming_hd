# History-conditioned state updates
Does within-trajectory deviation help preserve the unresolved or recovered state when no change is warranted?

| Configuration | Step | Transition rates |
|---|---|---|
| HistoryGate | Jointly trained from scratch, Logic 48, Factuality 47, Science 47 | Independent current-step sigmoids multiplied by a shared sigmoid of absolute deviation from the previous trajectory mean. Zero previous mean at the first step. |

| Training parameter | Value |
|---|---|
| Model | Qwen3.8-27B, separate detectors per domain |
| History | Only ordered retained_original_step_ids, original frozen generator context. Labels only for targets and metrics. |
| Event layers | Fixed to the same layer as Step, step_exp3 |
| Gate | Zero weights, bias logit(0.05) |
| Objective | Marginal Step and Prefix BCE, stop gradient on Step in the recurrence, recurrent gradients through p and omega |
| Optimizer | Adam 0.001, weight decay 0.01, seed 42, split 43 |
| Batches | Complete shuffled trajectories, 256 retained positions with overflow |
| Selection | Up to 100 epochs, patience 10. Joint VAL mean AUROC, AP, lower BCE. |
| TEST | Once after VAL epoch selection, verify saved predictions. Independent model replay waived by user. |

The superseded frozen-Step sweep was cancelled and excluded.

Status: 1/3 domain configurations verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| HistoryGate |  | 90.126 |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| HistoryGate |  | 93.191 |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| HistoryGate |  | 87.344 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| HistoryGate |  | 90.409 |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| HistoryGate |  | 95.226 |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| HistoryGate |  | 71.035 |  |
