# E3 duration-conditioned error-state filter

Can transition heads trained with previous gold run durations track recovery on unseen trajectories using only predicted history?

| Configuration | Inputs |
|---|---|
| WD 0.01 | Archived current-step filter |
| E3 | Add independent zero-initialized log1p age slopes to correction and re-entry. TRAIN ages count preceding consecutive unresolved or recovered retained positions. Recovery begins only after a previous positive Prefix. VAL and TEST use predicted conditional mean ages only. |

Predicted ages start at zero. For each nonempty destination, its age is one plus the previous age multiplied by the conditional probability of staying in the same state. A new Step error while unresolved preserves the run. Empty destinations have zero age.

| Training parameter | Setting |
|---|---|
| Domains | Qwen Logic, Fact and Science independently, 64 layers each |
| History | Only ordered retained_original_step_ids in each split. Frozen generator uses original text. TRAIN uses previous Prefix labels for duration only. No current label or evaluation label as input |
| Features | Fixed step exponential pooling, exponent 3 |
| Loss | Step BCE + Prefix BCE, Step detached in recurrence |
| Adam | lr 0.001, decay 0.01, training seed 42, split 43 |
| Batch | Complete shuffled trajectories until at least 256 retained positions |
| Epochs | Up to 100, patience 10 |
| Selection | Separate joint VAL mean AUROC, mean AP, lower marginal BCE per domain and arm |
| Evaluation | One frozen TEST per detector. Verify saved scores, original IDs and coverage. Additional replay waived by user |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step E3 duration; stop-gradient; trajectory batch; weight decay 1e-2) | 90.48 | 90.13 | 86.94 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step E3 duration; stop-gradient; trajectory batch; weight decay 1e-2) | 84.32 | 90.73 | 77.38 |
