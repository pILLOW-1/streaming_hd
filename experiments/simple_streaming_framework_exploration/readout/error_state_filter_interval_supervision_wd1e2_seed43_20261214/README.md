# Interval supervision for error-state filtering

Can training the transition heads to propagate the state across multiple time scales improve post-error ranking without changing inference?

| Configuration | Training objective |
|---|---|
| WD 0.01 | Archived current-step filter with two marginal BCE terms |
| Interval | WD plus interval negative log likelihood with unit weight |

For every retained start i at or after the first positive Prefix, select the observed start and end entry of the product of transitions i+1 through i+d. The states are unresolved or recovered. Average negative log probabilities within each length d in {1,2,4,8,16,32}, then average nonempty lengths equally per batch. Empty batches contribute zero auxiliary loss. Stop gradients into Step from both the recurrence and interval loss.

| Training parameter | Setting |
|---|---|
| Domains | Qwen Logic, Fact and Science independently, 64 layers each |
| History | Only ordered retained_original_step_ids in each split. Frozen generator uses original text. Labels are targets only |
| Features | Fixed step exponential pooling, exponent 3 |
| Loss | Step BCE + Prefix BCE + interval loss, Step detached in recurrence |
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
| Error-state filter (current-step interval supervision; stop-gradient; trajectory batch; weight decay 1e-2) | 91.60 | 90.13 | 86.04 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step interval supervision; stop-gradient; trajectory batch; weight decay 1e-2) | 86.62 | 90.55 | 78.72 |
