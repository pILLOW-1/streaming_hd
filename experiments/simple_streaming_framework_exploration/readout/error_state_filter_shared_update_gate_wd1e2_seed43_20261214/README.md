# Error-state filter with a shared update gate
Can learned update speeds preserve state while allowing corrections and re-entry?

| Configuration | Event rates |
|---|---|
| WD 0.01 | Original independent sigmoids |
| Shared update gate | Both rates multiplied by the same learned current-step sigmoid |

| Training parameter | Setting |
|---|---|
| Domains | Qwen Logic, Fact and Science independently, layers 1–64 each |
| Initialization | All heads trained from scratch. Gate weights zero, bias logit(0.05) |
| History | Ordered retained_original_step_ids only. Original generator text. Labels are targets only |
| Features | Frozen exponential step pooling |
| Loss | Step and Prefix BCE. Step detached in recurrence, full gradients through both event rates and gate |
| Adam | lr 0.001, decay 0.01, seed 42, split 43 |
| Batch | Whole shuffled trajectories until at least 256 retained positions |
| Epochs | Up to 100, patience 10 |
| Selection | Joint VAL mean AUROC, mean AP, lower marginal BCE |
| Evaluation | Single frozen TEST per domain, saved-score verification. Extra replay waived by user |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step heads; shared update gate; stop-gradient; trajectory batch; weight decay 1e-2) | 91.84 | 90.23 | 85.73 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step heads; shared update gate; stop-gradient; trajectory batch; weight decay 1e-2) | 86.67 | 90.61 | 78.57 |
