# Error-state filter with a retention loss (E2)
Can the filter retain an accurate Prefix judgment without delaying a real transition?

| Configuration | Objective |
|---|---|
| WD 0.01 | Step and Prefix BCE |
| E2 | WD plus squared confidence loss within stable runs |

| Training parameter | Setting |
|---|---|
| Domains | Qwen Logic, Fact and Science independently, layers 1–64 each |
| Initialization | All heads trained from scratch. No gate or acquisition loss |
| History | Ordered retained_original_step_ids only. Original generator text. Labels are targets only |
| Features | Frozen exponential step pooling |
| Loss | Both BCE terms plus retention with unit weight. Step detached in recurrence |
| Adam | lr 0.001, decay 0.01, seed 42, split 43 |
| Batch | Whole shuffled trajectories until at least 256 retained positions |
| Epochs | Up to 100, patience 10 |
| Selection | Joint VAL mean AUROC, mean AP, lower marginal BCE |
| Evaluation | Single frozen TEST per domain, saved-score verification. Extra replay waived by user |


For each whole trajectory in TRAIN, use gold Prefix targets to segment the loss from the first positive onward. Within each constant run, confidence is p for unresolved and 1-p for recovered. Penalize only drops below the detached running maximum of earlier confidence. Average squared drops over all noninitial positions within each run, then equally across eligible runs in the batch. Skip singleton runs and use zero for an empty set. Labels never enter the filter. VAL and TEST use the original recursion and metrics.

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step heads; E2 state retention; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.09 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step heads; E2 state retention; stop-gradient; trajectory batch; weight decay 1e-2) | 85.90 | 90.60 | 77.83 |
