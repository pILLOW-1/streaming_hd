# E1 | Prefix inputs for correction and re-entry

Does preceding context help distinguish unresolved from recovered errors?

| Configuration | Step | Correction and re-entry |
|---|---|---|
| WD 0.01 control | Current step | Current step |
| E1 | Current step | Exponentially pooled retained prefix including the current step |

| Parameter | Setting |
|---|---|
| Model and domains | Qwen3.8-27B, independent Logic, Factuality and Science |
| Pooling | Step exp(3 x normalized position), prefix exp(0.003 x retained token index) |
| History | Ordered retained_original_step_ids only on all splits. Frozen token states follow original text. Keep original position IDs. Labels only as targets. |
| Split and training seeds | 43 and 42 |
| Training | Adam 0.001, weight decay 0.01, whole trajectories to 256 positions, marginal Step and Prefix BCE, detached Step in recurrence |
| Selection | Layers 1-64, 100 epochs, patience 10. VAL mean AUROC, then mean AP, then lower marginal BCE |
| Evaluation | Single frozen TEST per domain. Verify saved predictions. No additional replay per user instruction. |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (prefix event heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.60 | 90.13 | 87.38 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (prefix event heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.63 | 90.53 | 78.60 |
