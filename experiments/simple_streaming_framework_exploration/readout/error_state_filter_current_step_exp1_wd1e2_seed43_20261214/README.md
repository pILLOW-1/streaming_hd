# Error-state filter with flatter exponential pooling

Test whether placing more weight on early tokens improves discrimination between unresolved and recovered histories. All three linear heads see the same current step only. For n tokens use normalized exp(beta * linspace(0,1,n)) weights in FP32. A singleton gets unit weight.

| Configuration | Beta |
|---|---:|
| WD 0.01 reference | 3 |
| Exp-1 WD 0.01 | 1 |

| Training parameter | Setting |
|---|---|
| Domains | Qwen Logic, Fact and Science independently, 64 layers each |
| History | Ordered retained_original_step_ids only on each split. Generator sees original text. Labels are targets only |
| Inputs | Recompute from raw token features. No Exp-3 pool reuse |
| Loss | Step BCE + Prefix BCE, Step detached in recurrence |
| Adam | lr 0.001, decay 0.01, training seed 42, split 43 |
| Batch | Complete shuffled trajectories until at least 256 retained positions |
| Epochs | Up to 100, patience 10 |
| Selection | Joint VAL mean AUROC, mean AP, lower marginal BCE |
| Evaluation | One frozen TEST per domain. Check saved scores, IDs and coverage. Extra replay waived by user |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step Exp-1; stop-gradient; trajectory batch; weight decay 1e-2) | 92.22 | 90.07 | 87.21 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step Exp-1; stop-gradient; trajectory batch; weight decay 1e-2) | 86.24 | 90.24 | 77.73 |
