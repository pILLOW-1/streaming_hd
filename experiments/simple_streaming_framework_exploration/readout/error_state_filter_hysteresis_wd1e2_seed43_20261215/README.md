# Error-state filter with hysteresis

Preserve the previous unresolved share whenever the current step is compatible with it. Restrict changes to violations of learned bounds, then write new errors.

| Configuration | Update |
|---|---|
| WD 0.01 | Archived current-step transition heads |
| Hysteresis | Three linear sigmoid outputs q, l, v. Set u = l + (1-l)v. Project the previous unresolved mass p to [lM,uM] where M is the previous total unresolved and recovered mass. With g = stop-gradient(q), update p = g + (1-g) projected_p and M = g + (1-g) M. Initialize both at zero. |

| Parameter | Value |
|---|---|
| Model | Qwen, separate Logic, Factuality and Science detectors |
| Input | Frozen original text features, fixed exponential pooling with exponent 3 |
| History | Ordered retained_original_step_ids only, original IDs on predictions, labels only as targets in all splits |
| Training | Step BCE + Prefix BCE, Adam 0.001, weight decay 0.01, whole trajectories to at least 256 positions |
| Seeds | Split 43, training 42 |
| Selection | Layers 1-64, up to 100 epochs, patience 10. Joint VAL mean AUROC, then mean AP, then lower BCE |
| Evaluation | One frozen TEST per domain, independent checks from saved scores. Additional replay waived by direct user instruction |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 91.40 | 90.13 | 87.38 |
| Error-state filter (current-step hysteresis; stop-gradient; trajectory batch; weight decay 1e-2) | 91.81 | 90.13 | 86.79 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 86.19 | 90.59 | 77.53 |
| Error-state filter (current-step hysteresis; stop-gradient; trajectory batch; weight decay 1e-2) | 86.62 | 90.37 | 78.14 |
