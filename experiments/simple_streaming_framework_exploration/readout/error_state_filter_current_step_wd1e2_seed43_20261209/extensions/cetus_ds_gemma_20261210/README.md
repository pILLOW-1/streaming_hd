# DS and Gemma: current-step error-state filter, Adam weight decay 0.01

Each model/domain is independently fit. This extension preserves the original three current-step linear sigmoid heads, stop-gradient q in both transitions, full-trajectory gradients through p/omega, and marginal Step + Prefix BCE. This is an independent fresh-state run: only Adam weight decay changes from0.0001 to0.01; original checkpoints are retained and never resumed into this configuration.

| Setting | Value |
|---|---|
| Step input | Native-source FP32 step_exp3, original retained-step IDs |
| Split / initialization seeds | 43 / 42 |
| Independent layers | DS 32; Gemma 60 |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Shuffled complete trajectories, at least 256 supervised positions, overflow and final batch retained |
| Training | Maximum 100 epochs, patience 10 |
| Selection | Joint own-VAL mean AUROC, mean AP, lower marginal BCE |
| TEST | Selected checkpoint once per domain; independent saved-prediction verification, extra model replay waived |

Only independently accepted results appear below; blanks are unfinished. AUROC is reported in percent.

## Step TEST AUROC

| Model | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS | 85.83 | 87.22 | 91.30 | 86.01 | 85.74 |
| Gemma | 88.26 | 84.77 | 88.68 | 91.05 | 87.68 |

## Prefix TEST AUROC

| Model | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS | 89.36 | 92.81 | 94.16 | 89.71 | 80.32 |
| Gemma | 88.73 | 80.76 | 82.85 | 92.86 | 93.37 |
