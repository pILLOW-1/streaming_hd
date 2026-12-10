# DS and Gemma: current-step error-state filter

Each model/domain is independently fit. This extension preserves the original three current-step linear sigmoid heads, stop-gradient q in both transitions, full-trajectory gradients through p/omega, and marginal Step + Prefix BCE. The execution repair changes only PBS visibility, resource-based layer refill, and exact certified feature copies.

| Setting | Value |
|---|---|
| Step input | Native-source FP32 step_exp3, original retained-step IDs |
| Split / initialization seeds | 43 / 42 |
| Independent layers | DS 32; Gemma 60 |
| Optimizer | Adam, lr 0.001, weight decay 0.0001 |
| Batch | Shuffled complete trajectories, at least 256 supervised positions, overflow and final batch retained |
| Training | Maximum 100 epochs, patience 10 |
| Selection | Joint own-VAL mean AUROC, mean AP, lower marginal BCE |
| TEST | Selected checkpoint once per domain; independent saved-prediction verification, extra model replay waived |

Only independently accepted results appear below; blanks are unfinished. AUROC is reported in percent.

## Step TEST AUROC

| Model | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS | 86.17 | 88.19 | 92.02 | 86.69 | 84.99 |
| Gemma | 88.57 | 85.05 | 89.71 | 89.73 | 87.67 |

## Prefix TEST AUROC

| Model | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| DS | 89.57 | 93.29 | 94.55 | 89.82 | 79.51 |
| Gemma | 89.25 | 80.92 | 82.38 | 93.32 | 93.37 |
