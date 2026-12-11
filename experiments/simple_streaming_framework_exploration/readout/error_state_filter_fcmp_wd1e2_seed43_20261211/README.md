# FCMP trajectory-mean memory

The current-step error-state filter conditions its event heads on the current representation. FCMP adds a causal mean of previous retained step representations to each head.

| Configuration | Current read | Historical read |
|---|---|---|
| FCMPWD1e2 | Fixed exponential step representation | Mean of prior retained steps, with zero-initialized read weights |

| Parameter | Value |
|---|---|
| Model and domains | Qwen3.8-27B, Logic, Factuality, Science |
| Candidate layers | 1–64 per domain |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch | Complete shuffled trajectories, minimum 256 supervised positions |
| Epochs / patience | 100 / 10 |
| Loss | Marginal Step BCE + Prefix BCE with Step probability detached in both state transitions |

The memory resets to zero for each sequence of retained original step IDs. Use joint VAL AUROC, AP, and marginal BCE to select a layer and checkpoint. Evaluate frozen TEST once and independently verify saved predictions.

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (trajectory-mean memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 85.63 | 91.74 |  | 89.42 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (trajectory-mean memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 80.15 | 85.94 |  | 89.62 |
