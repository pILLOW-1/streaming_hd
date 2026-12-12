# Associative Delta memory

Test whether separate read and write addresses help distinguish persistent errors from recovery. The generator saw original text. Only ordered retained steps enter the detector on each split. Labels serve only as targets and evaluation data.

| Configuration | Frozen heads | Added memory |
|---|---|---|
| Current-step WD 0.01 | Selected Qwen weights | None |
| Associative Delta | Same weights | 32 x 32, separate normalized queries and keys, tanh values, sigmoid writes |

Read before writing. Add three zero-initialized linear residuals to the frozen logits. Use the original scalar filter with detached Step probability. No auxiliary loss.

| Training parameter | Value |
|---|---|
| Logic, Fact, Science layers | 48, 47, 47 |
| Split and fit seeds | 43 and 42 |
| Adam learning rate and weight decay | 0.001 and 0.01 |
| Loss | Step and Prefix marginal BCE |
| Batch | Whole trajectories until at least 256 retained positions |
| Epochs and patience | 100 and 10 |
| Selection | Joint VAL mean AUROC, then AP, then lower BCE |
| Evaluation | One frozen TEST per domain, independent checks on saved predictions |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (associative Delta memory, frozen current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.34 | 91.41 |  | 90.14 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (associative Delta memory, frozen current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 78.29 | 86.21 |  | 90.62 |
