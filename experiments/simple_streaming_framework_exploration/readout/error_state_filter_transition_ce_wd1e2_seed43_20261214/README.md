# Error-state filter with transition cross-entropy

Can explicit supervision of the direction of a Prefix change improve discrimination after the first error?

| Configuration | Objective |
|---|---|
| WD 0.01 | Step BCE + Prefix BCE |
| Transition CE | WD 0.01 + unit-weight Break / Hold / Repair cross-entropy |

| Training parameter | Setting |
|---|---|
| Qwen domains | Logic, Fact, Science independently |
| Candidate layers | 1 through 64 per domain |
| Split / training seed | 43 / 42 |
| Pooling | Fixed exponential within the step |
| Heads | Current-step q, rho and eta. Stop gradient on q in both state and transition probabilities. |
| History | Ordered retained_original_step_ids only on all splits. The frozen generator saw the original text. Labels are targets only. |
| Batch | Whole trajectories until at least 256 retained steps, including overflow |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Epoch limit / patience | 100 / 10 |
| Selection | Joint VAL mean AUROC, then mean AP, then lower marginal BCE |
| Evaluation | One frozen TEST per domain. Saved predictions independently verified. Additional model replay waived. |

With previous unresolved and recovered probabilities p and w, Break has mass (1-p)q+(1-q)w eta. Repair has mass (1-q)p rho. Hold receives the remaining mass. The target is the signed change between consecutive retained Prefix labels with initial state zero. All three losses average over retained positions.

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.38 | 91.40 |  | 90.13 |
| Error-state filter (current-step heads; transition CE; stop-gradient; trajectory batch; weight decay 1e-2) |  | 86.46 | 91.23 |  | 90.13 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.53 | 86.19 |  | 90.59 |
| Error-state filter (current-step heads; transition CE; stop-gradient; trajectory batch; weight decay 1e-2) |  | 74.48 | 85.15 |  | 90.65 |
