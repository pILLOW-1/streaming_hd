# Error-state filter with gated delta with transition supervision

Test whether preventing the inversion of unresolved and recovered states improves post-error discrimination.

| Configuration | Transition probabilities |
|---|---|
| GatedDeltaAuxWD1e2 | rho = g(1-v), eta = gv, using current-step sigmoid heads |

| Parameter | Value |
|---|---|
| Model and domains | Qwen3.8-27B, Logic, Factuality, Science |
| Candidate layers | 1–64 per domain |
| Split / training seed | 43 / 42 |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch | Complete shuffled trajectories, minimum 256 supervised positions |
| Epochs / patience | 100 / 10 |
| Loss | Mean marginal BCE(q,Step) + mean marginal BCE(p,Prefix) over all retained positions in the batch. Add unit-weight mean BCE(g, Prefix changed) on Step=0 with earlier retained Prefix=1. Skip empty risk sets. |

Only ordered retained steps enter the detector. Step is detached in both state updates. Select by joint VAL AUROC, AP and lower marginal BCE. Evaluate frozen TEST once per domain and independently check saved scores.

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (gated delta with transition supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 85.70 | 91.60 |  | 90.13 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (gated delta with transition supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 75.67 | 86.74 |  | 90.73 |
