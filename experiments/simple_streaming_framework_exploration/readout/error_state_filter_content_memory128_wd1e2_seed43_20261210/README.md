# Low-rank error-content memory

Test whether the relation of the current step to unresolved or recovered content improves post-error Prefix ranking.

At each retained step, a learned projection maps the TRAIN-standardized pooled feature to a 128-dimensional content vector. The correction logit adds the inner product of its first 64 coordinates with the unresolved memory. The reentry logit adds the corresponding inner product of the last 64 coordinates with the recovered memory. The Step head reads the original pooled feature.

Both memories start at zero and hold conditional mean content. A new error writes the current vector to the unresolved state. Correction transfers earlier content to the recovered state, and reentry transfers it back. Each updated vector is the sum of incoming content weighted by transition probability, divided by the receiving state's probability, with zero content at zero mass. The Step probability is detached wherever it enters the scalar or vector update. The two event heads and the projection receive Prefix gradients through time.

| Configuration | Step input | Event inputs | Memory |
|---|---|---|---|
| ContentMemory128WD1e2 | Frozen step-exp pool | Current step plus a state-specific inner product | Conditional unresolved and recovered 128-dimensional means |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch | Complete shuffled trajectories, at least 256 retained steps when available |
| Epoch limit / patience | 100 / 10 |
| Objective | Step and marginal Prefix BCE; stop Step gradients through both recurrences |
| Input normalization | Fit on TRAIN retained steps separately for each domain and layer |
| Projection | 128 dimensions, separate 64-dimensional event comparison spaces, small nonzero initialization |

Evaluate Qwen Logic, Fact and Science. On every split first select ordered retained_original_step_ids, preserve original output IDs, and use label values only as targets. Search layers 1–64 independently per domain; select by mean VAL AUROC, mean AP, then lower BCE. Evaluate the frozen selection on TEST once. Report Step and Prefix and their pre/post decomposition from saved predictions.

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (low-rank error-content memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 86.31 | 91.48 |  | 89.52 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (low-rank error-content memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 65.72 | 77.86 |  | 81.10 |
