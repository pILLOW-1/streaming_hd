# Sigmoid-gated delta error memory on the current-step error-state filter

Test whether direction-specific writes and transfers help distinguish new errors, corrections and reentries. The model processes only ordered retained original steps in every split and preserves the original prediction IDs. Labels are targets.

| Configuration | Input | Address | Memories |
|---|---|---|---|
| DeltaSigmoidMemoryWD1e2 | Fixed exponential step pool | TRAIN-standardized step features, learned unit key | Unresolved and recovered content, 32 dimensions each |

| Training parameter | Value |
|---|---|
| Split seed / fit seed | 43 / 42 |
| Optimizer | Adam, learning rate 0.001, weight decay 0.01 |
| Batch | Complete shuffled trajectories to at least 256 retained positions, including final remainder |
| Selection | 64 layers per domain, 100 epochs maximum, patience 10. Rank by mean VAL AUROC, mean AP and lower marginal BCE; frozen TEST once |
| Initialization | Original heads and a nonzero bias-free projection. Step overlap coefficient starts at zero. Both event gates are sigmoids of logits initialized at -4 |
| Objective | Sum of Step and Prefix marginal BCE averaged over retained positions |

With unit key k and previous vectors m and n, let x = kᵀm and z = kᵀn. Squared overlaps are x²/(‖m‖²+1e−8) and z²/(‖n‖²+1e−8). Add gamma times the first overlap to the Step logit. Multiply each original event probability by 1−lambda+lambda×overlap using its respective overlap and gate. The two gate logits and gamma use zero weight decay. All other parameters use 0.01.

Let g be the detached Step probability, rho the adjusted correction probability and eta the adjusted reentry probability. The original scalar recurrences use these probabilities. Transfer T = (1−g)(rho×x−eta×z); update m to m+k[g(1−x)−T] and n to n+kT. Both right-hand sides use the prior state. The vector n keeps recovered content through a new error, so in the unit-key scalar special case it need not equal the recovered probability.

Each epoch saves VAL gate values, correction and continuation counts, unresolved-address AUROC, adjusted and unmodulated correction AUROCs, Prefix ranking within accumulated errors and Step A_post. Diagnostics only use saved outputs from that epoch's VAL pass.

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (delta error memory, sigmoid gates; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.38 | 91.40 |  | 90.12 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (delta error memory, sigmoid gates; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.49 | 86.19 |  | 90.58 |
