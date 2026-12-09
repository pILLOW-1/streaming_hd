# Head-specific 64-layer scalar mixtures for the error-state filter

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

Test whether new errors, corrections and re-entry benefit from different generator depths. The reference uses the original single-layer current-step heads.

| Configuration | Input | Readouts | Added parameters |
|---|---|---|---:|
| Head-specific scalar mix | Fixed exponential step pools at layers 1 through 64 | Separate softmax layer weights for Step, correction and re-entry | 192 |

| Training parameter | Setting |
|---|---|
| Backbone and data | Frozen Qwen3.8-27B. Ordered retained original steps on all splits. Original frozen generator token features |
| Scaling | Per-layer scalar TRAIN mean and population standard deviation across retained steps and coordinates, denominator std + 1e-6 |
| Optimizer | Adam, LR 0.001, weight decay 0.0001, seed 42. All layer logits initialized to zero |
| Batch and objective | Complete shuffled trajectories to at least 256 retained steps. Mean Step BCE plus mean Prefix BCE, detach Step in recurrence |
| Selection | Corrected split seed 43, up to 100 epochs, patience 10. VAL mean AUROC, mean AP and lower marginal BCE break ties |

Evaluate one frozen selected epoch per domain on TEST and independently verify saved scores, coverage and IDs. Save the three selected layer-weight distributions.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (head-specific 64-layer scalar mix; stop-gradient; trajectory batch) |  | 87.24 | 92.26 |  | 89.41 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 68.38 | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (head-specific 64-layer scalar mix; stop-gradient; trajectory batch) |  | 77.28 | 86.34 |  | 89.76 |
