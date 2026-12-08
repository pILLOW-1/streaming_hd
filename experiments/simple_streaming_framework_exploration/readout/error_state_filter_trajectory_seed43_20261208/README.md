# Error-state filter with whole-trajectory batches

An error can be corrected or become active again. Use the fixed exponential current-step representation to predict new errors and these two transitions. Keep separate probabilities for an unresolved error and for recovery after a past error.

| Configuration | Step | Prefix | Training objective |
|---|---|---|---|
| Fixed exponential (trajectory batch), published control | Linear head on the fixed Step pool | Conditional head on the fixed Prefix pool | Three-state cross entropy |
| Error-state filter (trajectory batch) | Linear head with previous-state and historical-similarity interaction | Causal transitions for correction and re-entry | Step BCE plus Prefix BCE |

The history score uses the unnormalized sum of earlier predicted Step probabilities weighted by exp(lambda times cosine similarity). The first history score is zero. Each complete original reasoning trajectory starts clean. Unsupervised intermediate steps participate in the recurrence. Only retained labeled positions contribute to the loss. All earlier predictions remain in the differentiation graph. The original fixed Prefix pool is unused. The experiment changes both readout and objective.

| Training parameter | Setting |
|---|---|
| Model and domains | Qwen3.8-27B, Logic, Factuality and Science |
| Features | Frozen same-layer original FP32 step_exp3 pool |
| Data and candidates | Corrected seed43 question-family split, 64 independent layers per domain |
| Batch | Shuffle complete trajectories, accumulate at least 256 supervised positions, keep overflow and the final short batch |
| Optimization | Adam, learning rate 0.001, weight decay 0.0001, seed 42, up to 100 epochs, patience 10 |
| Selection | Joint VAL mean Step/Prefix AUROC, then mean AP, then lower marginal BCE, following the whole-trajectory control |
| TEST | One frozen selected evaluation per domain after all 64 candidates, with independent saved-prediction checks |
| Resources | Existing feature volume, at most four GPUs, total at most USD 3.56/hour for one hour, immediate teardown |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 80.57 | 85.84 | 91.18 | 93.77 | 90.11 |
| Error-state filter (trajectory batch) |  | 83.04 | 86.94 |  | 88.67 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 65.34 | 77.67 | 85.03 | 91.02 | 89.14 |
| Error-state filter (trajectory batch) |  | 78.36 | 83.87 |  | 90.13 |
