# Previous state + current-Step input: accepted results

Updated-label question-family seed43, training seed42;64 independent layers per domain, joint VAL selection, one frozen TEST per domain. AUROC (%).

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **79.75** |  | 89.22 | 92.27 | 88.55 |
| Best baseline | **79.75** | **86.34** | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) |  |  | 90.44 | **93.52** | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | **91.19** |  | **90.36** |
| Simple Streaming (previous-state + current-Step input) |  |  | 91.17 |  | **90.36** |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | **67.72** |  | 83.96 | **91.64** | 88.89 |
| Best baseline | **67.72** | **73.98** | 83.96 | **91.64** | 89.05 |
| Simple Streaming (fixed exponential) |  |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | **84.88** |  | **89.77** |
| Simple Streaming (previous-state + current-Step input) |  |  | 83.64 |  | 89.21 |


## Selection and saved-prediction diagnostics

| Domain | Layer | Epoch | Step AP | Prefix AP | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logic | 49 | 3 | 20.56 | 47.43 | 93.50 | 85.96 | 91.23 | 55.77 |
| Factuality | 47 | 4 | 52.02 | 82.97 | 93.35 | 87.65 | 94.01 | 69.93 |

A_pre/A_post preserve the established fixed complete positive pool and earlier retained Prefix=1 negative-history rule. Exact N/U/R pair decompositions/counts are in the domain JSON. Overall Prefix AUROC is lower than the matched previous-state-only control in both domains; no causal mechanism or universal conclusion follows. No further model inference or replay.
