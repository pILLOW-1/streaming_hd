# Bounded memory and relative Step evidence

Two independent modifications of Simple Streaming (fixed exponential). Hypotheses supplied by the researcher; no mechanism claim is assumed. A maximum stays in [0,1] and repeating the same evidence leaves it unchanged; additional larger predictions can still raise it. This experiment does not assume strict independence from error count or duration.

| Configuration | Step input | Conditional Prefix input | Status |
|---|---|---|---|
| BoundedMaxPrefix | e_t | [e_t; inclusive trajectory max q] | Independently CPU accepted |
| RelativeStepW3 | [e_t; e_t - previous-three sum / 3] | c_t | Independently CPU accepted |

The inclusive maximum uses current model predictions and ordinary autograd, resetting per trajectory. Native scalar heads are retained; the added maximum coefficient starts at zero. Relative history uses all original steps and zero padding at trajectory starts; its added weights start at zero. The configurations are independent, not combined.

| Training parameter | Value |
|---|---|
| Data | Corrected Qwen, whole-question random 6:2:2 seed43 |
| Candidates | Logic / Factuality, layers 1–64 |
| Batch | 256 shuffled supervised positions |
| Optimizer | Adam, lr 0.001, weight decay 0.0001 |
| Seed / epochs / patience | 42 / 100 / 10 |
| Selection | VAL mean Step/Prefix AUROC, then mean AP, then lower marginal BCE |
| Evaluation | Frozen selected checkpoint, TEST once per domain/configuration |

Original excluded-supervision steps remain causal history. Original source features and retained Prefix pooling are preserved. Layer fits and optimizer/RNG states are independent. Shared loading reduces I/O only. No additional model replay is required; independent acceptance uses saved arrays.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| BoundedMaxPrefix |  |  | 89.85 |  | 90.33 |
| RelativeStepW3 |  |  | 90.12 |  | 89.56 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| BoundedMaxPrefix |  |  | 83.26 |  | 87.50 |
| RelativeStepW3 |  |  | 84.07 |  | 88.83 |

All 256 independent fits and four frozen TEST evaluations passed saved-array CPU acceptance. Existing controls were not retrained. Missing cells remain unfinished.

This single-seed, two-domain run measures held-out detector AUROC. Aggregate results alone do not verify the proposed error-count/duration curves or establish a mechanism. The screenshots' predictions remain hypotheses.
