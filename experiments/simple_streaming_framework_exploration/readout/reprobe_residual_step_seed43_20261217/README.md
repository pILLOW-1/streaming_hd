# Residual ReProbe Step on Qwen

Test whether within-step token interaction adds evidence to the fixed exponential Step readout. Both event heads still read the original pooled step.

| Arm | Residual input | Step logit |
|---|---|---|
| E1 | Mean encoded token | Original linear score plus residual |
| E2 | Mean encoded minus projected token | Original linear score plus residual |

| Parameter | Value |
|---|---|
| Logic / Fact / Science layer | 48 / 47 / 47 |
| Split / training seed | 43 / 42 |
| Adam original / branch LR | 0.001 / 0.0001 |
| Weight decay | 0.01 |
| Projection / attention / FFN | 128 / 4 heads, one layer / 256, GELU |
| Dropout / residual weights | 0.1 / zero initialization |
| Batch | Whole trajectories through 256 positions, except tail |
| Max epochs / patience | 100 / 10 |

Retained original step IDs define history and evaluation. Frozen token features retain original text context. Bidirectional attention stays within each retained step. Labels are targets only. Position Step and Prefix BCE, detached Step in recurrence. Each arm independently selects a joint epoch by mean VAL AUROC, AP then lower BCE. One frozen TEST evaluation per arm, no model replay. [Verified results](result/RESULTS.md) for Logic, Factuality, Science.
