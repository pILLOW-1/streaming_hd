# Onset joint readout

Can one detector improve both tasks by using the existing current-channel Step correction with the H3 onset-history event heads? Keep the internal WD Step stream used by H3. Change only the final Step and Prefix reporting rule.

| Configuration | Step residual strength | Prefix |
|---|---:|---|
| WD | 0 | Original WD |
| H3 | 0 | Archived onset detector |
| HalfFloor | 0.5 | Floor H3 at revised Step |
| FullFloor | 1 | Floor H3 at revised Step |
| StrongFloor | 2 | Floor H3 at revised Step |
| HalfCarry | 0.5 | Recompose with H3 conditional carry |
| FullCarry | 1 | Recompose with H3 conditional carry |
| StrongCarry | 2 | Recompose with H3 conditional carry |
| FullOdds | 1 | Mean of H3 and FullCarry logits floored at revised Step |

| Parameter | Value |
|---|---|
| Training | None. Frozen H3 event heads and TRAIN ridge Step residual, one Qwen domain at a time |
| History | Retained original step IDs in order. Original generator context. Targets used for metrics only |
| Evaluation | Archived VAL only, separate overall Step and Prefix AUROC. Require both to improve over WD, prioritize Prefix, then inspect post and pre. No TEST |
| Status | 3 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |
| H3 | 94.423 | 90.108 | 84.354 |
| HalfFloor | 94.740 | 90.158 | 84.573 |
| FullFloor | 94.891 | 90.155 | 84.666 |
| StrongFloor | 95.038 | 90.108 | 84.705 |
| HalfCarry | 94.740 | 90.158 | 84.573 |
| FullCarry | 94.891 | 90.155 | 84.666 |
| StrongCarry | 95.038 | 90.108 | 84.705 |
| FullOdds | 94.891 | 90.155 | 84.666 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |
| H3 | 86.135 | 89.477 | 75.069 |
| HalfFloor | 86.213 | 89.506 | 75.069 |
| FullFloor | 86.250 | 89.497 | 75.056 |
| StrongFloor | 86.043 | 89.280 | 75.025 |
| HalfCarry | 86.257 | 89.521 | 75.153 |
| FullCarry | 86.244 | 89.503 | 75.200 |
| StrongCarry | 85.979 | 89.327 | 75.080 |
| FullOdds | 86.254 | 89.515 | 75.157 |
