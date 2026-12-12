# Nonlinear token residuals on Qwen Logic and Fact

Check whether threshold interactions recover mistakes missed by linear residuals. Use one detector per domain. Starting from its frozen WD 0.01 Step and conditional persistence logits, learn corrections from the aligned 79 token statistics and their causal first differences. Reconstruct Prefix from updated Step and persistence. Original trajectory context retained in frozen scores.

| Configuration | Maximum tree depth |
|---|---|
| Reference | Original current-step heads |
| Shallow | 2 |
| Deep | 4 |

| Parameter | Setting |
|---|---|
| Split / tree seeds | 43 / 42 plus round index |
| Updates | 24 weighted least-squares Newton steps per head, shrinkage 0.1, Hessian floor 0.04, output clipped to ±2 |
| Minimum leaf | Larger of 64 and floor of 0.5% of eligible TRAIN steps |
| Supervision | Step logistic loss on all retained steps, conditional Prefix logistic loss on Step-negative positions only. No labels as inputs. |
| Selection | Fixed schedule. Report both on VAL. Original TRAIN projections and stored VAL anchor scores. No TEST. |

Only ordered retained IDs enter history. Original-text generator features. The first difference uses zero previous features at trajectory start. The conditional lower floor maps to zero.

All four fits verified on VAL. [Results](result/RESULTS.md).
