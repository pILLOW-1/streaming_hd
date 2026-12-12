# Qwen depth agreement diagnostic

Do nearby depths disagree on the same errors? Compare fixed combinations of saved predictions within each domain. This measures complementarity only. Combining multiple checkpoints is outside the single-detector acceptance criterion.

| Configuration | Scores |
|---|---|
| WD | Original VAL-selected layer |
| Local | Mean probabilities within 2 layers of WD |
| Wide | Mean probabilities within 8 layers of WD |
| Late | Mean probabilities at layers 33 to 64 |
| Top | Mean probabilities of top 8 by joint VAL |
| Odds | Mean Step and conditional persistence logits on top 8, then recompose |
| Split | Separate top 8 by Step and Prefix VAL, average Step and conditional persistence, then recompose |

| Parameter | Setting |
|---|---|
| Source | Archived independent WD 0.01, trajectory batch 256, Adam 0.001, split 43, training seed 42 |
| History | Only retained_original_step_ids in order. Generator text unchanged. Labels only as targets and for validation |
| Selection | VAL only, same-split ranking is optimistic. No retraining, TEST or model replay. |

Completed for all five domains. [Results](result/RESULTS.md).
