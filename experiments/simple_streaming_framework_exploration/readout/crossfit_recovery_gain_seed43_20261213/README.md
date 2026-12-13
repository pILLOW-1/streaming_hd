# Learning when to retain history

Estimate logit corrections from lag contrasts and their interactions with predicted correction and historical risk. Check whether apparent coherence survives an independent question split.

| Arm | Revision |
|---|---|
| Step01 | Step capped at Prefix |
| Prefix01 | Prefix floored at Step |
| Both01 | Both scores, floor Prefix at revised Step |
| Step10 | Step, stronger penalty |
| Prefix10 | Prefix, stronger penalty |
| Both10 | Both, stronger penalty |

| Parameter | Value |
|---|---|
| Source | Separate Qwen Logic, Fact and Science frozen TRAIN out-of-fold predictions. Ordered retained_original_step_ids only. Labels only as targets |
| Independence | Within each of five held-out upstream folds, split question families in two and swap fit and evaluation. No VAL or TEST use |
| Model | Offset logistic regression with six Newton iterations. L2 0.01 or 0.10 on mean loss. Clip updates at 1.5. EMA rates 0.15 and 0.65 |
| Evaluation | Overall, pre, post, cross-trajectory separation and just-recovered negatives. Require positive Step and Prefix, better post and immediate recovery before promotion |

Status: complete. [TRAIN OOF results](result/RESULTS.md)
