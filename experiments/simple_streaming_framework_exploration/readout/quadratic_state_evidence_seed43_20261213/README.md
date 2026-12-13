# Quadratic error evidence

Check whether hidden-state coactivation carries information missed by linear scores. Fit a class contrast of second moments. Each trajectory has equal weight after centering the training target on eligible positions within the trajectory.

| Configuration | Vector before the quadratic form |
|---|---|
| Energy | Standardized hidden state |
| Angle | Unit-normalized standardized state |
| White | Cholesky whitening with mean diagonal regularization |
| Product | Unit-normalized elementwise product of adjacent retained steps |
| Transition | Unit-normalized difference from previous retained step |

| Setting | Value |
|---|---|
| Qwen | Independent Logic 48, Fact 47 and Science 47, prior VAL depths |
| Training | TRAIN standardization, clip at 5. Remove the diagonal self term to estimate score scale. Clip increments to 3 and multiply by 0.6 for Step, 0.35 for conditional carry on Step-negative targets |
| History | Ordered retained_original_step_ids only. Labels used as targets only. No access to future features |
| Evaluation | Existing grouped TRAIN audits 4317, 4318 and 4319, overlapping across repetitions. No VAL or TEST scoring |
| Gates | Step mean at least +0.30 pp and positive overall in each split with positive mean post. Carry mean overall positive, pre at least -0.2 pp, mean post and cross-trajectory U/R at least +0.5 pp and post positive each split |

Status: complete. [TRAIN audit](result/RESULTS.md)
