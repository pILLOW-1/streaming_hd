# Does recovery ranking transfer between questions?

Fit a correction to the minimum-transition conditional log odds. Compare unresolved steps without a new error to recovered steps. All five original held-out TRAIN folds are split into disjoint question halves and swapped. Both halves use the same frozen upstream model that saw neither half during fitting.

| Configuration | Pairs |
|---|---|
| Cross | Different trajectories, sampled uniformly by trajectory |
| Within | Both states in the same trajectory |
| Both | Equal mean of the two fitted logit increments |

| Setting | Value |
|---|---|
| Models | Separate Qwen Logic, Fact and Science at 48, 47, 47. Existing VAL-selected depth, so this measures conditional stability only |
| Input | Retained positions in order, prior state masses, inferred net flow and age. No labels as input. Step fixed |
| Objective | Pairwise logistic offset, 12000 draws before exclusions, seed 743, L2 0.08, correction clipped to 2 then halved |
| Advance | Positive mean Prefix gain, pre at least -0.2 pp, post and cross-trajectory U/R each at least +0.5 pp on average and positive in at least four of five folds |
| Evaluation | Equal fold mean of changes in pp relative to WD. No VAL or TEST scoring |

Status: complete. [TRAIN results](result/RESULTS.md)
