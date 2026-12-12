# Error episode tracking on Qwen

Test whether an earlier onset provides information beyond current content and elapsed steps. This pilot measures persistence of one uninterrupted Prefix-positive run. It cannot identify individual semantic errors. Frozen generation uses original text. Use only ordered retained IDs for detector history and outputs. Gold labels define targets and oracle evaluation strata only.

| Arm | Logit |
|---|---|
| A | Current step linear score |
| B | Five log-distance bins |
| C | A plus B |
| D | C plus asymmetric dot product of independent 32-dimensional key and query projections |

| Setting | Value |
|---|---|
| Reference layers | Logic 48, Fact 47, Science 47, Math 47 and Multi-hop 48 |
| Split and training seeds | 43 and 42 |
| Training | Adam 0.001, WD 0.01, up to 100 epochs, patience 10, 1024 pairs |
| Target | For each onset and later position, all retained Prefix labels from onset to this position are one |
| Weighting | Equal positive and negative total weight at each exact training distance with both outcomes, preserving its frequency among eligible pairs |
| Selection | Highest exact-distance matched VAL AUROC, ties by lower BCE. No TEST |
| Diagnostics | Shuffle onset content across VAL trajectories at fixed query and distance. Substitute latest earlier upward crossing of saved Prefix probability at 0.5, use 0 before any crossing. Score on the same oracle evaluation pairs, report coverage. |

Logic, Fact and Science each use one RunPod GPU and all eligible pairs per epoch. Math and Multi-hop run on Cetus CPUs using the same four heads with uniform sampling without replacement of up to 65,536 eligible pairs per epoch. Each domain uses its own fixed reference layer and separate parameters. Validation includes every eligible onset and later retained step, including positions following a subsequent re-entry. Predictions remain private.

All 20 fits completed. Saved VAL predictions passed retained-position checks and independent AUROC calculations. [Full results](result/RESULTS.md)
