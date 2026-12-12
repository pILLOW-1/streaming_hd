# Position prior for a single Qwen error-state filter

Test whether scores on trajectories at different stages are comparable. Calibrate the original conditional carry probability and new-error logit with TRAIN-only position priors. A position counts only ordered retained steps. No total length or future features are available. Frozen text and original IDs are unchanged.

| Configuration | Update |
|---|---|
| WD | Original current-step filter |
| Carry | Half log-odds offset for unresolved vs recovered among previous-error, no-new-error steps |
| Joint | Half offset to Step as well |
| Full | Full offsets for both |
| Reverse | Negative half offsets to check redundant timing evidence |
| Remove drift | Divide carry odds by square root of retained position after the first step |
| Weak drift | Divide carry odds by fourth root of retained position |

| Training parameter | Setting |
|---|---|
| Source | Archived WD 0.01 filter, seed 42, split 43, one detector per domain |
| Calibration | Floor of twice log2 of one-based position. Shrink each bin toward domain TRAIN prevalence with 256 pseudo-observations. Labels are targets only |
| Protocol | Frozen VAL predictions only. No model replay or TEST. No fixed checkpoint changes |

Completed for all five domains. [Results](result/RESULTS.md).
