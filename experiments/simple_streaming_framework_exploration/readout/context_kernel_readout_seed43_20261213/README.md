# Context-dependent hidden-state evidence

Can two similar steps have different error implications depending on their recent history? Test a single learned nonlinear increment inside a frozen error-state detector. Only TRAIN features define landmarks.

| Configuration | Kernel |
|---|---|
| Current | Exponential cosine with inverse temperature 2 |
| Local | Inverse temperature 4 |
| Context | Current and past cosine weighted 0.65 and 0.35, inverse temperature 2 |
| Interaction | Product of current and past cosine |

| Parameter | Setting |
|---|---|
| Data | Qwen Logic 48, Fact 47, Science 47. Independent domains. Retained original IDs only in order. Labels only for training targets and metrics |
| Input | Fit-only channel standardization clipped at 5, unit length. History sums normalized steps at lags 1, 2, 4 and 8 then normalizes |
| Fit | Nystrom features on up to 2048 landmarks with diagonal jitter 0.1. Ridge with penalty equal to mean Gram diagonal. Independent Step or Step-negative conditional carry, standardize fitted scores, clip at 3, logit gains 0.6 and 0.35 |
| Evaluation | Three overlapping family splits 4317 to 4319 on TRAIN, matched WD controls. No VAL or TEST. Step needs +0.5 pp mean, positive each split and mean post positive. Prefix needs +0.45 pp, pre loss at most 0.2, post and cross-trajectory separation gains at least 0.5 and post positive each split |

Status: complete. [TRAIN audit](result/RESULTS.md)
