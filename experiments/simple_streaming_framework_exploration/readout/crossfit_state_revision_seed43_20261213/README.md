# Cross-fitted temporal state correction

Learn when the error-state filter should revise its belief from trajectories excluded from the fitting of its three heads. Each domain has one independent detector. Temporary fold models are never ensembled.

| Configuration | Conditional persistence residual |
|---|---|
| WD | Original detector |
| CF1 | Shallow trees over current and previous predicted probabilities, peak and trend |
| CF2 | CF1 plus correction history and soft visits, elapsed time, and reversals |
| CF3 | CF2, with trajectory weights proportional to the inverse square root of length |

| Parameter | Setting |
|---|---|
| Base | WD 0.01, archived layer and epoch, Adam 0.001, training seed 42 |
| Fit | Five TRAIN family folds, seed 43. Full retained trajectories, batch target 256. |
| History | Original frozen generator text. Only retained_original_step_ids, in order. Labels are targets only. No trajectory length as input. |
| Residual | 40 boosted logistic trees, depth 2, rate 0.1 and ridge 10. Fit on Step-negative targets. No change to the frozen internal recurrence. |
| Step | Frozen Step and the previously saved independent ridge Step are reported separately. |
| Selection | VAL only. No new TEST unless the joint variant improves Step by at least 1 pp, Prefix by 2 pp, and both post-error metrics. |

Status: screening complete. [Validation results](result/RESULTS.md)
