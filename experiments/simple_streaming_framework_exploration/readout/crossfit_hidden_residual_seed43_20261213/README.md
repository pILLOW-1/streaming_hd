# Hidden-state residuals after five-fold prediction

Can hidden channels explain the errors remaining after the detector has already read the current step? Fit a single regularized logit update on out-of-fold TRAIN residuals. The error of the frozen detector defines a target only during fitting.

| Configuration | Hidden feature for correcting the conditional old-error probability |
|---|---|
| R1 | Current channels |
| R2 | Causal average over recent steps |
| R3 | Difference between current channels and the average of earlier observations |
| R4 | Causal mean of squared standardized activations |
| Each with suffix | Use a quarter-strength conditional residual. Add the earlier T2 temporal correction in Science only. |

| Parameter | Setting |
|---|---|
| Domains | Separate Qwen detectors, fixed original layers and seed 43. Only ordered retained_original_step_ids. Frozen generator text. Labels used as targets only. |
| Targets | TRAIN Step residual and conditional persistence residual on Step-negative positions. Prediction from five disjoint out-of-fold sets. |
| Solver | One ridge-regularized Newton update. Penalty equal to the average diagonal curvature. Temper the logit changes by 0.5 and clip at two log odds. |
| Step | Current-channel residual shared across configurations. |
| Timing | Exponential average over retained steps with time constant 8. Each trajectory resets. |
| Evaluation | Use saved original VAL predictions, compare all ablations. No TEST unless Step gains at least 1 pp and Prefix gains 2 pp with post-error improvement. |

Status: screening complete. [Validation results](result/RESULTS.md)
