# Calibrate the competing new-error and unresolved probabilities

Separately ranked Step and persistence probabilities can have incompatible scales. Learn low-dimensional corrections on out-of-fold TRAIN predictions, independently in each domain. Retain original step ordering and exclude every unretained position. Labels define TRAIN targets and VAL metrics only.

| ID | Readout |
|---|---|
| Anchor | Ridge Step plus frozen conditional probability. In Science include the T2 and quarter-strength energy adjustment. |
| A | Calibrate the Step score with an affine logit transform |
| B | Calibrate Step and persistence separately |
| C | Condition Step on estimated prior state, persistence and current change |
| D | Condition both probabilities on state and change |
| E | As D, normalize for trajectory length in fitting |

| Parameter | Value |
|---|---|
| Domains | Qwen Logic, Fact and Science using saved scores and seed 43 |
| Inputs | Current and previous predictions, previous maximum and prior cumulative error probability. No gold state or full length at inference. |
| Estimator | Penalized binomial regression around identity, intercept included. Half correction strength and ridge 50. |
| Validation | Exploratory paired trajectory sensitivity. No TEST unless there is a consistent overall and post-error gain across domains. |

Numerical note. Logits use probabilities clipped to [1e-6, 1-1e-6] with exact 0 and 1 restored. Small Step AUROC changes after intercept and slope calibration can arise from ties.

Status: screening complete. [Validation results](result/RESULTS.md)
