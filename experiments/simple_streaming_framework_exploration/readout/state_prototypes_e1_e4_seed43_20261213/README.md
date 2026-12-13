# Cross-trajectory state prototypes on Qwen

Can the detector separate unresolved errors from recovered histories across trajectories after the first error?

| Variant | Readout | Output |
|---|---|---|
| E0 | Frozen current-step filter WD 0.01 | Archived Step and Prefix |
| E1 | Current step | U vs R probe |
| E2 | Current step, deviation from past mean and previous step | U vs R probe |
| E3 | E2 with conditional Prefix log-odds residual | Step fixed, Prefix revised |
| E4 | Four class-specific prototype sets C,N,U,R with Step and conditional Prefix residuals | Step and Prefix revised |

| Setting | Value |
|---|---|
| Domains | Logic, Factuality, Science trained separately |
| Base layers | 48, 47, 47 respectively |
| Candidate features | Base and offsets -4, +4 |
| History | Ordered retained_original_step_ids only. Strictly earlier mean and previous vector start at zero. Frozen generator uses original text. |
| Prototype head | Bias-free projection to 64, unit vectors, 8 per class, cosine log-mean-exp temperature 0.1 |
| Training | Adam 0.001, WD 0.01. Scalar residual gates start at zero, LR 0.05 without decay. Whole trajectories to at least 256 retained positions. |
| Seeds | Split and fit 43 |
| Targets | Labels only for supervision and measurement. N is a new error, U is unresolved without a new error, R recovered, C clean. U/R probes restrict to prior positive Prefix. |
| Loss | Equal class mass, equal trajectory mass inside class for prototype CE. E3/E4 add 0.25 times CE to Step and Prefix BCE. Prefix detaches Step. |
| Evaluation | Three TRAIN group folds for E1/E2 at anchor layer for 5 epochs. VAL selects layer and epoch using cross-trajectory U/R AUROC for probes and mean Step/Prefix AUROC for E3/E4. Cap 30, patience 6. Frozen TEST once. Independent saved-score check, no model replay by instruction. |

The frozen history stays unchanged. E3 and E4 adjust the conditional persistence logit with U minus R similarity. E4 adjusts the Step logit with N minus the mean similarity to C, U and R. Diagnostics do not produce marginal scores.

For the post-error diagnostic, U requires a previous positive Prefix, a negative current Step and a positive current Prefix. R requires a previous positive Prefix and a negative current Prefix. Count all U/R pairs from different trajectories with half credit for ties. The post-error decomposition retains all Prefix positives, even when there is no earlier observed positive.

The new feature layer is selected independently of the fixed filter. Its archived VAL and TEST predictions are reused. Only TRAIN probabilities are computed from the original checkpoint. Parameter updates use the detached Step probability in the Prefix output. The state recurrence does not consume the corrected outputs.

Status: 12/12 verified. [Results](result/RESULTS.md)
