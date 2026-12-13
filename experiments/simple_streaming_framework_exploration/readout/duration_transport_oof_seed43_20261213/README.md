# Tracking the duration of unresolved and recovered states

Does the age distribution of an error add evidence beyond its current probability? Track separate mass in four age buckets (0, 1, 2, 3+). New errors and re-entry reset unresolved age. Correction resets recovery age. Reconcile each distribution with the frozen marginal after updating.

| Model | Inputs |
|---|---|
| WD | Frozen current-step filter |
| Event | Previous unresolved and recovered mass, correction and inferred re-entry rates |
| Duration | First three fractions of each conditional age distribution |
| Both | Event and Duration |
| Interact | Both and four age-zero interactions |

| Setting | Value |
|---|---|
| Domains | Qwen Logic, Fact and Science independently |
| Training | Five-fold TRAIN predictions, conditional logistic offset for Prefix when Step target is zero, ridge 100, no intercept |
| History | Ordered retained_original_step_ids only. No label inputs. Original positions verified. |
| Selection | Fixed WD layers 48, 47, 47. Diagnostic residual strengths 0.5 and 1.0. Science T2 uses the prior temporal plus energy conditional offset with half-strength adjustment. |
| Evaluation | VAL only. Step frozen. No new TEST or model replay. No model selection on TEST. |

Status: screening complete. [Validation results](result/RESULTS.md)
