# Directional evidence for error-state transitions
Can a relation that changes sign on swapping two steps improve both event estimates? Preserve Step and the entire WD 0.01 recurrence. Use the same selected layers and saved predictions.

| Variant | Event log odds adjustment |
|---|---|
| WD | None |
| Difference | Linear current minus previous |
| Signed (primary) | Antisymmetric bilinear form on adjacent representations |
| Reverse | Negative of signed evidence |
| Repair only | Signed on correction, no change to re-entry |

| Parameter | Value |
|---|---|
| Domains | Qwen Logic 48, Fact 47, Science 47. Independent fits |
| Histories | Original frozen text, ordered retained_original_step_ids only. First displacement zero. Labels only for targets and masks |
| Representation | Current WD exponential pool, TRAIN-centered PCA32 and unit length |
| Heads | Balanced logistic loss on TRAIN correction and re-entry risk sets separately, no intercept. RMS block scale, L2 coefficient 0.001, eight Newton steps |
| Evaluation | Seed 43 VAL only, no TEST or repeated WD inference. Reconstruct re-entry from saved marginal scores and correction. Zero if recovered coefficient below 1e-9. Verify original recurrence |
| Status | VAL completed. TEST not run. Compare overall, pre and post Prefix AUROC, event discrimination and unchanged Step |

[VAL results](result/README.md) and [offline oracle sensitivity](result/noise.md).

The primary signed update lowered mean overall Prefix by 0.05 pp and post by 0.19 pp. It did not reach the target. No promotion. The offline oracle exercise is exploratory and label-dependent. The worker depends on private retained inputs and archived scores. No raw data are included.
