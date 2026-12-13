# Online error-state revision from held-out TRAIN predictions

The old-error majority is poorly separated from recovered positions. Test whether the way new-error evidence disappears, persists or returns can correct the filter across trajectories.

| ID | Residual input |
|---|---|
| B | Frozen filter |
| T1 | Instantaneous Step and conditional persistence probabilities |
| T2 | T1 plus changes, age, deviation from the recent peak and running averages |
| T3 | T2 plus trajectory-relative ranks and their changes |

| Setting | Value |
|---|---|
| Data | Qwen seed 43. Independent Logic, Fact and Science. Ordered retained_original_step_ids only. Labels are targets only. |
| Development | Three existing TRAIN audit sets, seeds 4317 to 4319, with a new three-way question-family partition inside each audit. No predictions from the held family are used for fitting in its fold. Audit sets may overlap. |
| Model | Shallow boosted logistic residuals on Step and conditional old-error probability given no new error, depth 2, 40 rounds, learning rate 0.1, ridge 10 |
| Screen | Compare against matched frozen scores. Proceed only with positive mean TRAIN holdout post and cross-trajectory U/R changes. Require VAL overall and post gains before frozen TEST. |
| Evaluation | Reuse saved predictions. No additional base model inference. No labels enter causal features. |

Status: development screening complete. No frozen TEST result. [Development results](result/RESULTS.md)
