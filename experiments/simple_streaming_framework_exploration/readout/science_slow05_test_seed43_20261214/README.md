# Qwen Science · 5% event rates
Check whether the fixed validation slowdown generalizes to held-out trajectories.

| Arm | Rates |
|---|---|
| WD | Published independent sigmoids |
| slow05 | Multiply both WD rates by 0.05 before each update |

| Parameter | Setting |
|---|---|
| Source | Qwen Science split 43, WD 0.01 layer 47 epoch 3 |
| Training | None. Original exponential pool and frozen event weights, archived Step scores |
| History | Ordered retained_original_step_ids only. Original frozen generator text. Labels used only for evaluation |
| Evaluation | Single new fixed-rate TEST. All positives vs negatives split by prior retained positive Prefix. Verify saved IDs, labels, coverage and pair ranks. Extra replay waived by user |
| Status | [Single TEST accepted](result/README.md) |


