# Qwen Logic and Fact · Frozen 5% event rates
Does the same slowdown generalize beyond Science?

| Configuration | Correction and re-entry rates |
|---|---|
| WD | Original independent sigmoids |
| slow05 | Both multiplied by 0.05 |

| Training parameter | Setting |
|---|---|
| Fit | None. Split 43. Original exponential pooling and saved Step scores |
| Checkpoints | Logic L48 epoch 13, Fact L47 epoch 8. No reselection |
| History | Ordered retained_original_step_ids only, original generator text. Labels only for evaluation |
| Protocol | One fixed-rate TEST per domain. Check saved IDs and labels, pair counts and AUROC decomposition. Extra replay waived by user |
| Status | [Single TEST per domain accepted](result/README.md). Science reused from the archived evaluation. |

