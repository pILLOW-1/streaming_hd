# Reading correction at matched error duration
A correction may revisit a representation displaced by the preceding step. Can directional agreement add information beyond the latest change?

| Arm | Feature |
|---|---|
| control | Current exponential pool, unconditional ridge |
| matched_current | Current exponential pool |
| matched_open | First eight tokens |
| matched_change | Opening minus previous ending |
| return_only | Product of unit opening displacement and unit reverse previous displacement |
| return_joint | Matched change plus return, each block scaled by TRAIN RMS deviation |

| Parameter | Setting |
|---|---|
| Qwen | Logic 47, Fact 47, Science 34. Independent fits |
| Windows | Mean of up to eight tokens inside retained step. Missing earlier displacement is zero |
| Split | 43, ordered retained_original_step_ids only. Frozen generator original context |
| Risk set | Previous Prefix positive, current Step negative. Positive when current Prefix negative |
| Training | Ridge penalty equal to mean Gram diagonal. Except control, center TRAIN features and targets within exact previous positive run length for fitting. No age input at inference |
| Evaluation | VAL AUROC, within trajectory, within prior run length, jointly matched on duration and log2 bins for length and position. Pair weighted. No TEST or replay |
| Primary comparison | return_joint vs matched_change on age-matched AUROC. Compare matched_current vs control separately |
| Status | Complete VAL diagnostic, 18 scores. No layer or window sweep |

[Aggregate results](result/README.md)

Centering within TRAIN duration improved equal-duration AUROC for the current pool across all three domains, but lowered unstratified AUROC. The return feature did not improve consistently over the change alone. Neither result establishes downstream Prefix gains.

Science resumed only the joint fit after a memory failure, reusing the first five aggregate results and centering in chunks. Private token caches, per-position labels and predictions are excluded. The worker requires the existing private retained-token loader. The report compares counts with the previous private diagnostic.
