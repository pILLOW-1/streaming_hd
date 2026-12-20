# Joint Step and Prefix triplet ranking

Test whether optimizing the weaker shared margin while ranking the same inherited error in opposite directions improves both tasks.

| Configuration | Objective |
|---|---|
| JointTriplet | Original marginal BCE plus mean logsumexp(0, max(s_C-s_A, u_C-u_A), s_B-s_A, u_C-u_B) |

A is new error, B inherited error, C clean or recovered. s is the Step logit and u is the Prefix logit clipped in probability space at 1e-12. Use every within-batch triple, including across trajectories. Omit the auxiliary if any class is absent.

| Training parameter | Setting |
|---|---|
| Qwen fixed layer | Logic 48, Fact 47, Science 47 |
| Split and training seeds | 43 and 42 |
| Filter | Step exp3, three linear heads, stopped Step in both transitions |
| Optimizer | Adam, LR 0.001, WD 0.01 |
| Batch | Complete trajectories to at least 256 positions, final remainder kept |
| Triplet weight | 1 |
| Epoch cap and patience | 100 and 10 |

Use ordered retained_original_step_ids only on every split. Frozen generator features retain original context. Labels are targets and training group indicators only. Select jointly by VAL mean AUROC, mean AP, lower mean BCE. One frozen TEST per domain. Independently verify saved scores. Extra model replay waived by direct instruction. Previously inspected split.

Science resumed after a GPU memory limit using bounded_fit.py fit Science 47 0. Large batches accumulate exact first derivatives in blocks before the same optimizer update. The blocked loss and gradients were checked against enumeration. No triples were sampled or dropped.

The result index gives the AC weight, AC AUROC and remaining AUROC (AB for Step, BC for Prefix) in that order. All three are fractions.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| JointTriplet | 89.25 | 90.09 | 87.49 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| JointTriplet | 86.17 | 90.40 | 76.08 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 3 | [Metrics](result/Logic.json) |
| Factuality | 47 | 5 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
