# Science HaMI trajectory batches

Motivation: global position shuffling repeatedly evaluates long histories from hundreds of trajectories per batch. Shuffle trajectories, retain consecutive supervised positions, and compute each unique visible historical Step once per optimizer update. Historical scores are recomputed after parameter updates. This changes sampling and is a new configuration initialized from seed 42; original checkpoints remain preserved.

| Configuration | Step | Prefix | Batch sampling |
|---|---|---|---|
| HaMI Step + previous-state conditioned, trajectory batch | Original HaMI | Original fixed exponential, detached predicted state | Shuffle trajectories each epoch, concatenate retained positions in original order, split 256 |

| Training parameter | Value |
|---|---|
| Dataset | Corrected Qwen seed43 Science |
| Layers | 1–64, independent fits |
| Seed / optimizer | 42 / Adam, lr 0.001, weight decay 0.0001 |
| Batch / epochs / patience | 256 positions / 100 / 10 |
| Loss | Original ordered three-state CE |
| History | Eval BN/dropout, fresh after each update; one unique history evaluation and causal rollout per batch |
| Selection / evaluation | Joint VAL ranking, selected frozen model TEST once; no additional replay |
| Compute | Existing four 4090s; existing approved time and cost cap; close immediately on completion |

Status: COMPLETE. All 64 layers trained, joint VAL selection frozen, TEST executed once, saved predictions independently accepted, all four cards deleted. See [result index](result/README.md).

Next-layer CPU input preparation overlaps GPU training on the same existing cards. Disposable container packs preserve every packed token bit, original gaps, lookup order and full Prefix pooling. A pure-CPU synthetic channel gate checks original-to-written values, retained-step pooling, gaps and lookup identities; previously validated GPU copying is reused. Each production pack records file hashes and signatures. Consumers wait for an in-progress owned producer rather than reread and recompute its input; original network and Cetus feature trees remain intact.

Step AUROC

| Configuration | Logic | Fact | Math | Science | Multi-hop |
|---|---|---|---|---|---|
| Streaming | 89.22 | 88.55 | 79.75 | | 92.27 |
| Best baseline | 90.28 | 88.55 | 79.75 | 86.34 | 92.27 |
| HaMI previous-state, trajectory batch | | | | 86.59 | |

Prefix AUROC

| Configuration | Logic | Fact | Math | Science | Multi-hop |
|---|---|---|---|---|---|
| Streaming | 83.96 | 88.89 | 67.72 | | 91.64 |
| Best baseline | 83.96 | 89.05 | 67.72 | 73.98 | 91.64 |
| HaMI previous-state, trajectory batch | | | | 73.74 | |

Reference values are reused from the accepted [framework tables](../simple_streaming_framework_exploration/README.md). Only Science was run for this sampling configuration. References use the original sampler, so comparisons are descriptive and do not isolate an architectural effect. Additional independent model replay was waived by direct human instruction.
