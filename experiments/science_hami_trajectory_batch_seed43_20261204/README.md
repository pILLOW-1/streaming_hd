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

Status: four-card independent layer queue running; no completed configuration or TEST result yet. Actual observed full epochs are approximately 5–10 seconds, versus the earlier 130–195 seconds. Sampling coverage is complete with no duplicates; per-epoch historical Step work fell from 22,212,869 to 304,236. This work reduction is not an end-to-end runtime claim.

Next-layer CPU input preparation overlaps GPU training on the same existing cards. Disposable container packs preserve every packed token bit, original gaps, lookup order and full Prefix pooling. A pure-CPU synthetic channel gate checks original-to-written values, retained-step pooling, gaps and lookup identities; previously validated GPU copying is reused. Each production pack records file hashes and signatures. Consumers wait for an in-progress owned producer rather than reread and recompute its input; original network and Cetus feature trees remain intact.

Step AUROC

| Configuration | Logic | Fact | Math | Science | Multi-hop |
|---|---|---|---|---|---|
| Streaming | | | | | |
| Best baseline | | | | | |
| HaMI previous-state, trajectory batch | | | | | |

Prefix AUROC

| Configuration | Logic | Fact | Math | Science | Multi-hop |
|---|---|---|---|---|---|
| Streaming | | | | | |
| Best baseline | | | | | |
| HaMI previous-state, trajectory batch | | | | | |
