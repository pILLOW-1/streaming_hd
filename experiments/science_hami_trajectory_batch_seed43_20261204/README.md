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

Status: preparing; no completed result.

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
