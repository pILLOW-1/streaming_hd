# Result index

| Model | Domain | Configuration | Step AUROC | Prefix AUROC | Receipt |
|---|---|---|---:|---:|---|
| Qwen | Science | HaMI previous-state, trajectory batch | 86.59 | 73.74 | [Accepted](qwen_science.json) |

64 independently trained layers. Frozen selected layer 45, epoch 6. Saved predictions independently verified; no additional model replay. All four owned cards deleted. Original global-position-shuffle checkpoints are preserved and are a separate configuration.
