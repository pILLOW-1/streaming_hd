# Qwen trajectory reference shift

Do trajectory offsets explain unresolved versus recovered errors? Tilt the odds of the active share conditional on an earlier error. Preserve Step q and the probability of prior error history. All inputs come from the original WD 0.01 detector. Retrospective trajectory means are a diagnostic only.

| Arm | Added log odds |
|---|---|
| WD | None |
| Start | Subtract half of the second-step reference after step two |
| Center | Subtract half the past mean |
| Risk | Add half the past mean |
| Quiet | Subtract half the past mean weighted by squared recovered-or-clean probability |
| Shift | Add half the difference between the last observation and the mean |
| Support | Add half the previous observation |
| Revise | Center plus a quarter of the latest change |

| Parameter | Value |
|---|---|
| Training | None. Frozen WD 0.01 VAL scores, seed 43, separate domains |
| History | Ordered retained IDs only. Original text context preserved. Labels for metrics only |
| Evidence | Conditional unresolved logits clipped at probabilities 0.01 and 0.99. Past observations weighted by min(1, prior error mass / 0.2) |
| Shrinkage | Four zero-logit observations for Center, two for Quiet. Tilt clipped to [-3,3] |
| Decision | VAL only. Require +2 pp overall, +2.5 pp post and at most 0.5 pp pre loss on Prefix. No TEST |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Start | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Center | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Risk | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Quiet | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Shift | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Support | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Revise | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Start | 86.702 | 88.708 | 73.995 | 68.214 | 92.519 |
| Center | 86.372 | 89.074 | 72.226 | 67.359 | 92.006 |
| Risk | 86.940 | 88.620 | 73.792 | 69.139 | 92.456 |
| Quiet | 86.373 | 89.266 | 72.957 | 68.178 | 92.457 |
| Shift | 86.684 | 88.931 | 73.654 | 68.396 | 92.404 |
| Support | 86.972 | 88.665 | 73.915 | 69.137 | 92.404 |
| Revise | 86.115 | 88.977 | 71.327 | 66.666 | 91.666 |
