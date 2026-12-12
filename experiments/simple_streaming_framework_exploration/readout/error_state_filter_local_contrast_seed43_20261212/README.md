# Local contrasts within each Qwen trajectory

Compare positive positions with nearby post-error negatives from the same trajectory to suppress differences in question difficulty. No cross-domain training. Use only ordered retained original IDs in the detector. Frozen generator features retain original context. Labels only define targets.

| Configuration | Additional TRAIN objective |
|---|---|
| Prefix | Prefix local ranking |
| Both | Step and Prefix local ranking |

| Parameter | Value |
|---|---|
| Training | From scratch, seed 42, split 43, Adam 0.001, weight decay 0.01 |
| Layer | Logic 48, Fact 47, Science 47 |
| Batch | Whole trajectories, target 256 retained steps |
| Loss | Original detached Step recurrence and marginal BCE plus 0.25 mean softplus of negative minus positive logit per eligible task |
| Pairs | Distance 1 through 8 in either direction. Negative requires earlier Prefix error. Skip empty sets |
| Selection | One checkpoint per domain and configuration, mean VAL AUROC then AP then negative BCE, patience 10 of 100 |
| Scope | TRAIN and VAL only, no TEST or inference replay |

All six VAL fits complete. Saved predictions verified against retained IDs and AUROC recomputed independently. No configuration cleared both tasks in all three domains.
