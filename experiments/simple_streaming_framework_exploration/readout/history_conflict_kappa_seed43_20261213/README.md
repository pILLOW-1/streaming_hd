# History conflict in the conditional Prefix probability

Test if errors can be detected even when past error counts favor the wrong ranking. Hold the original WD layer fixed to isolate the training objective. No new detector inputs or parameters.

| Configuration | Prefix ranking on kappa | Step ranking |
|---|---|---|
| WD (E0) | None, archived | None |
| E1 | Unresolved versus recovered | None |
| E2 | Equal earlier Step and Prefix counts | None |
| E3 | Positive has both counts no larger, one strictly lower | None |
| E4 | Same as E3 | New versus inherited with the E3 constraint |

| Training parameter | Setting |
|---|---|
| Data | Qwen, split 43. Logic L48, Fact and Science L47, frozen WD VAL depths. Each arm and domain trains independently from seed 42. |
| History | Original generator features. Select ordered retained_original_step_ids before fixed exponential pooling and recurrence. Labels only define training targets, pairs and metrics. |
| Objective | WD marginal BCE with Step detached in state updates. Add 0.3 Prefix and, for E4, 0.1 Step mean softplus negative logit margins. Prefix compares current Step-negative unresolved versus recovered after an earlier Prefix error. |
| Matching | Within whole-trajectory batches, retained position gap at most max(2, floor(earlier zero-based position / 4)). Prefer cross-trajectory pairs, fallback to within if none. Equal mass per ordered trajectory pair. Skip empty terms. |
| Training | Adam lr .001, weight decay .01. Shuffle whole trajectories to at least 256 positions. 100 epochs maximum, patience 10. |
| Selection | Highest VAL mean AUROC, then mean AP, then lower BCE. Exploratory VAL screen only. No TEST, generator replay or independent model replay. Verify stored predictions, IDs, labels and AUROC. |
| Status | 3 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| E1 | 94.423 | 90.108 | 84.354 |  |  |
| E2 | 94.609 | 90.168 | 84.354 |  |  |
| E3 | 94.609 | 90.108 | 84.354 |  |  |
| E4 | 93.310 | 90.014 | 83.875 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| E1 | 85.767 | 88.419 | 74.159 |  |  |
| E2 | 85.955 | 88.272 | 73.493 |  |  |
| E3 | 85.675 | 88.594 | 73.645 |  |  |
| E4 | 85.545 | 88.578 | 73.273 |  |  |
