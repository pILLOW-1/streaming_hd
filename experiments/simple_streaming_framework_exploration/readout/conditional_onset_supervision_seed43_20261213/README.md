# Direct supervision of error onset in H3

Can the correction head infer which positive segment is still active? Given unresolved status, the probability of continuation is the preceding Prefix probability times [1 - (1-q) rho] divided by current Prefix probability. The posterior for start j equals the start probability at j times all subsequent conditional continuation probabilities through t. Gold Prefix defines training targets only.

| Arm | Extra loss at positive positions |
|---|---|
| WD | Archived reference |
| H3 | Prior H3 at layer 47 |
| O1 | Local conditional start or continuation BCE |
| O2 | Negative log probability of exact onset divided by segment length so far |
| O3 | 0.1 times the exact onset negative log probability |

| Setting | Value |
|---|---|
| Inputs | Frozen Step L48 Logic and L47 Fact. H3 event features L47. Original text, ordered retained original IDs only |
| Training | Separate domains. Sum positive losses over all batch positions and divide by batch length. Add to marginal BCE. Full trajectories to 256 positions. Split 43, seed 42. Adam 0.001, WD 0.01 |
| Epoch | Joint VAL AUROC, then AP and lower BCE. Patience 10, maximum 100 epochs |
| Decision | VAL screen only. Require Prefix gains of 2 pp overall and 2.5 pp post, pre loss at most 0.5 pp vs WD before promotion |
| Status | 2 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 94.423 | 90.108 |
| H3 | 94.423 | 90.108 |
| O1 | 94.423 | 90.108 |
| O2 | 94.423 | 90.108 |
| O3 | 94.423 | 90.108 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact |
|---|---:|---:|
| WD | 86.702 | 88.909 |
| H3 | 86.135 | 89.477 |
| O1 | 85.878 | 89.239 |
| O2 | 85.860 | 89.315 |
| O3 | 85.902 | 89.395 |
