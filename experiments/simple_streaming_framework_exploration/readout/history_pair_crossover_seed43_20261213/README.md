# History and current error ranking

Does a prior error peak distinguish current mistakes within the same history stratum or merely separate positions before and after an error? Split Step pairs by the history of both endpoints and trajectory identity. Scores depend only on predictions. Use earlier retained Prefix labels exclusively for metric strata. A first positive means no earlier positive Prefix on retained positions.

| Arm | Exposure added at half strength to Step log odds |
|---|---|
| WD | No change to either task |
| Past | Maximum earlier Prefix score H |
| Reverse | Negative H |
| Inclusive | Maximum of H and current score P |
| Record | Positive part of P minus H |
| Saturated | H exp(-H) |
| Local | Current P |
| Limited | Minimum of H and P |
| Rebound | Positive increase from previous P |

| Parameter | Value |
|---|---|
| Training | None. Frozen per-domain Qwen WD 0.01 predictions on VAL, seed43 split |
| History | Only ordered retained original IDs, unchanged generator text. No future or target inputs |
| Exposure | All P and H transformed by asinh(8x) before operations. Empty history is zero |
| Prefix | Same internal WD Step. Halve both transition rates, floor output at revised Step as in HoldPeak. Reconstruct re-entry by mass balance, zero below 1e-6 recovered mass, require original replay error below 0.001 |
| Evaluation | Overall Step and Prefix, then inspect pre and post. Same trajectory means same sample ID. Ties count half. No TEST |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Past | 94.243 | 89.323 | 84.246 | 80.890 | 93.626 |
| Reverse | 93.631 | 89.529 | 83.328 | 79.926 | 92.577 |
| Inclusive | 94.267 | 89.681 | 84.315 | 80.905 | 93.736 |
| Record | 94.413 | 90.072 | 84.345 | 80.687 | 93.451 |
| Saturated | 94.450 | 90.154 | 84.319 | 80.656 | 93.457 |
| Local | 94.330 | 89.687 | 84.121 | 81.116 | 93.734 |
| Limited | 94.314 | 89.347 | 84.068 | 81.105 | 93.626 |
| Rebound | 94.391 | 90.090 | 84.297 | 80.641 | 93.460 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Past | 86.923 | 89.114 | 74.911 | 69.129 | 92.752 |
| Reverse | 86.925 | 89.125 | 74.904 | 69.128 | 92.744 |
| Inclusive | 86.936 | 88.986 | 74.898 | 69.130 | 92.786 |
| Record | 86.930 | 89.059 | 74.895 | 69.129 | 92.777 |
| Saturated | 86.925 | 89.124 | 74.903 | 69.128 | 92.745 |
| Local | 86.936 | 88.984 | 74.892 | 69.130 | 92.786 |
| Limited | 86.923 | 89.113 | 74.904 | 69.129 | 92.752 |
| Rebound | 86.931 | 89.054 | 74.896 | 69.129 | 92.777 |
