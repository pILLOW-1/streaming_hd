# Transition exposure on Qwen

Can the predicted chance of carrying an unresolved error improve current-step ranking while keeping the damped Prefix update? The Step logit adds half asinh(8x). Prefix is the larger of the revised Step and the damped state.

| Configuration | Transition rates | Exposure x |
|---|---|---|
| WD | Original | None |
| HoldRecent | Half both | Previous damped state |
| HoldPeak | Half both | Previous WD peak |
| HoldCarry | Half both | Previous damped state times persistence |
| HoldRelative | Half both | Recent minus peak after transformation |
| ClearRecent | Half re-entry | Previous damped state |
| ClearPeak | Half re-entry | Previous WD peak |
| ClearCarry | Half re-entry | Previous damped state times persistence |
| ClearRelative | Half re-entry | Recent minus peak after transformation |

| Training parameter | Value |
|---|---|
| Training | None. Seed43 split, independent frozen WD 0.01 scores, archived VAL only. Local Math and Multi-hop, RunPod Logic, Fact and Science |
| History | Ordered retained original IDs. Generator context unchanged. Labels only for metrics |
| Reconstruction | Balance equation for re-entry. Zero below 1e-6 recovered mass. Original score reconstruction error below 0.001 required |
| Selection | Joint overall improvements, prioritizing Prefix. No TEST |
| Status | 5 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| HoldRecent | 94.347 | 89.331 | 84.130 | 81.080 | 93.621 |
| HoldPeak | 94.243 | 89.323 | 84.246 | 80.890 | 93.626 |
| HoldCarry | 94.381 | 89.312 | 84.018 | 81.265 | 93.619 |
| HoldRelative | 94.416 | 90.093 | 84.143 | 80.818 | 93.453 |
| ClearRecent | 94.390 | 89.329 | 84.013 | 81.197 | 93.613 |
| ClearPeak | 94.243 | 89.323 | 84.246 | 80.890 | 93.626 |
| ClearCarry | 94.396 | 89.273 | 83.657 | 81.361 | 93.604 |
| ClearRelative | 94.365 | 90.065 | 83.997 | 80.941 | 93.436 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| HoldRecent | 86.923 | 89.110 | 74.904 | 69.129 | 92.751 |
| HoldPeak | 86.923 | 89.114 | 74.911 | 69.129 | 92.752 |
| HoldCarry | 86.925 | 89.117 | 74.904 | 69.128 | 92.751 |
| HoldRelative | 86.925 | 89.125 | 74.904 | 69.128 | 92.744 |
| ClearRecent | 86.915 | 88.685 | 74.461 | 68.960 | 92.778 |
| ClearPeak | 86.916 | 88.696 | 74.544 | 68.959 | 92.780 |
| ClearCarry | 86.917 | 88.696 | 74.457 | 68.961 | 92.779 |
| ClearRelative | 86.917 | 88.708 | 74.457 | 68.961 | 92.775 |
