# Oracle diagnosis on Qwen Science, layer 47

TRAIN and VAL only. Earlier gold Prefix labels locate the most recent change of state. These event AUROCs (%) require privileged history. No Step or Prefix detector is evaluated here.

## Correction

| Arm | Epoch | Science TRAIN | Science VAL | Science VAL, same age |
|---|---:|---:|---:|---:|
| E0 | 8 | 67.760 | 58.340 | 61.264 |
| E1 | 8 | 86.277 | 60.781 | 62.121 |
| E2 | 8 | 87.698 | 69.609 | 60.899 |
| E3 | 8 | 86.185 | 79.995 | 61.261 |
| E4 | 1 | 88.483 | 89.230 | 50.000 |
| E5 | 8 | 86.552 | 81.421 | 61.724 |
| negative_age |  |  | 89.230 | 50.000 |
| cosine |  |  | 71.388 | 54.355 |

| Age | Events | Eligible steps | Rate |
|---|---:|---:|---:|
| All | 2897 | 19049 | 15.21% |
| 1 | 1559 | 2789 | 55.90% |
| 2 or more | 1338 | 16260 | 8.23% |

## Re-entry

| Arm | Epoch | Science TRAIN | Science VAL | Science VAL, same age |
|---|---:|---:|---:|---:|
| E0 | 8 | 75.942 | 67.107 | 63.600 |
| E1 | 8 | 81.847 | 66.914 | 62.178 |
| E2 | 8 | 83.786 | 68.408 | 63.048 |
| E3 | 8 | 82.279 | 69.608 | 60.670 |
| E4 | 1 | 78.199 | 76.046 | 50.000 |
| E5 | 8 | 82.375 | 71.512 | 61.619 |
| negative_age |  |  | 76.046 | 50.000 |
| cosine |  |  | 61.273 | 50.754 |

| Age | Events | Eligible steps | Rate |
|---|---:|---:|---:|
| All | 2285 | 12054 | 18.96% |
| 1 | 1103 | 2708 | 40.73% |
| 2 or more | 1182 | 9346 | 12.65% |

Ages count retained steps since the last Prefix change strictly before the scored step. Age 1 is the first step after the transition. Only Step 0 positions with an unresolved or recovered prior state enter their corresponding risk sets. Same-age AUROC pools positive-negative pairs with exactly equal ages, weighting each pair equally. A time-only score ties by construction. The cosine control scores higher similarity as more likely to switch. Negative age scores earlier positions higher.

E0 reuses pinned scores from the transition shaping diagnostic. The remaining arms use separate fits. Independent rank counts check saved scores and a second label-only calculation checks time controls and pair counts. A state onset can differ from the origin of a particular semantic error.
