# Qwen Science layer 47, diagnostic VAL AUROC (%)

All four probes target the preceding retained position at evaluation. The 39,227 pairs have 6,623 never-wrong, 2,969 fresh U, 17,032 persistent U, 2,885 fresh R and 9,718 persistent R targets. The archived WD score for U versus R is 64.29 on these targets. This comparison excludes never-wrong targets. It is not Prefix A_post.

Class probes use total U probability minus total R probability for state and the conditional fresh share within each state for age. Regression uses the difference of log-age predictions for state and negated log age for freshness. The same freshness scores rank correction or re-entry at the following retained position with Step zero. D2 and D3 see that position's content. The evaluation split also selects the epoch. No TEST.

## All eligible pairs

| Arm | Epoch | U vs R | Fresh U | Fresh R | Correction | Re-entry |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 1 | 63.13 | 59.11 | 66.67 | 56.53 | 68.05 |
| D2 | 1 | 61.95 | 57.52 | 66.58 | 56.39 | 68.39 |
| D3 | 1 | 60.88 | 59.24 | 66.09 | 57.38 | 67.52 |
| D4 | 1 | 59.14 | 55.73 | 60.96 | 54.11 | 61.01 |

## Same retained index and log2 length bins for both steps

| Arm | Epoch | U vs R | Fresh U | Fresh R | Correction | Re-entry |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 1 | 59.47 | 56.69 | 62.83 | 54.61 | 64.16 |
| D2 | 1 | 59.31 | 55.55 | 59.83 | 54.99 | 64.21 |
| D3 | 1 | 58.87 | 55.37 | 59.64 | 54.89 | 63.68 |
| D4 | 1 | 58.82 | 55.83 | 56.26 | 54.99 | 57.03 |

## Also same previous WD Prefix probability decile (fixed 0.1 bins)

| Arm | Epoch | U vs R | Fresh U | Fresh R | Correction | Re-entry |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 1 | 54.08 | 55.52 | 56.04 | 56.90 | 57.14 |
| D2 | 1 | 54.11 | 53.04 | 55.42 | 56.59 | 57.98 |
| D3 | 1 | 53.80 | 51.38 | 54.18 | 57.21 | 57.14 |
| D4 | 1 | 54.33 | 55.52 | 49.23 | 57.98 | 50.00 |

Matched AUROC pools positive-negative pairs within strata, weighting each pair equally. Different strata change which pairs qualify. This does not establish conditional independence or an online improvement.
