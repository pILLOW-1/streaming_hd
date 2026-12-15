# Oracle duration, Qwen VAL

Privileged history only. AUROC in percent. E0 is a matched refit. Prefix pre and post share all positives and partition negatives by earlier positive Prefix history. Correction and re-entry use the preceding retained state U and R respectively, with current Step zero.

## Step

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 94.42 | 90.11 | 84.35 |
| E1 | 94.42 | 90.11 | 83.68 |
| E2 | 94.42 | 90.11 | 84.46 |
| E3 | 94.42 | 90.11 | 84.46 |
| E4 | 94.24 | 90.11 | 84.46 |

## Prefix

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 86.70 | 88.91 | 74.05 |
| E1 | 86.18 | 89.42 | 86.86 |
| E2 | 87.07 | 89.85 | 90.85 |
| E3 | 86.33 | 88.97 | 82.63 |
| E4 | 92.04 | 89.90 | 91.83 |

## Prefix A_pre

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 91.17 | 93.69 | 92.53 |
| E1 | 90.66 | 94.10 | 96.53 |
| E2 | 91.39 | 94.37 | 97.53 |
| E3 | 90.72 | 93.73 | 92.86 |
| E4 | 94.88 | 94.39 | 96.63 |

## Prefix A_post

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 59.51 | 66.79 | 64.28 |
| E1 | 58.86 | 67.81 | 81.75 |
| E2 | 60.77 | 68.94 | 87.32 |
| E3 | 59.55 | 66.97 | 77.22 |
| E4 | 74.72 | 69.11 | 89.29 |

## Correction

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 44.16 | 61.61 | 57.85 |
| E1 | 46.86 | 62.09 | 51.61 |
| E2 | 57.87 | 66.47 | 85.26 |
| E3 | 44.27 | 61.71 | 55.90 |
| E4 | 80.61 | 66.48 | 87.59 |

## Re-entry

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 59.28 | 49.22 | 57.88 |
| E1 | 59.93 | 50.97 | 51.78 |
| E2 | 56.22 | 53.08 | 56.58 |
| E3 | 63.61 | 50.13 | 73.89 |
| E4 | 61.00 | 53.61 | 72.93 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E0 | 13 | 8 | 3 |
| E1 | 13 | 8 | 27 |
| E2 | 13 | 8 | 25 |
| E3 | 13 | 8 | 25 |
| E4 | 65 | 8 | 25 |

Each arm selects its own epoch. E4 changes both the covariates and potentially the selected epoch. Nonzero age also reveals the prior state. E1 controls for that signal with binary indicators. These are diagnostic comparisons on the selection split, not deployable results.
