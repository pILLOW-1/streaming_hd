# Frozen Qwen VAL predictions

The clean subset excludes new errors from both sides. Each trajectory must contain both classes for the macro mean. The other three columns weight pairs equally.

| Domain | All | Same trajectory | Different trajectories | Trajectory mean | Eligible trajectories |
|---|---:|---:|---:|---:|---:|
| Math | 59.36 | 61.37 | 59.34 | 60.75 | 90 |
| Multi-hop | 72.42 | 68.82 | 72.51 | 61.96 | 44 |
| Logic | 59.11 | 62.15 | 59.02 | 51.10 | 28 |
| Factuality | 67.09 | 63.71 | 67.11 | 57.35 | 42 |
| Science | 64.61 | 54.56 | 64.80 | 49.75 | 121 |

## Step

AUROC / pre / post (%).

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Half | 79.06 / 83.58 / 78.61 | 92.37 / 92.37 / 92.37 | 94.10 / 95.17 / 90.54 | 89.56 / 90.65 / 88.58 | 83.12 / 84.49 / 82.82 |
| Full | 76.46 / 73.61 / 76.74 | 90.05 / 86.76 / 91.88 | 93.32 / 94.17 / 90.48 | 87.14 / 85.82 / 88.32 | 80.27 / 76.33 / 81.12 |

## Prefix

AUROC / pre / post (%).

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 68.59 / 97.85 / 59.95 | 92.52 / 97.81 / 72.69 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Half | 67.55 / 96.68 / 58.94 | 92.51 / 97.64 / 73.29 | 86.49 / 90.94 / 59.41 | 88.53 / 93.10 / 67.43 | 72.76 / 90.97 / 63.14 |
| Full | 64.66 / 91.91 / 56.62 | 91.74 / 96.64 / 73.41 | 85.75 / 90.25 / 58.40 | 87.27 / 91.43 / 68.07 | 68.62 / 85.57 / 59.66 |

Neither adjustment improves both tasks. [Full results and pair counts](index.json).
