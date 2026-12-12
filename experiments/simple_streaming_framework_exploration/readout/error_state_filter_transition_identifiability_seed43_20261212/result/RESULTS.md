# Qwen transition diagnostics on VAL

Event AUROC (%). The score-change columns use the drop or rise in Prefix probability on identical risk sets. Inversion is the share with correction plus re-entry greater than one among identifiable Step-negative positions with positive history. It is a property of the update, not an observed label change.

| Domain | Recovery | Drop | Re-entry | Rise | Re-entry coverage | Inversion |
|---|---:|---:|---:|---:|---:|---:|
| Math | 46.50 | 50.92 | 56.56 | 50.17 | 24095 / 24096 | 99.71% |
| Multi-hop | 67.46 | 52.37 | 55.81 | 50.11 | 914 / 918 | 47.46% |
| Logic | 44.16 | 49.55 | 59.28 | 53.23 | 1275 / 1275 | 92.78% |
| Factuality | 61.61 | 42.40 | 49.22 | 51.97 | 330 / 330 | 0.25% |
| Science | 57.85 | 50.79 | 57.88 | 49.77 | 12054 / 12054 | 98.64% |

## Step

AUROC / pre / post (%).

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Slow | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Repair | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Return | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Fast | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |

## Prefix

AUROC / pre / post (%).

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 68.59 / 97.85 / 59.95 | 92.52 / 97.81 / 72.69 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Slow | 69.33 / 98.13 / 60.83 | 92.47 / 97.87 / 72.20 | 87.16 / 91.56 / 60.34 | 89.16 / 94.11 / 66.25 | 74.23 / 91.13 / 65.29 |
| Repair | 68.88 / 97.92 / 60.30 | 92.66 / 97.76 / 73.57 | 87.00 / 91.31 / 60.72 | 88.54 / 93.16 / 67.19 | 73.62 / 89.99 / 64.97 |
| Return | 69.23 / 98.22 / 60.66 | 92.28 / 97.88 / 71.32 | 86.74 / 91.27 / 59.13 | 89.30 / 94.30 / 66.22 | 74.86 / 93.79 / 64.85 |
| Fast | 67.69 / 97.51 / 58.88 | 92.45 / 97.66 / 72.95 | 86.18 / 90.71 / 58.62 | 88.77 / 93.49 / 66.97 | 73.39 / 93.63 / 62.68 |

[Counts, prediction fingerprints and reconstruction errors](index.json).
