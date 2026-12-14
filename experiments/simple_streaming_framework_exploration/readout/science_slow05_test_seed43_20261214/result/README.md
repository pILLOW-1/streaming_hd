# Qwen Science TEST · 5% event rates

Frozen layer 47, epoch 3. Only the event heads were evaluated. Step scores came from the original archive. All positives were compared to negatives split by whether an earlier retained Prefix was positive. This is a post-hoc comparison on an existing benchmark.

## Step AUROC (%)

| Configuration | Science | Science pre | Science post |
|---|---:|---:|---:|
| WD | 87.38 | 91.60 | 86.20 |
| slow05 | 87.38 | 91.60 | 86.20 |
| Change (pp) | 0.00 | 0.00 | 0.00 |

## Prefix AUROC (%)

| Configuration | Science | Science pre | Science post |
|---|---:|---:|---:|
| WD | 77.53 | 94.65 | 64.85 |
| slow05 | 78.70 | 95.97 | 65.91 |
| Change (pp) | 1.17 | 1.32 | 1.06 |

