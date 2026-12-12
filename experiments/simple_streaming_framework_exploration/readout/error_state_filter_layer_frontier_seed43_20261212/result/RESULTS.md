# Single-layer VAL frontier

Each domain uses one detector and one layer for both tasks. Rows report AUROC / pre / post in percent. Unconstrained gives the checkpoint maximizing the smaller gain. Constrained also requires both pre metrics to hold and both post metrics to increase. Blank means no qualifying checkpoint. All variants use previously computed validation scores. No TEST evaluation.

[Full grid and layer indices](index.json)

## Step

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| WD 0.01 | 47a · 80.69 / 90.55 / 79.70 | 47a · 84.35 / 89.89 / 83.16 | 48a · 94.42 / 95.75 / 89.99 | 48a · 93.47 / 95.76 / 92.20 | 47a · 90.11 / 93.48 / 87.08 |
| Unconstrained | 47c · 81.09 / 94.29 / 79.77 | 47a · 84.35 / 89.89 / 83.16 | 48a · 94.42 / 95.75 / 89.99 | 48c · 93.62 / 97.39 / 91.53 | 47a · 90.11 / 93.48 / 87.08 |
| Constrained | 47c · 81.09 / 94.29 / 79.77 |  |  |  |  |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| WD 0.01 | 47a · 68.59 / 97.85 / 59.95 | 47a · 74.05 / 92.53 / 64.28 | 48a · 86.70 / 91.17 / 59.51 | 48a · 92.52 / 97.81 / 72.69 | 47a · 88.91 / 93.69 / 66.79 |
| Unconstrained | 47c · 69.06 / 98.26 / 60.43 | 47a · 74.05 / 92.53 / 64.28 | 48a · 86.70 / 91.17 / 59.51 | 48c · 92.56 / 97.84 / 72.79 | 47a · 88.91 / 93.69 / 66.79 |
| Constrained | 47c · 69.06 / 98.26 / 60.43 |  |  |  |  |
