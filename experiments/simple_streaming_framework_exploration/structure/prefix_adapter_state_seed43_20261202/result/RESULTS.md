# Accepted results

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 |  | 90.36 |
| Simple Streaming (Prefix adapter only) |  |  | 90.98 |  | 90.07 |
| Simple Streaming (Prefix adapter + previous-state conditioned) |  |  | 91.00 |  | 89.84 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | 84.88 |  | 89.77 |
| Simple Streaming (Prefix adapter only) |  |  | 84.99 |  | 87.83 |
| Simple Streaming (Prefix adapter + previous-state conditioned) |  |  | 81.46 |  | 88.55 |
