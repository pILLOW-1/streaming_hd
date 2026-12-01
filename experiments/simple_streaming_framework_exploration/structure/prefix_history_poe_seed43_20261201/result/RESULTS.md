# Accepted results

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (Prefix-only history PoE) | 79.53 |  | 90.44 | 93.52 | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (Prefix-only history PoE) | 61.34 |  | 84.04 | 90.78 | 89.00 |

## Fixed-positive-pool history diagnostics

History means an earlier retained Prefix label is1, excluding the current position. Keep all task positives; split only negatives by history. AUROC in percent, saved TEST predictions only.

| Domain | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|
| Logic | 93.34 | 84.94 | 92.58 | 54.05 |
| Factuality | 93.17 | 87.49 | 93.16 | 69.91 |
