# Delta factorization on VAL

No setting met the joint target. Entries are optimistic per-task maxima across the screened candidates. The independently averaged predictions are diagnostics, with no claim that they form a coherent joint output. TEST was not run.

## Step VAL AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Control | | 84.35 | 94.42 | | 90.11 |
| Single Delta | | 84.34 | 94.49 | | 90.09 |
| Mean of five | | 84.37 | 94.69 | | 90.11 |

## Prefix VAL AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Control | | 74.05 | 86.70 | | 88.91 |
| Single Delta | | 74.90 | 86.25 | | 88.87 |
| Best screened | | 76.86 | 86.41 | | 89.53 |

See [per-domain results](index.json) for selected layers and AUROC decompositions in overall, pre, post order.
