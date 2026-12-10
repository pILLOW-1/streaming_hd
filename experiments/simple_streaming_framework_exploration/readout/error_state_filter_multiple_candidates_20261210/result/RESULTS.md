## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| SourceCosine |  | 86.81 | 90.31 |  | 90.11 |
| SourceOnly |  | 86.81 | 90.31 |  | 90.11 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| SourceCosine |  | 76.26 | 85.58 |  | 90.54 |
| SourceOnly |  | 76.14 | 85.58 |  | 90.54 |

## Prefix after an error

TEST AUROC in percent. A_post compares all Prefix-positive positions with Prefix-negative positions that have a strictly earlier retained Prefix error. Resolution compares corrected and continuing errors only where the preceding retained Prefix is positive and the current Step is negative. Its score is one minus the predicted Prefix probability.

| Domain | Configuration | Selected layer | Epoch | Prefix A_post | Resolution AUROC | Corrected | Continuing |
|---|---|---:|---:|---:|---:|---:|---:|
| Factuality | SourceCosine | 47 | 8 | 72.99 | 71.62 | 151 | 1331 |
| Factuality | SourceOnly | 47 | 8 | 73.00 | 71.62 | 151 | 1331 |
| Logic | SourceCosine | 48 | 13 | 53.82 | 49.20 | 362 | 923 |
| Logic | SourceOnly | 48 | 13 | 53.83 | 49.21 | 362 | 923 |
| Science | SourceCosine | 50 | 2 | 64.11 | 57.60 | 2303 | 13408 |
| Science | SourceOnly | 50 | 2 | 64.12 | 57.59 | 2303 | 13408 |
