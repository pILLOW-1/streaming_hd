Status: COMPLETE_INDEPENDENT_CPU_ACCEPTED.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Previous-state conditioned | 79.85 | 85.35 | 91.19 | 93.52 | 90.36 |
| History-conditioned current-Step query | | |91.17| |90.19|

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Previous-state conditioned | 61.61 | 75.82 | 84.88 | 90.49 | 89.77 |
| History-conditioned current-Step query | | |85.00| |90.06|

All reported domains passed independent saved-prediction, global VAL selection, threshold, ID/label/coverage and full Adam/RNG checks. Additional model replay was waived by direct human instruction. No mechanism conclusion from two domains and one seed.
