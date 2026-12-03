Status: PARTIAL_INDEPENDENT_CPU_ACCEPTED.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Previous-state conditioned | | |91.19| |90.36|
| History-conditioned current-Step query | | || |90.19|

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Previous-state conditioned | | |84.88| |89.77|
| History-conditioned current-Step query | | || |90.06|

All reported domains passed independent saved-prediction, global VAL selection, threshold, ID/label/coverage and full Adam/RNG checks. Additional model replay was waived by direct human instruction. No mechanism conclusion from two domains and one seed.
