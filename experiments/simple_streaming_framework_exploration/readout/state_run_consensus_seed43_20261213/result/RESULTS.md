# Qwen VAL screen

AUROC change from WD in percentage points. Each cell shows overall / pre / post. No candidate met the development criteria. TEST remains unopened for these variants.

Math and Multi-hop informed the follow-up choices. These are exploratory comparisons on the same validation split.

## Carry versus recovered, WD

| Domain | Within AUROC | Across AUROC | Across carry pairs as % of post pairs | Across carry losses as % of post losses |
|---|---:|---:|---:|---:|
| Math | 61.405 | 59.355 | 91.805 | 93.160 |
| Science | 54.573 | 64.858 | 90.133 | 88.672 |
| Logic | 62.794 | 59.359 | 87.485 | 87.817 |
| Multi-hop | 68.993 | 72.658 | 86.747 | 86.858 |
| Factuality | 64.465 | 67.308 | 80.318 | 79.067 |

Carry positives have prior positive Prefix, current negative Step and positive Prefix. Negatives have prior positive Prefix and current negative Prefix. Other positive Prefix positions are included in overall post accounting. Ties count half.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Stable | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Fast | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Switch | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Decouple | -0.049 / -0.843 / +0.030 | -0.092 / -0.960 / +0.096 | -0.178 / -0.306 / +0.248 | -0.091 / -0.456 / +0.113 | -0.052 / -0.813 / +0.631 |
| Onset | -0.018 / -0.222 / +0.002 | -0.075 / -0.304 / -0.025 | -0.119 / -0.161 / +0.021 | -0.020 / -0.168 / +0.063 | +0.017 / -0.315 / +0.315 |
| Relative | +0.049 / +0.660 / -0.012 | -0.035 / +0.394 / -0.127 | -0.075 / -0.064 / -0.111 | +0.012 / -0.020 / +0.030 | -0.059 / -0.169 / +0.040 |
| FastRelative | +0.049 / +0.660 / -0.012 | -0.035 / +0.394 / -0.127 | -0.075 / -0.064 / -0.111 | +0.012 / -0.020 / +0.030 | -0.059 / -0.169 / +0.040 |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Stable | +0.661 / +0.527 / +0.701 | +0.678 / +0.855 / +0.585 | +0.170 / +0.270 / -0.439 | -0.015 / -0.022 / +0.012 | +0.075 / +0.205 / -0.528 |
| Fast | +0.368 / +0.307 / +0.386 | +0.409 / +0.487 / +0.368 | +0.110 / +0.162 / -0.210 | +0.029 / +0.012 / +0.093 | +0.072 / +0.152 / -0.299 |
| Switch | +0.586 / +0.473 / +0.619 | +0.608 / +0.817 / +0.497 | +0.139 / +0.231 / -0.423 | -0.023 / -0.017 / -0.046 | +0.083 / +0.217 / -0.535 |
| Decouple | +0.661 / +0.525 / +0.702 | +0.678 / +0.840 / +0.593 | +0.176 / +0.270 / -0.401 | -0.002 / -0.020 / +0.065 | +0.037 / +0.127 / -0.379 |
| Onset | +0.661 / +0.523 / +0.702 | +0.680 / +0.838 / +0.596 | +0.188 / +0.279 / -0.369 | +0.002 / -0.018 / +0.078 | +0.037 / +0.122 / -0.355 |
| Relative | +0.661 / +0.527 / +0.701 | +0.677 / +0.857 / +0.582 | +0.168 / +0.270 / -0.456 | -0.016 / -0.024 / +0.010 | +0.062 / +0.196 / -0.554 |
| FastRelative | +0.368 / +0.307 / +0.386 | +0.409 / +0.487 / +0.367 | +0.110 / +0.163 / -0.217 | +0.029 / +0.011 / +0.093 | +0.071 / +0.152 / -0.304 |
