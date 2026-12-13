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
| Local | -0.134 / +0.065 / -0.154 | -0.042 / +0.247 / -0.104 | -0.038 / +0.036 / -0.286 | +0.036 / +0.292 / -0.106 | -0.027 / +0.288 / -0.310 |
| Excursion | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Boundary | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Joint | -0.134 / +0.065 / -0.154 | -0.042 / +0.247 / -0.104 | -0.038 / +0.036 / -0.286 | +0.036 / +0.292 / -0.106 | -0.027 / +0.288 / -0.310 |
| Damp | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Anchor | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Quiet | -0.015 / -0.204 / +0.004 | -0.107 / -0.390 / -0.046 | +0.014 / -0.051 / +0.229 | -0.129 / -0.396 / +0.020 | -0.089 / -0.374 / +0.167 |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Local | +0.000 / +0.000 / +0.000 | +0.000 / -0.000 / +0.000 | -0.000 / -0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Excursion | -0.343 / -0.344 / -0.342 | -0.383 / -0.599 / -0.268 | -0.040 / -0.032 / -0.086 | -0.098 / -0.102 / -0.082 | -0.063 / +0.061 / -0.633 |
| Boundary | -0.390 / -0.306 / -0.415 | -0.383 / -0.284 / -0.435 | -0.064 / -0.065 / -0.061 | -0.097 / -0.042 / -0.306 | -0.028 / -0.026 / -0.036 |
| Joint | -0.742 / -0.694 / -0.756 | -0.799 / -0.930 / -0.730 | -0.109 / -0.100 / -0.163 | -0.217 / -0.160 / -0.432 | -0.084 / +0.041 / -0.664 |
| Damp | +0.306 / +0.223 / +0.330 | +0.285 / +0.210 / +0.325 | +0.047 / +0.052 / +0.019 | +0.060 / +0.025 / +0.191 | +0.021 / +0.021 / +0.020 |
| Anchor | +0.273 / +0.254 / +0.279 | +0.274 / +0.485 / +0.163 | +0.021 / +0.020 / +0.026 | +0.015 / +0.058 / -0.148 | +0.041 / -0.105 / +0.716 |
| Quiet | +0.517 / +0.426 / +0.544 | +0.483 / +0.646 / +0.397 | +0.064 / +0.070 / +0.029 | +0.051 / +0.074 / -0.035 | +0.061 / -0.083 / +0.730 |
