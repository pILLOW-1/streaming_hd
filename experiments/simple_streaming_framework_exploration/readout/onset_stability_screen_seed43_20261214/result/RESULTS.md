# Qwen validation screen

Frozen Step predictions. Changes from WD in percentage points on reused VAL. No TEST access or candidate selection.

Each group uses the same retained positions as the archived state pair analysis. The old WD and Damp results agree within 0.000001 pp. Explicit onset enumeration and a causal prefix check passed on synthetic sequences.

## Step AUROC change

| Arm | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Damp | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Contrast | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Combined | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Constant | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Adaptive | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Reverse | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |

## Prefix AUROC change

| Arm | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Damp | +0.047 | +0.021 | +0.285 | +0.306 | +0.060 |
| Contrast | +0.075 | +0.033 | +0.248 | -0.461 | -0.025 |
| Combined | +0.114 | +0.053 | +0.528 | -0.225 | +0.030 |
| Constant | +0.265 | -0.032 | +0.455 | -0.139 | -0.001 |
| Adaptive | +0.105 | +0.042 | +0.445 | -0.278 | +0.002 |
| Reverse | -0.066 | -0.065 | -0.248 | +0.443 | -0.035 |

## Prefix pre change

| Arm | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Damp | +0.052 | +0.021 | +0.210 | +0.223 | +0.025 |
| Contrast | +0.049 | -0.093 | -0.100 | -0.283 | -0.019 |
| Combined | +0.093 | -0.074 | +0.106 | -0.071 | +0.008 |
| Constant | +0.166 | -0.138 | -0.017 | -0.115 | -0.032 |
| Adaptive | +0.085 | -0.091 | +0.054 | -0.097 | -0.005 |
| Reverse | -0.034 | +0.015 | +0.061 | +0.095 | -0.020 |

## Prefix post change

| Arm | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Damp | +0.019 | +0.020 | +0.325 | +0.330 | +0.191 |
| Contrast | +0.237 | +0.616 | +0.432 | -0.514 | -0.045 |
| Combined | +0.238 | +0.643 | +0.751 | -0.270 | +0.113 |
| Constant | +0.866 | +0.458 | +0.704 | -0.147 | +0.114 |
| Adaptive | +0.227 | +0.657 | +0.652 | -0.331 | +0.028 |
| Reverse | -0.255 | -0.435 | -0.411 | +0.545 | -0.091 |

## Prefix positive without new Step error vs recovered

| Arm | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Damp | +0.030 | +0.076 | +0.349 | +0.324 | +0.246 |
| Contrast | +0.159 | +0.522 | +0.244 | -0.719 | -0.119 |
| Combined | +0.170 | +0.609 | +0.583 | -0.491 | +0.090 |
| Constant | +0.671 | +0.351 | +0.508 | -0.363 | +0.019 |
| Adaptive | +0.154 | +0.588 | +0.477 | -0.553 | -0.027 |
| Reverse | -0.152 | -0.267 | -0.208 | +0.798 | +0.022 |

## New Step error vs recovered

| Arm | Logic | Factuality | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Damp | -0.083 | -0.226 | +0.055 | +0.419 | -0.262 |
| Contrast | +1.023 | +1.024 | +2.573 | +2.150 | +0.560 |
| Combined | +0.918 | +0.793 | +2.665 | +2.594 | +0.307 |
| Constant | +2.829 | +0.927 | +2.926 | +2.662 | +0.888 |
| Adaptive | +0.964 | +0.961 | +2.648 | +2.550 | +0.481 |
| Reverse | -1.284 | -1.170 | -2.722 | -2.732 | -1.011 |

The combined adjustment helps new-error comparisons in all five domains. Most post pairs involve positives without a new Step error. Their ranking deteriorates in Math. Constant onset weights beat predicted onset weights on Logic. Score contrasts cannot establish what hidden-state contrasts encode.
