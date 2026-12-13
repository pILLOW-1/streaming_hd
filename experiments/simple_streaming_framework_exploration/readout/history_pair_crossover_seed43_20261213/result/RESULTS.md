# History pair crossover on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Past | 94.243 | 89.323 | 84.246 | 80.890 | 93.626 |
| Reverse | 93.631 | 89.529 | 83.328 | 79.926 | 92.577 |
| Inclusive | 94.267 | 89.681 | 84.315 | 80.905 | 93.736 |
| Record | 94.413 | 90.072 | 84.345 | 80.687 | 93.451 |
| Saturated | 94.450 | 90.154 | 84.319 | 80.656 | 93.457 |
| Local | 94.330 | 89.687 | 84.121 | 81.116 | 93.734 |
| Limited | 94.314 | 89.347 | 84.068 | 81.105 | 93.626 |
| Rebound | 94.391 | 90.090 | 84.297 | 80.641 | 93.460 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Past | 86.923 | 89.114 | 74.911 | 69.129 | 92.752 |
| Reverse | 86.925 | 89.125 | 74.904 | 69.128 | 92.744 |
| Inclusive | 86.936 | 88.986 | 74.898 | 69.130 | 92.786 |
| Record | 86.930 | 89.059 | 74.895 | 69.129 | 92.777 |
| Saturated | 86.925 | 89.124 | 74.903 | 69.128 | 92.745 |
| Local | 86.936 | 88.984 | 74.892 | 69.130 | 92.786 |
| Limited | 86.923 | 89.113 | 74.904 | 69.129 | 92.752 |
| Rebound | 86.931 | 89.054 | 74.896 | 69.129 | 92.777 |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Past | 96.185 | 94.904 | 93.422 | 94.633 | 97.412 |
| Reverse | 94.387 | 90.234 | 82.942 | 83.011 | 92.693 |
| Inclusive | 96.164 | 94.486 | 93.206 | 94.473 | 97.238 |
| Record | 95.710 | 92.828 | 89.598 | 90.354 | 95.499 |
| Saturated | 95.800 | 93.481 | 89.638 | 90.251 | 95.699 |
| Local | 96.109 | 94.423 | 92.509 | 94.077 | 97.219 |
| Limited | 96.133 | 94.844 | 92.737 | 94.242 | 97.391 |
| Rebound | 95.722 | 92.833 | 89.613 | 90.359 | 95.520 |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 | 97.852 | 97.810 |
| Past | 91.429 | 93.960 | 93.323 | 98.289 | 97.863 |
| Reverse | 91.433 | 93.997 | 93.331 | 98.293 | 97.865 |
| Inclusive | 91.433 | 93.713 | 93.248 | 98.280 | 97.853 |
| Record | 91.434 | 93.844 | 93.287 | 98.290 | 97.865 |
| Saturated | 91.433 | 93.993 | 93.330 | 98.293 | 97.865 |
| Local | 91.433 | 93.712 | 93.239 | 98.280 | 97.853 |
| Limited | 91.429 | 93.959 | 93.315 | 98.289 | 97.863 |
| Rebound | 91.433 | 93.835 | 93.286 | 98.289 | 97.865 |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Past | 87.751 | 84.323 | 82.263 | 79.513 | 91.519 |
| Reverse | 91.101 | 88.896 | 83.411 | 79.617 | 92.513 |
| Inclusive | 87.924 | 85.374 | 82.393 | 79.547 | 91.787 |
| Record | 90.078 | 87.601 | 83.210 | 79.718 | 92.311 |
| Saturated | 89.935 | 87.173 | 83.170 | 79.695 | 92.210 |
| Local | 88.383 | 85.443 | 82.308 | 79.818 | 91.794 |
| Limited | 88.231 | 84.422 | 82.195 | 79.789 | 91.530 |
| Rebound | 89.937 | 87.633 | 83.148 | 79.667 | 92.314 |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 | 59.946 | 72.693 |
| Past | 59.477 | 66.720 | 65.178 | 60.514 | 73.600 |
| Reverse | 59.465 | 66.611 | 65.163 | 60.512 | 73.557 |
| Inclusive | 59.545 | 67.137 | 65.199 | 60.518 | 73.798 |
| Record | 59.494 | 66.943 | 65.173 | 60.514 | 73.710 |
| Saturated | 59.465 | 66.621 | 65.163 | 60.512 | 73.561 |
| Local | 59.545 | 67.135 | 65.193 | 60.518 | 73.798 |
| Limited | 59.477 | 66.718 | 65.173 | 60.514 | 73.600 |
| Rebound | 59.508 | 66.957 | 65.176 | 60.514 | 73.710 |

## Step pair accounting for Past versus WD (pp)

The first split uses the negative endpoint only. The positive endpoint can have either history. Contributions of the two positive histories sum to the reported delta. The last two columns give the same total split by trajectory identity. The accounting uses all positive-negative pairs with half credit for ties.

| Domain | Negative history | Positive without history | Positive with history | Total | Same trajectory | Different trajectories |
|---|---|---:|---:|---:|---:|---:|
| Logic | Pre | -0.147 | +0.583 | +0.436 | +0.007 | +0.429 |
| Logic | Post | -1.746 | -0.491 | -2.238 | -0.021 | -2.216 |
| Factuality | Pre | -0.189 | +1.610 | +1.421 | +0.010 | +1.410 |
| Factuality | Post | -2.346 | -0.415 | -2.761 | -0.025 | -2.736 |
| Science | Pre | -0.117 | +3.650 | +3.533 | +0.012 | +3.522 |
| Science | Post | -0.795 | -0.101 | -0.895 | -0.015 | -0.880 |
| Math | Pre | -0.017 | +4.103 | +4.086 | +0.030 | +4.056 |
| Math | Post | -0.263 | +0.072 | -0.191 | -0.002 | -0.189 |
| Multi-hop | Pre | -0.034 | +1.686 | +1.652 | +0.009 | +1.643 |
| Multi-hop | Post | -0.628 | -0.050 | -0.678 | -0.005 | -0.673 |

## Both endpoints matched by history

Changes in Step AUROC within each pair type, in pp. Columns specify history for the positive and negative, in that order. These conditional differences have separate denominators.

| Domain | Pre/pre | Pre/post | Post/pre | Post/post |
|---|---:|---:|---:|---:|
| Logic | -0.448 | -5.336 | +0.866 | -0.730 |
| Factuality | -0.668 | -8.288 | +2.245 | -0.579 |
| Science | -1.582 | -10.736 | +3.942 | -0.109 |
| Math | -0.715 | -11.155 | +4.202 | +0.074 |
| Multi-hop | -0.204 | -3.778 | +2.022 | -0.060 |
