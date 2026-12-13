# Qwen grouped TRAIN audit

Average AUROC change in pp against the matched WD checkpoint across three grouped TRAIN audits. Each cell gives overall / pre / post. Each Step and Carry readout is evaluated in isolation. A star denotes passing the corresponding development gate. No VAL or TEST inference.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Global | +0.505 / +0.464 / +0.689 ★ | +0.021 / -0.111 / +0.158 | +0.181 / -0.135 / +0.261 |
| Within | +0.440 / +0.414 / +0.586 ★ | +0.055 / -0.278 / +0.419 | +0.186 / -0.328 / +0.331 |
| Balanced | +0.550 / +0.513 / +0.731 ★ | +0.123 / -0.158 / +0.446 | +0.128 / -0.136 / +0.221 |
| Change | +0.052 / -0.073 / +0.509 | -0.075 / -0.132 / +0.006 | +0.051 / -0.449 / +0.195 |
| Energy | +0.099 / +0.083 / +0.221 | -0.128 / -0.306 / +0.067 | +0.061 / -0.363 / +0.169 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Global | +0.066 / +0.050 / +0.111 | -0.029 / +0.020 / -0.336 | -0.221 / +0.095 / -0.369 |
| Within | +0.266 / +0.212 / +0.609 ★ | +0.054 / +0.100 / -0.218 | +0.146 / +0.262 / +0.091 |
| Balanced | +0.272 / +0.229 / +0.532 ★ | +0.060 / +0.089 / -0.127 | +0.064 / +0.160 / -0.027 |
| Change | -0.575 / -0.490 / -1.229 | -0.089 / -0.030 / -0.452 | -0.002 / -0.215 / +0.186 |
| Energy | +0.046 / +0.048 / +0.057 | -0.045 / +0.016 / -0.425 | -0.272 / -0.152 / -0.321 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Global | +0.041 | -0.292 | -0.427 |
| Within | +0.525 ★ | -0.048 | +0.094 |
| Balanced | +0.515 ★ | +0.041 | -0.003 |
| Change | -1.344 | -0.253 | +0.228 |
| Energy | +0.062 | -0.286 | -0.325 |

