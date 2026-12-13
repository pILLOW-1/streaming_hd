# Qwen grouped TRAIN audit

Average AUROC change in pp against the matched WD checkpoint across three grouped TRAIN audits. Each cell gives overall / pre / post. Each Step and Carry readout is evaluated in isolation. A star denotes passing the corresponding development gate. No TEST inference. The last two tables are the separate VAL checks on the previously qualified Logic readouts.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Level1 | -0.470 / -0.681 / +0.280 | -0.314 / -0.622 / -0.014 | -0.102 / -1.016 / +0.117 |
| Delta1 | -0.839 / -0.948 / -0.425 | -0.444 / -0.778 / -0.117 | -0.240 / -1.141 / -0.024 |
| Level4 | -0.470 / -0.581 / -0.148 | -0.412 / -0.306 / -0.515 | -0.218 / -0.817 / -0.077 |
| Delta4 | -0.361 / -0.564 / +0.301 | -0.371 / -0.540 / -0.193 | -0.267 / -1.050 / -0.080 |
| Level16 | -0.714 / -0.714 / -0.669 | -0.396 / +0.023 / -0.820 | +0.054 / +0.193 / +0.018 |
| Delta16 | -0.780 / -0.920 / -0.335 | -0.162 / +0.120 / -0.453 | -0.024 / -0.350 / +0.050 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Level1 | -0.510 / -0.421 / -1.103 | -0.081 / -0.071 / -0.157 | -0.255 / -0.333 / -0.199 |
| Delta1 | -1.006 / -0.880 / -1.842 | -0.282 / -0.259 / -0.431 | -0.409 / -0.538 / -0.321 |
| Level4 | -0.295 / -0.227 / -0.715 | -0.124 / -0.142 / -0.041 | -0.177 / -0.222 / -0.139 |
| Delta4 | -0.644 / -0.594 / -0.968 | -0.281 / -0.318 / -0.117 | -0.310 / -0.531 / -0.170 |
| Level16 | -0.074 / -0.031 / -0.328 | -0.091 / -0.128 / +0.096 | -0.091 / -0.018 / -0.123 |
| Delta16 | -0.530 / -0.486 / -0.765 | -0.133 / -0.083 / -0.420 | -0.358 / -0.707 / -0.123 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Level1 | -0.907 | +0.017 | -0.128 |
| Delta1 | -1.878 | -0.459 | -0.331 |
| Level4 | -0.559 | +0.067 | -0.124 |
| Delta4 | -1.127 | -0.251 | -0.210 |
| Level16 | -0.213 | -0.009 | -0.121 |
| Delta16 | -1.029 | -0.442 | -0.180 |

## Logic VAL Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Within | +0.468 / +0.421 / +0.623 | | |
| Balanced | +0.405 / +0.393 / +0.445 | | |

## Logic VAL Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Within | -0.101 / -0.037 / -0.494 | | |
| Balanced | -0.139 / -0.058 / -0.631 | | |

