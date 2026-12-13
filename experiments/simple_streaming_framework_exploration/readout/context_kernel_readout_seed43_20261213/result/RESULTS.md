# Qwen grouped TRAIN audit

Average AUROC change in pp against the matched WD checkpoint across three grouped TRAIN audits. Each cell gives overall / pre / post. Each Step and Carry readout is evaluated in isolation. A star denotes passing the corresponding development gate. No VAL or TEST inference.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current | +0.296 / +0.265 / +0.444 | +0.120 / +0.075 / +0.173 | +0.345 / +0.108 / +0.403 |
| Local | +0.160 / +0.159 / +0.215 | +0.027 / +0.037 / +0.023 | +0.261 / +0.140 / +0.292 |
| Context | +0.331 / +0.371 / +0.240 | +0.082 / +0.054 / +0.109 | +0.280 / +0.147 / +0.309 |
| Interaction | +0.048 / +0.177 / -0.349 | -0.280 / -0.262 / -0.300 | -0.122 / +0.436 / -0.256 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current | -0.013 / +0.019 / -0.280 | -0.045 / -0.000 / -0.319 | -0.204 / +0.102 / -0.345 |
| Local | -0.042 / +0.012 / -0.442 | -0.070 / -0.016 / -0.390 | -0.243 / +0.079 / -0.389 |
| Context | -0.013 / +0.066 / -0.601 | +0.005 / +0.039 / -0.216 | -0.152 / +0.129 / -0.271 |
| Interaction | -0.141 / -0.015 / -1.052 | -0.065 / -0.010 / -0.411 | -0.367 / +0.032 / -0.551 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Current | -0.327 | -0.276 | -0.404 |
| Local | -0.438 | -0.357 | -0.447 |
| Context | -0.597 | -0.168 | -0.329 |
| Interaction | -1.052 | -0.420 | -0.617 |

