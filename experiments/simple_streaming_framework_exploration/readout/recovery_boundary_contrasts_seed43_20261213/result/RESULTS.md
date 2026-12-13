# Qwen grouped TRAIN audit

Average AUROC change in pp against the matched WD checkpoint across three grouped TRAIN audits. Each cell gives overall / pre / post. Each Step and Carry readout is evaluated in isolation. A star denotes passing the corresponding development gate. No VAL or TEST inference.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Pulse1 | -0.906 / -1.060 / -0.334 | -0.696 / -0.988 / -0.414 | -0.428 / -1.386 / -0.202 |
| Trace1 | -0.299 / -0.562 / +0.603 | -0.101 / -0.714 / +0.543 | +0.047 / -0.930 / +0.272 |
| Pulse4 | -0.763 / -1.047 / +0.207 | -0.719 / -0.816 / -0.617 | -0.520 / -1.455 / -0.300 |
| Trace4 | -0.408 / -0.516 / -0.057 | -0.243 / -0.400 / -0.062 | -0.109 / -0.601 / +0.008 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Pulse1 | -0.834 / -0.735 / -1.470 | -0.328 / -0.325 / -0.375 | -0.508 / -0.642 / -0.417 |
| Trace1 | -0.580 / -0.494 / -1.151 | -0.193 / -0.216 / -0.085 | -0.351 / -0.435 / -0.292 |
| Pulse4 | -0.741 / -0.675 / -1.183 | -0.348 / -0.370 / -0.268 | -0.486 / -0.724 / -0.329 |
| Trace4 | -0.098 / -0.085 / -0.188 | -0.054 / -0.050 / -0.108 | -0.060 / -0.134 / -0.010 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Pulse1 | -1.407 | -0.335 | -0.380 |
| Trace1 | -1.169 | +0.004 | -0.254 |
| Pulse4 | -1.241 | -0.159 | -0.315 |
| Trace4 | -0.245 | -0.024 | -0.008 |

