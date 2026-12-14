# Qwen correction readout on VAL

A correction is a transition from positive to negative Prefix on a Step-negative position. Each control uses the same retained positions in its domain. No TEST, no repeated inference. These are event diagnostics only.

## All eligible pairs (%)

| Probe | Logic | Fact | Science |
|---|---:|---:|---:|
| control | 54.48 | 58.29 | 61.23 |
| matched_current | 54.12 | 51.11 | 57.47 |
| matched_open | 51.89 | 51.06 | 56.48 |
| matched_change | 50.59 | 50.00 | 52.72 |
| return_only | 53.72 | 48.83 | 49.89 |
| return_joint | 52.23 | 49.92 | 52.38 |

## Equal previous error duration (%)

| Probe | Logic | Fact | Science |
|---|---:|---:|---:|
| control | 49.96 | 48.44 | 56.55 |
| matched_current | 52.34 | 59.09 | 60.65 |
| matched_open | 48.80 | 61.67 | 60.44 |
| matched_change | 45.08 | 54.28 | 54.77 |
| return_only | 51.58 | 50.91 | 51.12 |
| return_joint | 46.54 | 54.52 | 54.42 |

## Equal duration and binned length and position (%)

| Probe | Logic | Fact | Science |
|---|---:|---:|---:|
| control | 47.92 | 52.55 | 54.75 |
| matched_current | 47.92 | 57.45 | 57.23 |
| matched_open | 46.13 | 57.94 | 57.27 |
| matched_change | 43.95 | 49.12 | 53.03 |
| return_only | 52.83 | 52.01 | 50.67 |
| return_joint | 47.87 | 50.29 | 53.03 |

## Within trajectory (%)

| Probe | Logic | Fact | Science |
|---|---:|---:|---:|
| control | 52.89 | 61.63 | 51.89 |
| matched_current | 52.63 | 52.71 | 50.84 |
| matched_open | 50.28 | 51.24 | 51.27 |
| matched_change | 49.39 | 39.16 | 50.14 |
| return_only | 47.00 | 52.26 | 49.57 |
| return_joint | 48.85 | 42.55 | 49.91 |

Only aggregate scores and row counts were retained. No paired confidence intervals. VAL has been reused for exploration. The matched comparison reweights eligible pairs. It does not identify individual corrected claims.
