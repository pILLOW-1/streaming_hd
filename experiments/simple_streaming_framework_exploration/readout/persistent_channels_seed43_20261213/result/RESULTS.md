# Development results

No TEST evaluation. All differences are in percentage points versus the matched WD detector. Each cell reports overall / pre / post. The third table uses unresolved and recovered positions from different trajectories.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN Step selection | +0.513 / +0.467 / +0.719 | +0.021 / -0.112 / +0.159 | +0.205 / -0.032 / +0.269 |
| TRAIN conditional persistence selection |  |  |  |
| VAL events | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| VAL joint | +0.468 / +0.410 / +0.664 | +0.047 / -0.020 / +0.107 | +0.312 / +0.298 / +0.315 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN Step selection |  |  |  |
| TRAIN conditional persistence selection | +0.152 / +0.129 / +0.318 |  |  |
| VAL events | -0.189 / -0.068 / -0.926 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| VAL joint | -0.180 / -0.215 / +0.036 | -0.248 / -0.534 / +1.069 | +0.298 / -0.088 / +0.502 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN Step selection |  |  |  |
| TRAIN conditional persistence selection | +0.447 |  |  |
| VAL events | -0.911 | +0.000 | +0.000 |
| VAL joint | -0.950 | -0.215 | +0.030 |

## TRAIN choices

| Head | Logic | Fact | Science |
|---|---|---|---|
| Step | K1_1_0.6 | K1_1_0.6 | K1_2_0.6 |
| Conditional persistence | K3_0_0.3 | WD | WD |

Suffixes identify the ridge index (0, 1, 2 for 0.1, 1, 10 times the average diagonal) and logit adjustment (0.1, 0.3, 0.6). The conditional adjustment uses half the difference between standardized scores for unresolved-without-new-error and Prefix-negative targets. The TRAIN rows are selection statistics, not independent estimates.

