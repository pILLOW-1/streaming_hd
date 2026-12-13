# Development results

No TEST evaluation. All differences are in percentage points versus the matched WD detector. Each cell reports overall / pre / post. The third table uses unresolved and recovered positions from different trajectories.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN Step selection | +0.381 / +0.418 / +0.309 | +0.033 / +0.007 / +0.054 |  |
| TRAIN conditional persistence selection |  |  |  |
| VAL events | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |  |
| VAL joint | +0.626 / +0.640 / +0.579 | -0.028 / -0.052 / -0.006 |  |
| VAL temporal + locked_step |  |  | +0.000 / +0.000 / +0.000 |
| VAL temporal + ridge_step |  |  | +0.312 / +0.298 / +0.315 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN Step selection |  |  |  |
| TRAIN conditional persistence selection | +0.343 / +0.331 / +0.394 |  |  |
| VAL events | -0.022 / +0.087 / -0.685 | +0.000 / +0.000 / +0.000 |  |
| VAL joint | +0.091 / +0.110 / -0.023 | -0.004 / -0.018 / +0.063 |  |
| VAL temporal + locked_step |  |  | +1.304 / +1.472 / +1.216 |
| VAL temporal + ridge_step |  |  | +1.386 / +1.155 / +1.507 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN Step selection |  |  |  |
| TRAIN conditional persistence selection | +0.468 |  |  |
| VAL events | -0.517 | +0.000 |  |
| VAL joint | -0.516 | -0.018 |  |
| VAL temporal + locked_step |  |  | +0.895 |
| VAL temporal + ridge_step |  |  | +0.697 |

## TRAIN choices

| Head | Logic | Fact | Science |
|---|---|---|---|
| Step | H3_0_0.6 | H2_0_0.1 | WD |
| Conditional persistence | H2_0_0.6 | WD | WD |

Suffixes identify the ridge index (0, 1, 2 for 0.1, 1, 10 times the average diagonal) and logit adjustment (0.1, 0.3, 0.6). The conditional adjustment uses half the difference between standardized scores for unresolved-without-new-error and Prefix-negative targets. The TRAIN rows are selection statistics, not independent estimates.

At a censored horizon the centered training response is zero. The horizons share a covariance estimate. Only forecasts made at valid earlier retained steps enter each average. The Science composition is an exploratory VAL comparison using the conditional probability from T2.

