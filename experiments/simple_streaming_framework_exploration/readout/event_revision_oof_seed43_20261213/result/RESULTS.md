# Development results

No TEST evaluation. All differences are in percentage points versus the matched WD detector. Each cell reports overall / pre / post. The third table uses unresolved and recovered positions from different trajectories.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN T1 | -0.750 / -0.784 / -0.554 | -1.095 / -0.828 / -1.396 | -0.527 / +1.696 / -1.036 |
| TRAIN T2 | -1.153 / -1.138 / -1.019 | -0.716 / -0.489 / -0.941 | -0.449 / +0.825 / -0.718 |
| TRAIN T3 | -1.451 / -1.360 / -1.620 | -0.956 / -0.592 / -1.313 | -0.503 / +0.787 / -0.771 |
| VAL T2 |  |  | -0.890 / -1.198 / -0.823 |
| VAL T3 |  |  | -0.929 / -1.260 / -0.858 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN T1 | -1.567 / -1.318 / -2.998 | -0.576 / -0.413 / -1.478 | -1.747 / -1.050 / -2.087 |
| TRAIN T2 | -2.111 / -2.419 / +0.122 | -0.559 / -0.371 / -1.466 | +0.504 / -1.165 / +1.460 |
| TRAIN T3 | -2.078 / -2.354 / -0.107 | -0.529 / -0.349 / -1.366 | +0.560 / -0.995 / +1.451 |
| VAL T2 |  |  | +1.267 / +1.347 / +1.225 |
| VAL T3 |  |  | +1.237 / +1.703 / +0.991 |

## Cross-trajectory U/R

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| TRAIN T1 | -3.353 | -1.414 | -2.590 |
| TRAIN T2 | -0.353 | -1.425 | +1.388 |
| TRAIN T3 | -0.522 | -1.345 | +1.385 |
| VAL T2 |  |  | +0.931 |
| VAL T3 |  |  | +0.712 |

