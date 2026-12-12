# Qwen | Equilibrium-preserving filter on VAL

Paired changes in percentage points for clipping the negative slope. Intervals cluster positions by trajectory. Lag columns show median absolute sensitivity to the earlier active mass at fixed total history mass, measured on consecutive identifiable transitions ending at a Step-negative position with earlier positive Prefix.

| Domain | Prefix (95% interval) | Post (95% interval) | Lag 1 | Lag 4 | Identifiable, all positions |
|---|---|---|---:|---:|---:|
| Math | +0.471 [-0.118, +1.061] | +0.487 [-0.271, +1.244] | 0.545 | 0.0744 | 99.07% |
| Multi-hop | +0.029 [+0.008, +0.051] | +0.053 [+0.001, +0.104] | 0.0358 | 8.73e-07 | 82.86% |
| Logic | +0.154 [+0.052, +0.257] | -0.025 [-0.518, +0.468] | 0.628 | 0.0975 | 88.30% |
| Factuality | +0.001 [-0.002, +0.003] | -0.001 [-0.004, +0.002] | 0.781 | 0.231 | 84.26% |
| Science | +0.521 [+0.199, +0.843] | +0.606 [+0.121, +1.090] | 0.374 | 0.0158 | 98.55% |

## Step

AUROC / pre / post (%).

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Clip | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Reflect | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Equilibrium | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |

## Prefix

AUROC / pre / post (%).

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 68.59 / 97.85 / 59.95 | 92.52 / 97.81 / 72.69 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Clip | 69.06 / 98.27 / 60.43 | 92.55 / 97.83 / 72.75 | 86.86 / 91.35 / 59.49 | 88.91 / 93.70 / 66.79 | 74.57 / 92.89 / 64.88 |
| Reflect | 67.60 / 98.39 / 58.50 | 92.57 / 97.85 / 72.77 | 87.07 / 91.49 / 60.15 | 88.91 / 93.70 / 66.79 | 74.77 / 92.80 / 65.24 |
| Equilibrium | 69.06 / 98.27 / 60.43 | 92.54 / 97.83 / 72.72 | 86.85 / 91.34 / 59.48 | 87.55 / 92.36 / 65.32 | 74.57 / 92.89 / 64.89 |

[Counts, prediction fingerprints and reconstruction errors](index.json).
