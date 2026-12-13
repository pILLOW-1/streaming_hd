# Overall event ranking

Learn how to reorder ambiguous Step and Prefix predictions using only causal features from one frozen detector per domain. Compare residual log-odds strengths. Average crossing logits to keep Step probability at most Prefix probability.

| Configuration | Ridge penalty | Update fraction |
|---|---:|---:|
| WD | | 0 |
| StrongHalf | 1000 | 0.5 |
| StrongFull | 1000 | 1 |
| MediumHalf | 200 | 0.5 |
| MediumFull | 200 | 1 |
| LightHalf | 40 | 0.5 |
| LightFull | 40 | 1 |

| Training parameter | Value |
|---|---|
| Inputs | Per-domain WD 0.01 scores, fixed original layer. Ordered retained original steps only, original generator text. Labels only for targets and evaluation |
| Fit | Five-fold TRAIN out-of-fold scores, separate logistic pair objectives on 32,768 positive-negative pairs per task, seeds 4317 and 4318. Newton, up to 10 steps. No shared domain weights |
| Features | Current and previous scores, changes, history mass and interactions. TRAIN scaling, clipped to 4. Log-odds updates bounded by 2 |
| Selection | Screen VAL for joint overall gains over WD with Prefix priority, then inspect post and pre. No TEST. Original data split 43 |
| Status | 3 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |
| StrongHalf | 94.433 | 90.096 | 84.302 |
| StrongFull | 94.392 | 90.080 | 84.107 |
| MediumHalf | 94.423 | 90.092 | 84.328 |
| MediumFull | 94.331 | 90.046 | 84.172 |
| LightHalf | 94.420 | 90.076 | 84.359 |
| LightFull | 94.296 | 89.956 | 84.179 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |
| StrongHalf | 86.668 | 89.112 | 74.493 |
| StrongFull | 86.366 | 89.142 | 74.495 |
| MediumHalf | 86.640 | 89.217 | 74.535 |
| MediumFull | 86.270 | 89.252 | 74.519 |
| LightHalf | 86.616 | 89.277 | 74.567 |
| LightFull | 86.177 | 89.287 | 74.534 |
