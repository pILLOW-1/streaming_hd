# Conditional token ridge

A persistence score can improve old-error ranking while lowering the rank of newly introduced errors. Update new-error odds and inherited odds separately. With q the WD Step probability, b the fixed Residual Prefix score and k = (b - q)/(1 - q), report u + (1 - u) times adjusted k.

| Arm | Step logit addition | Conditional logit addition |
|---|---|---|
| WD | Frozen | Frozen |
| Residual | 0 | 0 |
| New | .5a | 0 |
| Old | 0 | .3g |
| Separate | .5a | .3g |
| Protected | .5a | .3g(1-q) |
| Orthogonal | .5a | .3(g-.5a), fixed subtraction only |
| Balanced | .5a | .15(s+g) |
| Strong | a | .3g |
| Marginal | .5a | Add .3g to b log odds and enforce Prefix at least Step |

| Training parameter | Setting |
|---|---|
| Feature | Frozen Qwen Logic 48, Fact and Science 47. Equal mix of mean and final-half mean, including middle token. |
| Readouts | Separate TRAIN ridge per domain, penalty 24. Center targets. Standardize features on TRAIN and divide by sqrt(5120). Scale each score by its TRAIN deviation. |
| Targets | a predicts Step on all steps. g separates persistence from recovered positions with earlier error and no new Step error. s predicts Prefix on all Step-negative positions. |
| Evaluation | Ordered retained_original_step_ids only. No label inputs. Reused VAL only. No TEST or generator replay. |
| Status | 3 domains verified, VAL only |

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 |  |  |
| Residual | 94.423 | 90.108 | 84.354 |  |  |
| New | 94.548 | 90.248 | 84.744 |  |  |
| Old | 94.423 | 90.108 | 84.354 |  |  |
| Separate | 94.548 | 90.248 | 84.744 |  |  |
| Protected | 94.548 | 90.248 | 84.744 |  |  |
| Orthogonal | 94.548 | 90.248 | 84.744 |  |  |
| Balanced | 94.548 | 90.248 | 84.744 |  |  |
| Strong | 94.533 | 90.238 | 84.839 |  |  |
| Marginal | 94.548 | 90.248 | 84.744 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 |  |  |
| Residual | 87.017 | 89.046 | 74.932 |  |  |
| New | 87.005 | 88.919 | 75.091 |  |  |
| Old | 86.914 | 89.003 | 75.198 |  |  |
| Separate | 86.902 | 88.867 | 75.327 |  |  |
| Protected | 86.905 | 88.874 | 75.324 |  |  |
| Orthogonal | 86.913 | 88.838 | 75.063 |  |  |
| Balanced | 86.973 | 88.931 | 75.400 |  |  |
| Strong | 86.607 | 88.533 | 75.197 |  |  |
| Marginal | 86.905 | 88.881 | 75.170 |  |  |
