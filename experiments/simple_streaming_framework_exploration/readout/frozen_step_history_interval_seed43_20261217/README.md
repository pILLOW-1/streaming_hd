# Frozen Step with history-conditioned transitions

Can trajectory context and supervision across intervals improve Prefix ranking without changing Step predictions?

| Configuration | Event inputs | Additional loss |
|---|---|---|
| Original WD | Current step | None |
| E2 | Current step and mean of previous retained steps | None |
| E3 | Same as E2 | Interval negative log likelihood, unit weight |

| Parameter | Setting |
|---|---|
| Model | Frozen Qwen3.8-27B, separate detector per domain |
| Layers for all heads | Logic 48, Fact 47, Science 47 |
| Seeds | Split 43, training 42 |
| History | Ordered retained original IDs only in every split. Original text for frozen generator. Labels only as targets. Reset mean to zero per trajectory. |
| Step | Exp-3, original WD weights on TRAIN, exact saved scores on VAL and TEST |
| Events | Two independent linear heads, zero initial history weights |
| Training | Whole trajectories to 256 positions, Adam 0.001, weight decay 0.01, 100 epochs, patience 10 |
| Objective | Marginal Step (constant) and Prefix BCE. E3 averages endpoint transition NLL over eligible starts at or after first positive Prefix, then over nonempty lags 1, 2, 4, 8, 16, 32. |
| Selection | Separate VAL Prefix AUROC, then AP, lower mean BCE, earlier epoch |
| Evaluation | One frozen TEST per arm. Verify saved predictions independently. Additional replay waived by user. |

Status 6/6 verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| E2 | 91.404 | 90.126 | 87.380 | 89.637 |
| E3 | 91.404 | 90.126 | 87.380 | 89.637 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| E2 | 93.960 | 93.191 | 91.604 | 92.918 |
| E3 | 93.960 | 93.191 | 91.604 | 92.918 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| E2 | 85.690 | 87.344 | 86.201 | 86.412 |
| E3 | 85.690 | 87.344 | 86.201 | 86.412 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| E2 | 86.362 | 90.496 | 73.454 | 83.437 |
| E3 | 84.529 | 90.391 | 78.087 | 84.336 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| E2 | 95.518 | 95.275 | 94.441 | 95.078 |
| E3 | 93.869 | 95.029 | 95.426 | 94.775 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| E2 | 52.783 | 71.273 | 57.904 | 60.653 |
| E3 | 50.273 | 71.741 | 65.241 | 62.418 |

## Selected epochs by Prefix VAL AUROC

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| E2 | 5 | 9 | 6 |
| E3 | 5 | 13 | 2 |
