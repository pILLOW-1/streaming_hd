# Three independent MLP heads with validation layer selection

Can nonlinear classifiers improve the fixed current-step representation?

| Configuration | Input | Heads |
|---|---|---|
| MLP | Frozen current-step exp(3r) pool | Separate 5120 to 512 to 1 MLPs with GELU, no dropout |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Candidate layers | 1 to 64, reuse the three fixed-layer VAL candidates |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Step BCE plus Prefix BCE, detach Step in both state updates |
| Schedule | Up to 100 epochs, patience 10 |

Use only ordered retained_original_step_ids on all splits. Frozen token features keep original context. Labels are targets only. Select by joint mean VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Select one common layer per domain by the same joint VAL criterion. Reuse existing TEST if the same checkpoint wins. Other layers use original FP32 exp(3r) pools.

Status 1/3 verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.126 |  |  |
| ThreeMLP64 |  | 89.793 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 93.191 |  |  |
| ThreeMLP64 |  | 91.779 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 87.344 |  |  |
| ThreeMLP64 |  | 87.990 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 90.588 |  |  |
| ThreeMLP64 |  | 88.821 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 95.045 |  |  |
| ThreeMLP64 |  | 94.459 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD |  | 72.663 |  |  |
| ThreeMLP64 |  | 66.147 |  |  |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ThreeMLP64 |  | 50 / 3 / 3 |  |
