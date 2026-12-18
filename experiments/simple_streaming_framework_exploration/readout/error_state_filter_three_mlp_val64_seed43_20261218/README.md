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

Status 3/3 verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| ThreeMLP64 | 90.401 | 89.793 | 86.846 | 89.013 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| ThreeMLP64 | 93.456 | 91.779 | 92.111 | 92.448 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| ThreeMLP64 | 83.571 | 87.990 | 85.376 | 85.646 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| ThreeMLP64 | 84.758 | 88.821 | 76.258 | 83.279 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| ThreeMLP64 | 94.039 | 94.459 | 95.915 | 94.805 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| ThreeMLP64 | 50.718 | 66.147 | 61.695 | 59.520 |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ThreeMLP64 | 50 / 10 / 10 | 50 / 3 / 3 | 51 / 16 / 16 |
