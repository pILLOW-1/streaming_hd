# ReProbe Step with frozen WD events

Does replacing only the new-error probability improve detection after the first error?

| Configuration | Step | Correction and re-entry |
|---|---|---|
| WD | Original linear head | Original |
| ReProbe + WD | Saved ReProbe probability | Original |

| Parameter | Setting |
|---|---|
| Model and split | Qwen, seed 43 |
| Training | None. Both sources retain their own VAL selections. |
| History | Ordered retained original step IDs only. Reset both states at trajectory boundaries. |
| Evaluation | One frozen TEST composition per domain. Labels only check alignment and define metrics. Additional inference waived by user instruction. |

All three domains verified. No model inference or fitting was required. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 | 89.637 |
| ReProbe + WD | 91.563 | 88.944 | 88.676 | 89.728 |
| Change (pp) | 0.159 | -1.182 | 1.295 | 0.091 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 93.960 | 93.191 | 91.604 | 92.918 |
| ReProbe + WD | 93.674 | 92.120 | 92.338 | 92.711 |
| Change (pp) | -0.286 | -1.071 | 0.734 | -0.207 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 85.690 | 87.344 | 86.201 | 86.412 |
| ReProbe + WD | 86.844 | 86.061 | 87.653 | 86.853 |
| Change (pp) | 1.154 | -1.283 | 1.452 | 0.441 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 | 84.771 |
| ReProbe + WD | 86.042 | 89.225 | 78.313 | 84.527 |
| Change (pp) | -0.149 | -1.363 | 0.778 | -0.244 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 94.999 | 95.045 | 94.652 | 94.899 |
| ReProbe + WD | 94.433 | 94.139 | 96.339 | 94.970 |
| Change (pp) | -0.565 | -0.906 | 1.686 | 0.072 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 53.890 | 72.663 | 64.852 | 63.802 |
| ReProbe + WD | 55.269 | 69.464 | 64.958 | 63.230 |
| Change (pp) | 1.378 | -3.199 | 0.106 | -0.572 |
All three domains verified. No model inference or fitting was required. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 91.404 | 90.126 | 87.380 | 89.637 |
| ReProbe + WD | 91.563 | 88.944 | 88.676 | 89.728 |
| Change (pp) | 0.159 | -1.182 | 1.295 | 0.091 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 93.960 | 93.191 | 91.604 | 92.918 |
| ReProbe + WD | 93.674 | 92.120 | 92.338 | 92.711 |
| Change (pp) | -0.286 | -1.071 | 0.734 | -0.207 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 85.690 | 87.344 | 86.201 | 86.412 |
| ReProbe + WD | 86.844 | 86.061 | 87.653 | 86.853 |
| Change (pp) | 1.154 | -1.283 | 1.452 | 0.441 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 86.191 | 90.588 | 77.535 | 84.771 |
| ReProbe + WD | 86.042 | 89.225 | 78.313 | 84.527 |
| Change (pp) | -0.149 | -1.363 | 0.778 | -0.244 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 94.999 | 95.045 | 94.652 | 94.899 |
| ReProbe + WD | 94.433 | 94.139 | 96.339 | 94.970 |
| Change (pp) | -0.565 | -0.906 | 1.686 | 0.072 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD | 53.890 | 72.663 | 64.852 | 63.802 |
| ReProbe + WD | 55.269 | 69.464 | 64.958 | 63.230 |
| Change (pp) | 1.378 | -3.199 | 0.106 | -0.572 |
