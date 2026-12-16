# Qwen error-state filter on the candidate split

Compare the current-step error-state filter with the original 20 November candidate table. This exploratory split was previously inspected.

| Configuration | Input | Update |
|---|---|---|
| WD 0.01 | Frozen step exponential pooling, exponent 3 | Current-step linear heads, detached Step probability in the recurrence |

| Training parameter | Value |
|---|---|
| Split / training seed | 42 / 42 |
| Layers | Logic 48, Fact 47, Science 47 |
| Adam | LR 0.001, weight decay 0.01 |
| Batch | Whole trajectories, minimum 256 retained steps except tail |
| Loss | Step BCE + Prefix BCE |
| Epochs / patience | 100 / 10 |

Original generator context. Only ordered retained_original_step_ids enter the detector on all splits. Step and Prefix labels are targets only. Layers fixed to the seed43 main method before these layers started. Earlier non-target runs were stopped and excluded. Select the epoch by joint VAL mean AUROC, then AP and lower BCE. Evaluate the frozen model once on TEST. Verify saved scores and IDs independently. Additional model replay waived.

Status: verified on three domains. Original seed42 labels and splits from the November candidate table. No comparison against the updated seed43 labels.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 AUROC | 89.23 | 90.67 | 83.45 |
| WD 0.01 A_pre | 93.52 | 93.80 | 91.97 |
| WD 0.01 A_post | 83.09 | 88.34 | 82.33 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD 0.01 AUROC | 87.95 | 91.09 | 73.39 |
| WD 0.01 A_pre | 97.55 | 96.43 | 94.71 |
| WD 0.01 A_post | 69.67 | 74.70 | 67.79 |
