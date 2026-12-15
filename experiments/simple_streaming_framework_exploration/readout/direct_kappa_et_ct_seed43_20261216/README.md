# Direct kappa ablation on Qwen

Can a direct conditional readout replace the correction and re-entry recurrence after an error?
Both arms use p = sg(q) + (1 - sg(q)) kappa. Each head is a linear sigmoid.

|Configuration|Step|Kappa|
|---|---|---|
|Ke|Current step|Current step|
|Kc|Current step|Retained prefix including current step|

|Training parameter|Value|
|---|---|
|Split / fit seed|43 / 42|
|Features|Frozen original text, within-step exponential slope 3, prefix token decay 0.003|
|Batch|Whole shuffled trajectories, target 256 positions with overflow|
|Loss|Step BCE + Prefix BCE, stop gradient through q in Prefix|
|Adam|lr 0.001, weight decay 0.01|
|Epochs / patience|100 / 10|

Use ordered retained_original_step_ids before pooling on every split. Keep original IDs. Labels are targets only.
Train each domain, arm and layer independently. Select epoch and layer from 1–64 by VAL mean AUROC, mean AP, then lower BCE. Evaluate once on TEST per selection. Extra model replay waived by user. Check saved IDs, labels, coverage and AUROC.

Status: 6/6 domain configurations verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 91.195 | 90.126 | 87.380 |
| Kc | 91.080 | 90.126 | 87.380 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 93.402 | 93.191 | 91.604 |
| Kc | 93.642 | 93.191 | 91.604 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 86.263 | 87.344 | 86.201 |
| Kc | 85.350 | 87.344 | 86.201 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 83.833 | 87.796 | 75.582 |
| Kc | 84.409 | 89.170 | 76.890 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 92.369 | 92.976 | 91.722 |
| Kc | 93.369 | 93.903 | 93.388 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 52.529 | 66.966 | 63.623 |
| Kc | 51.550 | 70.131 | 64.666 |
