# Science StepRelative

Check whether the joint improvement on [validation](../conditional_evidence_residual_seed43_20261213/result/RESULTS.md) transfers to TEST. Freeze one readout before evaluation. This is exploratory on a previously used benchmark.

| Configuration | Readout |
|---|---|
| WD | Original Science layer 47 |
| StepRelative | Current-channel ridge Step, relative change of unresolved share for Prefix. Floor reported Prefix at revised Step. The internal recurrence uses WD Step |

| Parameter | Value |
|---|---|
| Source | Seed43, ordered retained original steps only, labels as targets only. Reuse SHA-pinned WD predictions. Original text unchanged |
| Training | Single TRAIN Step ridge, TRAIN normalization, clip at five, penalty 10 times mean covariance diagonal, logit shift strength 0.6 |
| Evaluation | One frozen joint evaluation. Check saved predictions with independent rank metrics. Extra model replay waived |
| Status | Verified from saved predictions |

## Step TEST (%)

| Configuration | Science AUROC | Science pre | Science post |
|---|---:|---:|---:|
| WD | 87.380 | 91.604 | 86.201 |
| StepRelative | 87.570 | 91.820 | 86.383 |

## Prefix TEST (%)

| Configuration | Science AUROC | Science pre | Science post |
|---|---:|---:|---:|
| WD | 77.535 | 94.652 | 64.852 |
| StepRelative | 78.656 | 95.708 | 66.023 |
