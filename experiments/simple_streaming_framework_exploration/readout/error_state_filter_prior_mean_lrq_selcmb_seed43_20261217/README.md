# Prior-mean event heads with separate learning rates and checkpoint selection

Can prior context improve Prefix while preserving Step gains from separate optimization schedules?

| Configuration | Step | Correction and re-entry |
|---|---|---|
| Original WD | Current step | Current step, shared epoch |
| LRQ baseline | Current step | Current step, separate epochs |
| PriorMean_LRQ_SEL_CMB | Current step | Current step and mean of strictly earlier retained steps, separate epochs |

| Parameter | Value |
|---|---|
| Model and domains | Qwen, separate Logic, Factuality and Science fits |
| Split and training seeds | 43 and 42 |
| Optimizer | Adam, Step 0.0003, events 0.001, weight decay 0.01 |
| Batch | Whole trajectories to at least 256 retained positions |
| Loss | Step and Prefix BCE, detached Step in recurrence |
| Epochs | Up to 100, stop when both heads reach patience 10 |

Pool frozen original token states with Exp-3. Only ordered retained original step IDs enter the detector on every split. Labels serve as targets. At each of 64 depths select epochs separately by position VAL AUROC, AP and lower BCE. Recompute Prefix with the selected Step and event weights. Rank the resulting pairs by mean VAL AUROC, mean AP, lower mean BCE and lower layer number. Evaluate each frozen winner once on TEST. Extra replay waived by user. Historical TEST has been seen.

All three heads are trained from scratch per layer. The two history weights start at zero and use the event learning rate. The first step has zero history. Controls use archived TEST results.

Status 3/3 verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 | 87.380 | 89.637 |
| LRQ baseline | 91.433 | 90.273 | 87.865 | 89.857 |
| PriorMean_LRQ_SEL_CMB | 90.622 | 90.273 | 86.846 | 89.247 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 | 91.604 | 92.918 |
| LRQ baseline | 93.961 | 93.214 | 92.741 | 93.305 |
| PriorMean_LRQ_SEL_CMB | 93.451 | 93.214 | 91.946 | 92.870 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 | 86.201 | 86.412 |
| LRQ baseline | 85.781 | 87.603 | 86.504 | 86.629 |
| PriorMean_LRQ_SEL_CMB | 84.299 | 87.603 | 85.422 | 85.775 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 | 77.535 | 84.771 |
| LRQ baseline | 86.132 | 90.534 | 77.437 | 84.701 |
| PriorMean_LRQ_SEL_CMB | 84.425 | 90.459 | 78.914 | 84.599 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 | 94.652 | 94.899 |
| LRQ baseline | 94.456 | 95.128 | 95.149 | 94.911 |
| PriorMean_LRQ_SEL_CMB | 92.788 | 95.195 | 95.395 | 94.459 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 | 64.852 | 63.802 |
| LRQ baseline | 55.601 | 72.059 | 64.314 | 63.992 |
| PriorMean_LRQ_SEL_CMB | 53.751 | 71.411 | 66.704 | 63.955 |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| PriorMean_LRQ_SEL_CMB | 33 / 40 / 46 | 47 / 17 / 11 | 43 / 25 / 14 |
