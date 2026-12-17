# Separate learning rates and checkpoint selection

Test whether the Step and event heads benefit from different optimization schedules.

| Configuration | Step | Correction and re-entry |
|---|---|---|
| LRQ_SEL_CMB | Best Step epoch | Best Prefix epoch |

| Parameter | Value |
|---|---|
| Model and domains | Qwen, separate Logic, Factuality and Science fits |
| Split and training seeds | 43 and 42 |
| Optimizer | Adam, Step 0.0003, events 0.001, weight decay 0.01 |
| Batch | Whole trajectories to at least 256 retained positions |
| Loss | Step and Prefix BCE, detached Step in recurrence |
| Epochs | Up to 100, stop when both heads reach patience 10 |

Pool frozen original token states with Exp-3. Only ordered retained original step IDs enter the detector on every split. Labels serve as targets. At each of 64 depths select epochs separately by position VAL AUROC, AP and lower BCE. Recompute Prefix with the selected Step and event weights. Rank the resulting pairs by mean VAL AUROC, mean AP, lower mean BCE and lower layer number. Evaluate each frozen winner once on TEST. Extra replay waived by user. Historical TEST has been seen.

Status 2/3 verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 91.404 | 90.126 |  |  |
| LRQ_SEL_CMB | 91.433 | 90.273 |  |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 93.960 | 93.191 |  |  |
| LRQ_SEL_CMB | 93.961 | 93.214 |  |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 85.690 | 87.344 |  |  |
| LRQ_SEL_CMB | 85.781 | 87.603 |  |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 86.191 | 90.588 |  |  |
| LRQ_SEL_CMB | 86.132 | 90.534 |  |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 94.999 | 95.045 |  |  |
| LRQ_SEL_CMB | 94.456 | 95.128 |  |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| Original WD | 53.890 | 72.663 |  |  |
| LRQ_SEL_CMB | 55.601 | 72.059 |  |  |

## Layer / Step epoch / Prefix epoch

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| LRQ_SEL_CMB | 49 / 49 / 48 | 47 / 17 / 11 |  |
