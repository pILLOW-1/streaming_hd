# ReProbe Step with the error-state filter

Test whether a token reader improves new-error detection and downstream state tracking.

|Configuration|Step|Correction and re-entry|
|---|---|---|
|ReProbeFilter|512, one layer, 16 heads, masked mean, MLP|Independent linear Exp-3 heads|

|Training parameter|Value|
|---|---|
|Split / initialization|43 / 42|
|Adam LR / weight decay|0.001 / 0.01|
|Epoch cap / patience|100 / 10|
|Batch|Complete trajectories up to and including the first overflow at 256 positions|
|Loss|Step and Prefix marginal BCE, stop Step gradient in recurrence|

Only ordered retained original step IDs enter the detector. Generator text stays intact. Labels only serve as targets. Independent domain fits, 64 layers each. Select by joint VAL AUROC, AP, then lower BCE. One frozen TEST per domain.

The comparison uses the current-step filter with weight decay 0.01. The original launch metadata inherited an older control description. All fits use Adam with weight decay 0.01. Science uses equivalent BF16 input loading and local prefetch for later layers. The extension allows up to two further hours. No independent model replay was performed, as waived by the user.

Status: 3/3 domain configurations verified. [Details](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeFilter | 90.861 | 88.333 | 86.416 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeFilter | 93.372 | 92.955 | 91.916 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeFilter | 85.248 | 84.138 | 84.880 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeFilter | 84.247 | 89.608 | 77.639 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeFilter | 93.638 | 94.239 | 95.554 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| ReProbeFilter | 49.804 | 70.983 | 64.367 |
