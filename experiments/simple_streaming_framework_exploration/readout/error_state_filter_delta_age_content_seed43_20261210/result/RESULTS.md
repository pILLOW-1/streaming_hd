# Delta v2 results

2/9 Qwen domain–configuration cells independently verified.

### Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **91.84** |  | **89.87** |

### Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **86.36** |  | **90.54** |

### Step A_pre (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **93.96** |  | **92.83** |

### Step A_post (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **87.10** |  | **87.18** |

### Prefix A_pre (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **95.11** |  | **95.57** |

### Prefix A_post (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Delta v2, age |  |  |  |  |  |
| Delta v2, content |  |  |  |  |  |
| Delta v2, age + content |  |  | **54.25** |  | **70.34** |

### Prefix comparison

Differences are percentage points on matching TEST splits and position counts.

| Domain | Configuration | Layer / epoch | Reference | Δ A_pre | Δ A_post |
|---|---|---:|---|---:|---:|
| [Factuality](Factuality.both.json) | age + content | 47 / 5 | [Current-step filter, WD 0.01](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md) | +0.52 | -2.32 |
| [Factuality](Factuality.both.json) | age + content | 47 / 5 | [Fixed exponential (trajectory batch)](../../fixed_exponential_trajectory_batch_seed43_20261206/result/RESULTS.md) | +1.60 | +0.62 |
| [Factuality](Factuality.both.json) | age + content | 47 / 5 | [Delta sigmoid gates](../../error_state_filter_delta_addressed_memory_sigmoid_seed43_20261210/result/RESULTS.md) | +0.53 | -2.33 |
| [Logic](Logic.both.json) | age + content | 48 / 8 | [Current-step filter, WD 0.01](../../error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md) | +0.12 | +0.36 |
| [Logic](Logic.both.json) | age + content | 48 / 8 | [Fixed exponential (trajectory batch)](../../fixed_exponential_trajectory_batch_seed43_20261206/result/RESULTS.md) | +1.42 | +1.01 |
| [Logic](Logic.both.json) | age + content | 48 / 8 | [Delta sigmoid gates](../../error_state_filter_delta_addressed_memory_sigmoid_seed43_20261210/result/RESULTS.md) | -0.08 | +1.06 |
