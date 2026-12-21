# Standalone linear Step on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 91.596 | 89.868 |  | 90.732 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 92.568 | 92.307 |  | 92.438 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 84.595 | 86.346 |  | 85.470 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 93.939 | 92.834 |  | 93.387 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 86.357 | 87.176 |  | 86.767 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 94.609 | 90.168 |  | 92.389 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 95.240 | 92.767 |  | 94.004 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 89.231 | 86.700 |  | 87.966 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 95.783 | 93.516 |  | 94.650 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 90.683 | 87.169 |  | 88.926 |

## Step VAL selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| StepOnly | 9 | 5 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | | | | |

No Prefix head was trained.
