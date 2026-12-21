# Standalone linear Step on Qwen

Frozen TEST once for each arm and domain. A = new error, B = unresolved old error without a new one, C = no unresolved error. Means use verified domains only.

The reference is the archived WD 1e-2 control from error_state_filter_intra_inter_attention_seed43_20261220. Differences use unrounded scores.

### TEST Step AUROC change vs WD 1e-2 (pp)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | +0.192 | -0.258 | +0.000 | -0.022 |

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 91.596 | 89.868 | 87.380 | 89.615 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 92.568 | 92.307 | 89.347 | 91.407 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 84.595 | 86.346 | 85.329 | 85.423 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 93.939 | 92.834 | 91.604 | 92.792 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 86.357 | 87.176 | 86.201 | 86.578 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 94.609 | 90.168 | 84.354 | 89.711 |

### Step A vs C (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 95.240 | 92.767 | 86.259 | 91.422 |

### Step A vs B (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 89.231 | 86.700 | 82.356 | 86.096 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 95.783 | 93.516 | 89.889 | 93.063 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | 90.683 | 87.169 | 83.158 | 87.003 |

## Step VAL selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| StepOnly | 9 | 5 | 3 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| StepOnly | | | | |

No Prefix head was trained.
