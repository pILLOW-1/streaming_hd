# Qwen residual token readout

Fixed layers. Independent epoch selection for each arm. Seed43 split. TEST replay waived. Means cover verified domains only.

## TEST

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.126 |  | 90.126 |
| E1 |  | 90.124 |  | 90.124 |
| E2 |  | 90.126 |  | 90.126 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 93.191 |  | 93.191 |
| E1 |  | 93.188 |  | 93.188 |
| E2 |  | 93.192 |  | 93.192 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 87.344 |  | 87.344 |
| E1 |  | 87.343 |  | 87.343 |
| E2 |  | 87.342 |  | 87.342 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 90.588 |  | 90.588 |
| E1 |  | 90.582 |  | 90.582 |
| E2 |  | 90.587 |  | 90.587 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 95.045 |  | 95.045 |
| E1 |  | 95.039 |  | 95.039 |
| E2 |  | 95.044 |  | 95.044 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| WD 1e-2 |  | 72.663 |  | 72.663 |
| E1 |  | 72.657 |  | 72.657 |
| E2 |  | 72.659 |  | 72.659 |

## VAL

### Step AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 90.107 |  | 90.107 |
| E2 |  | 90.106 |  | 90.106 |

### Step A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.481 |  | 93.481 |
| E2 |  | 93.485 |  | 93.485 |

### Step A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 87.083 |  | 87.083 |
| E2 |  | 87.079 |  | 87.079 |

### Prefix AUROC (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 88.914 |  | 88.914 |
| E2 |  | 88.912 |  | 88.912 |

### Prefix A_pre (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 93.699 |  | 93.699 |
| E2 |  | 93.697 |  | 93.697 |

### Prefix A_post (%)

| Configuration | Logic | Fact | Science | Mean |
|---|---:|---:|---:|---:|
| E1 |  | 66.796 |  | 66.796 |
| E2 |  | 66.794 |  | 66.794 |

## Selected epochs

| Arm | Logic | Fact | Science |
|---|---:|---:|---:|
| E1 |  | 8 |  |
| E2 |  | 8 |  |
