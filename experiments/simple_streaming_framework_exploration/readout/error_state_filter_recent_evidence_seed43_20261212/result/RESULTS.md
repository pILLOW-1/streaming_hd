# Recent evidence on Qwen

The shared VAL setting uses a four-step half-life and exponent 0.25. Prefix A_post increased in all three domains. Prefix A_pre and overall Prefix AUROC decreased in each. The Step score is copied from the original detector.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 87.38 | 91.40 |  | 90.13 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 87.38 | 91.40 |  | 90.13 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 77.53 | 86.19 |  | 90.59 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 77.28 | 86.11 |  | 90.20 |

## Prefix TEST A_pre (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 94.65 | 95.00 |  | 95.04 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 93.52 | 94.21 |  | 94.34 |

## Prefix TEST A_post (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 64.85 | 53.89 |  | 72.66 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 65.25 | 56.37 |  | 73.55 |
