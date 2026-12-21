# Frozen Step offset on Qwen

Frozen TEST once for each selected nonzero correction. Zero scale reuses the archived scores. A fallback is not an improvement. No repeated inference.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 | 90.126 |  |
| FrozenOffset | 91.404 | 90.126 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 | 90.588 |  |
| FrozenOffset | 86.205 | 90.598 |  |

## Joint VAL selection

| Domain | Epoch | Scale | Step change (pp) | Prefix change (pp) |
|---|---:|---:|---:|---:|
| Logic | 1 | 1.0 | +0.000 | +0.003 |
| Factuality | 2 | 1.0 | +0.000 | +0.009 |
