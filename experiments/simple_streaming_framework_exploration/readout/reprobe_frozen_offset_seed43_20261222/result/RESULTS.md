# Frozen Step offset on Qwen

Frozen TEST once for each selected nonzero correction. Zero scale reuses the archived scores. A fallback is not an improvement. No repeated inference.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD |  | 90.126 |  |
| FrozenOffset |  | 90.126 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD |  | 90.588 |  |
| FrozenOffset |  | 90.598 |  |

## Joint VAL selection

| Domain | Epoch | Scale | Step change (pp) | Prefix change (pp) |
|---|---:|---:|---:|---:|
| Factuality | 2 | 1.0 | +0.000 | +0.009 |
