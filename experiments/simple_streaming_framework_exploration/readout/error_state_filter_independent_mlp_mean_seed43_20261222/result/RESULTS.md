# Independent MLP-Mean-MLP on Qwen

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| IndependentMLPMean | 91.9704 | 88.3911 | 86.2064 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| IndependentMLPMean | 85.7836 | 88.8036 | 77.6520 |

## Joint VAL selection

| Domain | Layer | Epoch |
|---|---:|---:|
| Logic | 56 | 26 |
| Factuality | 47 | 10 |
| Science | 51 | 16 |
