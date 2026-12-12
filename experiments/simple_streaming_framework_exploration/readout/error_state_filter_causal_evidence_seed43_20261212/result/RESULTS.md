# Qwen causal evidence screening

VAL only. A cell lists overall / pre / post AUROC in percent. All five detectors are separate. No trade between Step and Prefix, no TEST inference. A blank indicates no update met both component constraints.

See [full grid](index.json) for the numerical results and input fingerprints.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| WD 0.01 | 80.69 / 90.55 / 79.70 | 84.35 / 89.89 / 83.16 | 94.42 / 95.75 / 89.99 | 93.47 / 95.76 / 92.20 | 90.11 / 93.48 / 87.08 |
| Best admissible update | 81.09 / 94.29 / 79.77 |  |  |  |  |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| WD 0.01 | 68.59 / 97.85 / 59.95 | 74.05 / 92.53 / 64.28 | 86.70 / 91.17 / 59.51 | 92.52 / 97.81 / 72.69 | 88.91 / 93.69 / 66.79 |
| Best admissible update | 69.06 / 98.26 / 60.43 | 74.83 / 93.80 / 64.81 | 86.87 / 91.35 / 59.58 | 92.56 / 97.84 / 72.79 | 88.97 / 93.71 / 67.06 |
