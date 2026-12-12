# Qwen | Token-level evidence revision on VAL

Each cell gives overall / pre / post AUROC (%). The reference uses archived WD 0.01 scores. The new fit changes both memory and supervision. No TEST.

## Step

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 80.69 / 90.55 / 79.70 | 93.47 / 95.76 / 92.20 | 94.42 / 95.75 / 89.99 | 90.11 / 93.48 / 87.08 | 84.35 / 89.89 / 83.16 |
| Revision |  |  | 93.93 / 95.35 / 89.18 | 90.65 / 93.76 / 87.85 | 84.17 / 89.62 / 82.99 |

## Prefix

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 68.59 / 97.85 / 59.95 | 92.52 / 97.81 / 72.69 | 86.70 / 91.17 / 59.51 | 88.91 / 93.69 / 66.79 | 74.05 / 92.53 / 64.28 |
| Revision |  |  | 86.56 / 91.20 / 58.33 | 89.09 / 94.13 / 65.77 | 73.89 / 92.78 / 63.91 |

## Correction and re-entry

Correction / re-entry AUROC (%). Reference re-entry is reconstructed on identifiable positions only. All eligible positions were identifiable in the three RunPod domains.

| Configuration | Math | Multi-hop | Logic | Factuality | Science |
|---|---|---|---|---|---|
| Reference | 46.50 / 56.56 | 67.46 / 55.81 | 44.16 / 59.28 | 61.61 / 49.22 | 57.85 / 57.88 |
| Revision |  |  | 52.22 / 62.60 | 61.45 / 51.79 | 58.55 / 63.14 |

[Selected epochs and unrounded metrics](index.json).
