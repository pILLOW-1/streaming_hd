# Fixed exponential: fixed-size mixed trajectory blocks

Original representations, heads, initialization, three-state CE and selection are preserved. Each epoch permutes trajectories, concatenates their chronological supervised positions and slices exact256/512 batches, with a shorter final batch. The Prefix representation retains the original full causal history. No normalization is introduced.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 80.57 | 85.84 | 91.18 | 93.77 | 90.11 |
| Fixed exponential (mixed blocks256) |  | 84.97 | 91.28 |  | 90.53 |
| Fixed exponential (mixed blocks512) |  | 85.69 | 91.00 |  | 90.20 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 65.34 | 77.67 | 85.03 | 91.02 | 89.14 |
| Fixed exponential (mixed blocks256) |  | 75.62 | 84.80 |  | 89.01 |
| Fixed exponential (mixed blocks512) |  | 77.52 | 84.31 |  | 89.25 |

## Selected models and decomposition

| Domain | Batch | Layer | Epoch | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|---:|
| Factuality | 256 | 47 | 6 | 92.95 | 88.33 | 93.69 | 70.17 |
| Factuality | 512 | 47 | 8 | 93.50 | 87.21 | 94.04 | 69.97 |
| Logic | 256 | 47 | 5 | 93.69 | 85.88 | 93.61 | 52.47 |
| Logic | 512 | 35 | 7 | 93.54 | 85.34 | 93.26 | 51.48 |
| Science | 256 | 34 | 3 | 90.42 | 83.45 | 92.10 | 63.42 |
| Science | 512 | 34 | 3 | 90.72 | 84.28 | 93.99 | 65.32 |

## Protocol

Each domain/arm independently searches64 layers with Adam lr.001,weight decay.0001,seed42,max100epochs,patience10. Joint VAL mean Step/Prefix AUROC then mean AP then lower marginal BCE chooses the frozen selected model. TEST runs once per arm/domain; independent saved-only checks recompute all64 selected VAL predictions, global selection, TEST metrics/IDs/labels/coverage, checkpoint and prediction hashes. Additional independent model replay is WAIVED by direct human instruction.

Batch size and optimizer updates per epoch change together. This is a one-seed descriptive comparison and does not isolate a causal mechanism. Original feature banks remain; no volume expansion or source deletion. Up to4 cards,aggregate<=3.56USD/hour,hard1hour including setup,immediate deletion on completion or at the deadline.
