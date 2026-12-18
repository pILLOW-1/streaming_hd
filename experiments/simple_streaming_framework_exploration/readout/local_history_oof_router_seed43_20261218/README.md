# Local and historical Prefix router

Can a causal router predict which event expert to trust? Each domain uses its own detector. Both frozen experts share Step scores and maintain separate filter histories.

| Configuration | Prefix output |
|---|---|
| Local | Original WD 0.01 |
| History | Frozen Step E2, previous retained-step mean plus current step |
| Equal | Mean of saved expert outputs |
| Router | Convex mixture with a learned per-step sigmoid weight on History |

| Training parameter | Value |
|---|---|
| Split / seed | 43 / 42 |
| Layer | Logic 48, Fact 47, Science 47 |
| Expert predictions | Three grouped out-of-fold TRAIN fits. Adam 0.001, WD 0.01, original VAL-selected epoch counts, complete trajectories targeting 256 positions. Fit local first, then history events using the fold-specific frozen Step. |
| Router inputs | Unit-normalized current step and exclusive previous mean, cosine, current and previous q and expert Prefix scores, signed disagreement |
| Target | Expert closer to the binary Prefix target. Weight BCE by absolute probability disagreement, zero on ties. |
| Optimization | Zero-initialized linear sigmoid, full batch Adam 0.01, WD 0.0001, up to 100 epochs, patience 10 |
| Selection | Router VAL Prefix AUROC, then AP, lower BCE. Freeze before one TEST evaluation. |

Only ordered retained_original_step_ids contribute on all splits. Frozen token states retain original text context. Labels serve as training targets and evaluation groups only. Use hash-verified saved expert scores on VAL and TEST. No additional replay, waived by user instruction. Verify saved IDs, labels, coverage and independent AUROC. TEST splits have previously been inspected.

Status: 3/3 domains independently checked from saved scores.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 91.404 | 90.126 | 87.380 |
| History | 91.404 | 90.126 | 87.380 |
| Equal | 91.404 | 90.126 | 87.380 |
| Router | 91.404 | 90.126 | 87.380 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 93.960 | 93.191 | 91.604 |
| History | 93.960 | 93.191 | 91.604 |
| Equal | 93.960 | 93.191 | 91.604 |
| Router | 93.960 | 93.191 | 91.604 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 85.690 | 87.344 | 86.201 |
| History | 85.690 | 87.344 | 86.201 |
| Equal | 85.690 | 87.344 | 86.201 |
| Router | 85.690 | 87.344 | 86.201 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 86.191 | 90.588 | 77.535 |
| History | 86.362 | 90.496 | 73.454 |
| Equal | 86.527 | 90.708 | 77.663 |
| Router | 86.434 | 90.705 | 77.850 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 94.999 | 95.045 | 94.652 |
| History | 95.518 | 95.275 | 94.441 |
| Equal | 95.622 | 95.265 | 95.653 |
| Router | 95.459 | 95.281 | 95.687 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 53.890 | 72.663 | 64.852 |
| History | 52.783 | 71.273 | 57.904 |
| Equal | 53.171 | 72.384 | 64.334 |
| Router | 53.334 | 72.302 | 64.635 |

## Step VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 94.423 | 90.108 | 84.354 |
| History | 94.423 | 90.108 | 84.354 |
| Equal | 94.423 | 90.108 | 84.354 |
| Router | 94.423 | 90.108 | 84.354 |

## Step VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 95.749 | 93.483 | 89.889 |
| History | 95.749 | 93.483 | 89.889 |
| Equal | 95.749 | 93.483 | 89.889 |
| Router | 95.749 | 93.483 | 89.889 |

## Step VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 89.988 | 87.083 | 83.158 |
| History | 89.988 | 87.083 | 83.158 |
| Equal | 89.988 | 87.083 | 83.158 |
| Router | 89.988 | 87.083 | 83.158 |

## Prefix VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 86.702 | 88.909 | 74.049 |
| History | 85.867 | 89.181 | 69.546 |
| Equal | 86.326 | 89.201 | 74.521 |
| Router | 86.613 | 89.210 | 74.723 |

## Prefix VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 91.166 | 93.695 | 92.533 |
| History | 90.652 | 93.963 | 94.075 |
| Equal | 91.026 | 93.958 | 94.710 |
| Router | 91.244 | 93.965 | 94.642 |

## Prefix VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local | 59.513 | 66.791 | 64.279 |
| History | 56.724 | 67.079 | 56.581 |
| Equal | 57.693 | 67.214 | 63.850 |
| Router | 58.409 | 67.236 | 64.194 |
