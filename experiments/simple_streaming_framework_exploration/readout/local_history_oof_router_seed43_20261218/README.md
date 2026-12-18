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

Status: 1/3 domains independently checked from saved scores.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 90.126 |  |
| History |  | 90.126 |  |
| Equal |  | 90.126 |  |
| Router |  | 90.126 |  |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 93.191 |  |
| History |  | 93.191 |  |
| Equal |  | 93.191 |  |
| Router |  | 93.191 |  |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 87.344 |  |
| History |  | 87.344 |  |
| Equal |  | 87.344 |  |
| Router |  | 87.344 |  |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 90.588 |  |
| History |  | 90.496 |  |
| Equal |  | 90.708 |  |
| Router |  | 90.705 |  |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 95.045 |  |
| History |  | 95.275 |  |
| Equal |  | 95.265 |  |
| Router |  | 95.281 |  |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 72.663 |  |
| History |  | 71.273 |  |
| Equal |  | 72.384 |  |
| Router |  | 72.302 |  |

## Step VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 90.108 |  |
| History |  | 90.108 |  |
| Equal |  | 90.108 |  |
| Router |  | 90.108 |  |

## Step VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 93.483 |  |
| History |  | 93.483 |  |
| Equal |  | 93.483 |  |
| Router |  | 93.483 |  |

## Step VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 87.083 |  |
| History |  | 87.083 |  |
| Equal |  | 87.083 |  |
| Router |  | 87.083 |  |

## Prefix VAL AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 88.909 |  |
| History |  | 89.181 |  |
| Equal |  | 89.201 |  |
| Router |  | 89.210 |  |

## Prefix VAL A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 93.695 |  |
| History |  | 93.963 |  |
| Equal |  | 93.958 |  |
| Router |  | 93.965 |  |

## Prefix VAL A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Local |  | 66.791 |  |
| History |  | 67.079 |  |
| Equal |  | 67.214 |  |
| Router |  | 67.236 |  |
