# Prefix-only token adaptation and residual readout

Isolate Step from token adaptation, then test an additional zero-initialized Prefix residual path. This does not guarantee error-history specificity or preservation of pre-error ranking.

| Configuration | Step | Conditional Prefix logit | Weight decay | Status |
|---|---|---|---|---|
| A: Prefix adapter only | Original frozen pool e_t | wP^T adapted_prefix+betaP | All1e-4 | Logic/Fact accepted |
| A+B: Prefix adapter residual | Original frozen pool e_t | wP^T c_t+betaP+wResidual^T adapted_prefix | Adapter/residual1e-3; others1e-4 | Logic/Fact accepted |

The backbone and original exponential pooling weights are frozen; original linear head parameters remain trainable. Adapted Prefix uses rank64 h+U GELU(Vh) and query score .003*j+uP^T adapted_h. Only the Prefix conditional branch trains the adapter. No true history labels enter the forward pass. Controls reuse fixed exponential and previously accepted shared-adapter dual-query results, without retraining.

| Training parameter | Value |
|---|---|
| Model / labels | Qwen3.8-27B, corrected seed43 question-family split |
| Domains / candidates | Logic, Fact; each arm independently64layers |
| Batch / optimizer |256 positions, shuffled; Adam lr.001|
| Seed / epochs / patience |42 /100 /10|
| Adapter / width |Rank64, no biases; width5120|
| Initialization |Original main heads first; U/query/residual readout zero; V random|
| Selection |Joint VAL mean AUROC, AP, lower marginal BCE|
| TEST |Selected frozen model once per arm/domain; saved-only subsequent diagnostics|
| Resource |Four approved4090s, disjoint layer ownership, measured safe automatic refill|

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (shared adapter, dual queries) |  |  | 89.25 |  | 88.97 |
| Simple Streaming (Prefix adapter only) |  |  | 90.98 |  | 90.07 |
| Simple Streaming (Prefix adapter residual) |  |  | 91.22 |  | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (shared adapter, dual queries) |  |  | 84.61 |  | 89.05 |
| Simple Streaming (Prefix adapter only) |  |  | 84.99 |  | 87.83 |
| Simple Streaming (Prefix adapter residual) |  |  | 81.82 |  | 88.26 |

Missing domain cells are unrequested for this run. Controls reused without retraining. No additional detector replay, mechanism claim or motivation-document adoption.
