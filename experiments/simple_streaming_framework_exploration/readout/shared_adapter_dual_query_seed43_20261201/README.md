# Shared token adapter and dual-query pooling

Test whether task adaptation of frozen raw token features and task-specific token selection improve error detection. Add one component at a time; do not interpret aggregate gains as a recovery mechanism.

| Configuration | Shared adapter | Step/Prefix queries | Matched control | Status |
|---|---|---|---|---|
| Shared adapter, fixed queries | Train rank64 U/V | Fixed zero; original exponential weights | Fixed exponential Simple Streaming | Logic/Fact accepted |
| Shared adapter, dual queries | Train rank64 U/V | Train uS/uP from zero | Shared adapter with fixed queries | Logic/Fact accepted |

Frozen backbone. Original main heads initialized first; U and queries zero, V random. Heads and ordered state probabilities unchanged. No PoE, memory, auxiliary loss or altered sampling.

| Training parameter | Value |
|---|---|
| Model / labels | Qwen3.8-27B; unchanged corrected seed43 question-family split |
| Candidates | Two arms x Logic/Fact x64layers =256 independent fits |
| Batch / optimizer | 256 shuffled positions; Adam lr.001 wd.0001 |
| Seed / epochs / patience | 42 / 100 / 10 |
| Adapter | d5120, r64; h+U GELU(Vh), no biases |
| Parameters | Fixed queries665602; dual queries675842 |
| Selection | Joint VAL mean AUROC, AP, lower marginal BCE |
| TEST | Frozen selected model once per arm/domain |

Independent fits may share immutable BF16 banks. Optimizer states, initialization, order RNG, early stopping and VAL selection stay independent. Linear heads can be pushed through weighted pooling algebraically; optimized outputs and all parameter gradients must match a materialized adapted-token reference before fits.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (shared adapter, fixed queries) |  |  | 90.68 |  | 89.32 |
| Simple Streaming (shared adapter, dual queries) |  |  | 89.25 |  | 88.97 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (shared adapter, fixed queries) |  |  | 83.52 |  | 88.62 |
| Simple Streaming (shared adapter, dual queries) |  |  | 84.61 |  | 89.05 |

Missing domain cells are unrequested for this run. Controls reused without retraining. No additional detector replay, mechanism claim or motivation-document adoption.
