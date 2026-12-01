# Learnable exponential pooling

Test whether learning the two existing positional decay coefficients improves Step and Prefix discrimination. Keep the original exponential family and original fixed-exponential detection heads. No previous-state conditioning or content scorer is added.

| Configuration | Step pooling | Prefix pooling | Additional parameters | Status |
|---|---|---|---|---|
| Simple Streaming (learnable exponential) | exp(beta_S * relative token position), beta_S initialized at 3 | exp(beta_P * absolute visible token position), beta_P initialized at 0.003 | 2 direct unconstrained scalars | Independently CPU accepted |

Both scalars are shared across positions in each independent layer fit and trained jointly with the heads. Negative coefficients are allowed; no clipping, softplus or positional bias is added. Prefix includes every visible token through the current endpoint, including original steps excluded from supervision. Raw frozen token banks are reused; no backbone inference is needed. Stable endpoint-relative softmax is algebraically identical to absolute positional weighting.

| Training parameter | Value |
|---|---|
| Labels / split | Corrected Qwen, whole-question random 6:2:2 seed43 |
| Domains / layers | Logic and Factuality; 1–64 independently |
| Batch | 256 shuffled supervised positions |
| Optimizer | Adam; lr 0.001; weight decay 0.0001, including both new scalars |
| Training seed / epochs / patience | 42 / 100 / 10 |
| Loss | Original three-state cross entropy |
| Selection | VAL mean Step/Prefix AUROC, then mean AP, then lower marginal BCE |
| TEST | Frozen selected checkpoint once per domain |
| Acceptance | Source/gradient/causality gates; saved prediction ID, label, coverage and independent numeric checks |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) |  |  | 90.44 |  | 90.19 |
| Simple Streaming (learnable exponential) |  |  | 90.75 |  | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) |  |  | 84.04 |  | 89.00 |
| Simple Streaming (learnable exponential) |  |  | 84.90 |  | 88.97 |

## Selected coefficients

| Domain | Layer | Epoch | Step coefficient | Prefix coefficient |
|---|---:|---:|---:|---:|
| Logic | 47 | 2 | 2.9733901 | 0.0018364734 |
| Factuality | 47 | 3 | 2.9818842 | 0.0021474976 |

All 128 independent fits and two frozen TEST evaluations passed saved-array CPU acceptance. Existing controls were not retrained. Runtime pooling implementations use the same exponential equations; fused FP32 reduction-order differences passed reference value and coefficient-gradient checks. Initial Logic loading admission failed before epochs for three layers; healthy fits were preserved and failed layers recovered. No per-domain mechanism conclusion is inferred.

Runtime source-pin limitation: one first-wave fit (Fact layer 7) overlapped deployment; its live file hash does not conclusively identify the already-loaded Python implementation. Both implementations are preserved and reference-gated. Both selected models are post-deployment layer 47. See result/SOURCE_IDENTITY_CLARIFICATION.json; no refit or replay was performed.
