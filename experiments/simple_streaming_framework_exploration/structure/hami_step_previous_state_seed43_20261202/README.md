# HaMI Step with previous-state-conditioned Prefix

Motivation: test token-level evidence selection for new errors together with state-conditioned inheritance/recovery readout. Change only the Step module relative to previous-state conditioning; retain fixed Prefix pooling and both conditional branches.

| Configuration | Step | Prefix | Status |
|---|---|---|---|
| HaMI Step + previous-state conditioned | HaMI token scorer; mean top floor(0.1*n)+1 probabilities | Fixed exponential 0.003; two cloned linear branches mixed by detached previous prediction | Logic/Fact accepted |

| Batch | Optimizer | LR | Weight decay | Seed | Max epochs | Patience |
|---:|---|---:|---:|---:|---:|---:|
| 256 | Adam | 0.001 | 0.0001 | 42 | 100 | 10 |

Corrected question-family seed43 split. Train 64 independent layers per domain. Joint VAL mean AUROC, AP, then lower marginal BCE selects one frozen TEST per domain. Original N/U/R CE only. All original steps, including unsupervised gaps, participate in causal history. Fresh detached history before every update uses eval-mode HaMI without updating BN or sampling dropout; current supervised batch uses original training BN/dropout. Prediction uses one causal eval pass. No ground-truth history. No auxiliary loss, adapter, PoE or extra independent replay. Same seed/default initialization, but larger Step changes random draws; shared Prefix initial weights are not guaranteed bitwise matched to S.

Implementation: the original loop and a separately frozen vectorized top-k implementation passed synthetic CUDA forward, all-parameter gradient and BN-state comparisons (maximum output error 2.4e-7). Running original fits continue unchanged; only newly admitted layers use the vectorized version. Both implementations share the same model, loss, optimizer, batch and selection contract. Four cards remain the limit; delayed completion was explicitly approved.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (previous-state conditioned) |  |  | 91.19 |  | 90.36 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 90.63 |  | 89.63 |
| Simple Streaming (HaMI Step + previous-state conditioned) |  |  | 91.57 |  | 89.60 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) |  |  | 84.88 |  | 89.77 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 84.15 |  | 89.14 |
| Simple Streaming (HaMI Step + previous-state conditioned) |  |  | 85.07 |  | 90.08 |
