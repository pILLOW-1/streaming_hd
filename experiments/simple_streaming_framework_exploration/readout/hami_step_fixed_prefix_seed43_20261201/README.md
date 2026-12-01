# HaMI Step with fixed exponential Prefix

Test whether a token-level HaMI Step readout improves the original Simple Streaming framework while retaining its causal fixed exponential Prefix representation and ordered three-state CE.

| Configuration | Step | Prefix | Objective | Status |
|---|---|---|---|---|
| HaMIStepFixedPrefix | HaMI scorer and top 10% plus one token probability mean | Original fixed exponential and linear conditional head | Original N/U/R CE | Logic/Fact independently accepted; remaining domains on Cetus |

No explicit error memory, MIL objective, recovery loss or additional gating. Reuse frozen raw features. Existing fixed-exponential and external baselines are reference-only.

| Training parameter | Value |
|---|---|
| Data | Corrected Qwen whole-question-family seed43 random6:2:2 |
| Domains / candidates | Logic, Factuality; each layers 1-64 |
| Batch / optimizer | 256 positions; Adam lr0.001, wd0.0001 |
| Seed / epochs / patience | 42 / 100 / 10 |
| Token scorer | Linear5120x256, BN, ReLU, dropout0.3, scalar linear |
| Selection | Joint VAL mean AUROC, then AP, then lower marginal BCE |
| TEST | Selected frozen checkpoint once per domain |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 90.63 |  | 89.63 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 84.15 |  | 89.14 |

Logic/Fact: 128 independent candidates and two frozen TEST evaluations passed saved-prediction CPU acceptance. Other domain cells remain blank until independently accepted. No new reference training, extra model replay, mechanism claim or motivation-document adoption.

Initialization scope: seed and default initialization rule are unchanged, but the larger Step module consumes different random draws before Prefix initialization. Common Prefix weights are not bitwise matched; small Prefix differences do not isolate a Step-scoring causal effect. See result/INITIALIZATION_SCOPE.json.
