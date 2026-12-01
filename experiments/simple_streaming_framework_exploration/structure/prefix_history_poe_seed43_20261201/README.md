# Prefix-only history PoE

Ask whether separately supervised historical priors change the main heads' training signal while preserving fixed-exponential readouts and valid ordered state probabilities.

| Configuration | Main heads | History branches | Loss | Status |
|---|---|---|---|---|
| Simple Streaming (Prefix-only history PoE) | Original fixed-exponential linear Step/conditional Prefix, bitwise matched initialization | One zero-initialized linear conditional-Prefix head on previous ORIGINAL Step Prefix pool; CE gradients stopped | Three-state CE plus only conditional-Prefix history BCE | Logic/Fact independently accepted |

History Prefix BCE is masked by Y=0 and averaged over the full position batch. Only the Prefix prior participates during training and inference; Step has no history prior and no auxiliary Step BCE. No true history labels enter forward computation. The previous input is zero only at original Step0; gaps in supervised retained positions must not shift the preceding original Step. No MIL, HaMI, explicit A2 memory, recovery loss, prior removal at TEST or new sampling policy.

| Training parameter | Value |
|---|---|
| Model / data | Frozen Qwen3.8-27B, corrected whole-question-family random622 seed43 |
| Domains / candidates | Logic, Factuality; layers1-64 independently |
| Batch / optimizer | 256 positions; Adam lr.001 wd.0001 |
| Seed / epochs / patience | 42 / 100 / 10 |
| Pooling | Step fixed3, Prefix fixed.003; original raw unnormalized features |
| Initialization | Original two main heads exactly matched, then Prefix history weights/biases zero |
| Selection | Joint VAL mean AUROC, AP, lower marginal BCE |
| TEST | One selected frozen model/domain |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 |  | 90.44 | 93.52 | 90.19 |
| Simple Streaming (Prefix-only history PoE) | 79.53 |  | 90.44 | 93.52 | 90.19 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 |  | 84.04 | 90.78 | 89.00 |
| Simple Streaming (Prefix-only history PoE) | 61.34 |  | 84.04 | 90.78 | 89.00 |

Logic/Fact: 128 independent candidates and two frozen TEST evaluations passed saved-prediction CPU acceptance. Other domains were not requested for this run. No new reference training, extra model replay, mechanism claim or motivation-document adoption.

## Fixed-positive-pool history diagnostics

History means an earlier retained Prefix label is1, excluding the current position. Keep all task positives; split only negatives by history. AUROC in percent, saved TEST predictions only.

| Domain | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|
| Logic | 93.34 | 84.94 | 92.58 | 54.05 |
| Factuality | 93.17 | 87.49 | 93.16 | 69.91 |
