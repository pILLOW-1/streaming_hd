# ReProbe Step with fixed Prefix and trajectory batches

Only the Step reader changes from fixed exponential to step-local ReProbe512L1H16 with masked mean and MLP. Preserve original raw fixed-exponential Prefix, its initialization,CE3,Adam and complete-trajectory batches. Frozen single LLM layer per candidate; no cross-step probe attention or future tokens.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 80.57 | 85.84 | 91.18 | 93.77 | 90.11 |
| Simple Streaming (ReProbe Step + fixed Prefix; trajectory batch) |  |  | 90.72 |  | 89.24 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Fixed exponential (trajectory batch) | 65.34 | 77.67 | 85.03 | 91.02 | 89.14 |
| Simple Streaming (ReProbe Step + fixed Prefix; trajectory batch) |  |  | 85.03 |  | 88.17 |

## Selected model and decomposition

| Domain | Layer | Epoch | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 50 | 3 | 91.57 | 87.12 | 92.78 | 69.61 |
| Logic | 44 | 5 | 93.23 | 85.10 | 93.55 | 53.76 |

## Selection and evaluation

Each domain independently searches64 layers. Adam lr0.001,weight decay0.0001,seed42,max100 epochs,patience10. Joint VAL mean AUROC,mean AP,lower marginal BCE selects the model. Frozen TEST runs once per domain; all64 saved VAL predictions and selected TEST predictions receive independent metric/ID/label/coverage/hash checks. Additional independent model replay is WAIVED by direct human instruction. Reference values are published rounded fixed-exponential trajectory-batch TEST AUROC, reused without refitting. One-seed architecture comparison; optimizer-batch membership is preserved. No statistical significance or causal failure mechanism is established.
