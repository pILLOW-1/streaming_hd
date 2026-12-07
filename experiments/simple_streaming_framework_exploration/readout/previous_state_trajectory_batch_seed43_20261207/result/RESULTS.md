# Previous-state conditioned Simple Streaming: trajectory batches

Only the sampler changes. Preserve raw fixed-exponential pools, all original steps in the causal rollout, detached own previous Prefix, original heads and CE3. Shuffle complete trajectories, accumulate at least256 retained positions per batch, permit overflow, and refresh each batch trajectory once per optimizer update.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Simple Streaming (previous-state conditioned) | 79.85 | 85.35 | 91.19 | 93.52 | **90.36** |
| Simple Streaming (previous-state conditioned; trajectory batch) | **80.57** | **87.29** | **91.30** | **93.53** | 89.93 |


## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Simple Streaming (previous-state conditioned) | 61.61 | 75.82 | **84.88** | 90.49 | 89.77 |
| Simple Streaming (previous-state conditioned; trajectory batch) | **66.59** | **76.67** | 84.08 | **90.81** | **89.95** |


## Selected model and decomposition

| Domain | Layer | Epoch | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |
|---|---:|---:|---:|---:|---:|---:|
| Factuality | 47 | 5 | 92.89 | 87.24 | 94.78 | 70.52 |
| Logic | 35 | 4 | 93.59 | 86.18 | 93.23 | 50.52 |
| Science | 47 | 3 | 91.46 | 86.13 | 93.54 | 64.16 |

| Multi-hop | 34 | 9 | 95.90 | 92.24 | 95.82 | 70.81 |

| Math | 35 | 3 | 91.77 | 79.58 | 96.79 | 58.75 |

## Selection and evaluation

Each domain independently searches64 layers. Adam lr0.001,weight decay0.0001,seed42,max100 epochs,patience10. Joint VAL mean AUROC,mean AP,lower marginal BCE selects the model. Frozen TEST runs once per domain; all64 saved VAL predictions and selected TEST predictions receive independent metric/ID/label/coverage/hash checks. Additional independent model replay is WAIVED by direct human instruction. Reference values are published rounded TEST AUROC from the structure summary, reused without refitting. One-seed comparison; batch/update counts change together and no mechanism is established.
