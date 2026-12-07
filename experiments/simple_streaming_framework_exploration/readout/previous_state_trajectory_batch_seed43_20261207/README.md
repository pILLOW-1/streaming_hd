# Previous-state conditioned Simple Streaming with trajectory batches

Test whether complete-trajectory batches improve the detached previous-state-conditioned detector. Only the batch sampler changes from random supervised positions. Existing raw token sources are reused; generator and pooling stay frozen.

| Configuration | Step | Prefix | Batch |
|---|---|---|---|
| Previous-state conditioned, trajectory batch | Original linear e head | Original two c heads, detached own previous Prefix | Complete trajectories until at least256 supervised positions |

| Training parameter | Value |
|---|---|
| Models / domains | Qwen Logic, Fact, Science |
| Candidates |64 independent layers per domain |
| Optimizer | Adam, lr0.001, weight decay0.0001 |
| Seed / epochs / patience |42 /100 /10 |
| Split | Corrected-label seed43 |
| Selection | Joint VAL mean Step/Prefix AUROC, AP, lower marginal BCE |
| Evaluation | Frozen selected TEST once; independent metrics/ID/label/coverage from saved predictions |
| Resources | At most4 GPUs,3.56USD/hour, at most1hour; immediate teardown |

All original intermediate steps participate in causal state propagation without label inputs. Every trajectory resets previous Prefix to0. Every optimizer update refreshes the batch trajectories' detached rollout; no stale gate cache or repeated history inside a batch. The original control is reused without refitting. Extra independent model replay is WAIVED by direct human instruction.

Status: all three domains independently accepted;192 candidates completed in31.42minutes. All four pods deleted, actual API absence verified; original feature banks and3600GB network volume retained.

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


## Verified results

[Results](result/RESULTS.md). Status: COMPLETE_INDEPENDENTLY_ACCEPTED.

## Cetus Math and Multi-hop extension

[Protocol and execution status](extensions/cetus_math_multihop_20261207/README.md). These two independent64-layer searches reuse accepted full-step FP32 pools and keep the original15363-parameter model and selection protocol. Unfinished result cells remain blank.
