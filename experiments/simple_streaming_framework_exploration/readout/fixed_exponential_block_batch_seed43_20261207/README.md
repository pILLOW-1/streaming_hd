# Fixed exponential: fixed-size mixed trajectory blocks

Motivation: isolate fixed position counts while preserving contiguous within-trajectory ordering, original representations, heads and CE3.

| Configuration | Batch | Status |
|---|---|---|
| Fixed exponential blocks256 | Multiple contiguous trajectory blocks,256 positions total | 3/3 domains independently accepted |
| Fixed exponential blocks512 | Multiple contiguous trajectory blocks,512 positions total | 3/3 domains independently accepted |

| Training parameter | Value |
|---|---|
| Data | Corrected Qwen Random43; Logic,Fact,Science |
| Layers |64 independent layers per arm/domain |
| Pools |Original fixed exp3 Step,exp.003 Prefix with full original history; unnormalized FP32 |
| Heads/objective |Original10242parameter heads,original three-state CE |
| Optimizer |Adam lr.001 wd.0001 seed42 max100epochs patience10 |
| Selection |Joint VAL mean AUROC,AP,lower BCE independently across64layers per arm/domain |
| TEST |Frozen selected detector once, independent saved-only verification |
| Resources |At most4 GPUs <=3.56USD/hour, hard1hour, immediately close on completion |

Every epoch permutes trajectories and consumes their positions in chronological order. Chunks from different trajectories can share a batch; the last batch retains its valid shorter length. No repeats or drops. Fixed Prefix features retain all original visible history. Different update counts are recorded, not held constant. No source/feature deletion or volume expansion.



## Verified results

[Results](result/RESULTS.md). Status: COMPLETE_INDEPENDENTLY_ACCEPTED.
