# Three event-specific within-step token pools

Compare one shared token distribution with a separate distribution for new error, correction and re-entry. Run after acceptance of the shared-pool experiment.

| Configuration | Token scorer | Pooling | Parameters |
|---|---|---|---|
| Error-state filter (three learnable token pools; current-step heads; stop-gradient; trajectory batch) | Shared 5120-to-256 MLP trunk and a 256-to-3 final linear layer | Separate token softmax for each event | 1,327,622 per layer |

| Training parameter | Setting |
|---|---|
| Data and layers | Frozen Qwen, corrected seed43, Logic, Factuality and Science. All 64 layers per domain |
| History | Ordered retained original step IDs on TRAIN, VAL and TEST. Labels used as targets only |
| Initialization | Copy the control scorer's final weight and bias into each independent row, giving identical initial pools |
| Batch | Complete shuffled trajectories to 256 retained positions with overflow |
| Objective | Mean Step BCE plus mean Prefix BCE. Detach q in both recurrent terms |
| Optimizer | Adam, lr 0.001, weight decay 0.0001, seed 42, up to 100 epochs, patience 10 |
| Selection | Joint VAL mean AUROC, mean AP, lower BCE. Evaluate frozen selected TEST checkpoint once |
| Contrasts | Compare Step and Prefix TEST AUROC and Prefix A_post against the shared-pool control |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 87.14 | 92.12 |  | 87.76 |
| Error-state filter (three learnable token pools; current-step heads; stop-gradient; trajectory batch) |  | 86.53 | 90.45 |  | 87.65 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 77.64 | 86.67 |  | 88.71 |
| Error-state filter (three learnable token pools; current-step heads; stop-gradient; trajectory batch) |  | 78.15 | 87.10 |  | 89.91 |
