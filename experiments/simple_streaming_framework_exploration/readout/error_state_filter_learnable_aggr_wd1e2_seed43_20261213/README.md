# Current-step error-state filter with learnable aggregation

Test whether learning which tokens within each retained step matter improves new-error, correction and re-entry detection.

| Configuration | Step input | Event inputs | State |
|---|---|---|---|
| Learnable aggregation | Token MLP and within-step softmax | Same learned pool for all three heads | Stop-gradient on q in both recurrent updates |

| Training parameter | Setting |
|---|---|
| Data | Qwen corrected seed43, ordered retained original steps only, all splits |
| Token scorer | 5120 to 256, SafeBatchNorm, ReLU, dropout 0.3, linear scalar |
| Parameters | 1,327,108 trainable per layer, including the shared token scorer |
| Optimization | Adam 0.001, weight decay 0.01, seed 42, two marginal BCE losses |
| Batches | Whole shuffled trajectories to at least 256 retained steps, final remainder included |
| Selection | 64 layers per domain, up to 100 epochs, patience 10. Joint VAL mean AUROC, then mean AP, then lower marginal BCE |
| Evaluation | One frozen TEST per domain after all candidates. Original IDs and saved prediction metrics verified |

**Status** 3 of 3 requested domains independently verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 86.04 | 91.98 |  | 88.69 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.34 | 86.05 |  | 89.23 |
