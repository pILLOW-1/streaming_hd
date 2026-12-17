# Qwen future-only state writes

Separate current errors from evidence that persists into later steps.

| Configuration | Output | State write |
|---|---|---|
| FutureWrite | Detached Step plus history | Detached Step logit plus zero-initialized linear residual, supervised by later Prefix losses |

| Parameter | Value |
|---|---|
| Fixed layers Logic / Fact / Science | 48 / 47 / 47 |
| Split / optimizer seed | 43 / 42 |
| Adam LR / weight decay | 0.001 / 0.01 |
| Trajectories | Complete retained steps in original order, at least 256 positions per batch except the tail |
| Epochs / patience | 100 / 10 |

Use original frozen token features and exponential pooling. Labels serve only as targets. Select by mean Step and Prefix VAL AUROC, then AP and lower BCE. No TEST. [Three domains verified](result/RESULTS.md). Frozen TEST added after validation by user request.
