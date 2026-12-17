# Original QF on Qwen

Test whether current and later Prefix losses together supervise the write residual more effectively than later losses alone.

| Configuration | Step | Current Prefix and state write |
|---|---|---|
| QF | Linear sigmoid | Detached Step logit plus zero-initialized linear residual, followed by sigmoid and the original recurrence |

| Parameter | Value |
|---|---|
| Fixed layers Logic / Fact / Science | 48 / 47 / 47 |
| Split / training seed | 43 / 42 |
| Adam LR / weight decay | 0.001 / 0.01 |
| Epochs / patience | 100 / 10 |
| Batch | Whole shuffled trajectories through at least 256 positions except the tail |
| Loss | Sum of Step and Prefix BCE averaged over positions |

Only ordered retained steps enter training, history and evaluation. Frozen token features follow original text. Labels serve only as targets. Select by mean VAL AUROC, then AP and lower BCE. Save separate Step and Prefix probabilities without clipping one to the other. [Three domains verified](result/RESULTS.md). One frozen TEST per domain.

## Reproduction scope

This port uses the L210 QF equations with the same GPU trainer as FutureWrite. The residual receives both current and later Prefix gradients. The trajectory permutation uses NumPy default_rng as in the GPU control. The original Cetus script uses RandomState and clips probabilities before BCE. This is a matched architecture comparison, not a bitwise reproduction. The stored diagnostic counts TEST positions with Prefix below Step by more than 1e-6.
