# A2 loss exploration: updated annotations, seed43

These results use corrected annotations and the active seed43 question-family split. They are separate from the parent old-label seed42 results. AUROC (%); empty cells have no accepted result.

| Configuration | Design |
|---|---|
| Original A2 | Reuse the accepted active seed43 reference. |
| [A2 + post-error ranking](configurations/post_error_ranking.md) | Original four post-error output-logit ranking terms; joint VAL selection. |

## Step TEST AUROC

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Original A2 |  |  | **87.48** |  | **90.19** |
| A2 + post-error ranking |  |  |  |  | 90.12 |

## Prefix TEST AUROC

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
|---|---:|---:|---:|---:|---:|
| Original A2 |  |  | **83.87** |  | **90.04** |
| A2 + post-error ranking |  |  |  |  | 89.96 |

Factuality selected L47,epoch3,lambda0.1. Both TEST AUROCs are slightly below the reused original A2; this run does not demonstrate an improvement. [Exact accepted result](result/Factuality.json) · [Result index](result/index.json).
