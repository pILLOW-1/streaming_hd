# Qwen interval persistence

Can changes within an interval identify whether its initial Prefix state survived every retained step? A reversal followed by a return counts as a change.

| Arm | Linear probe input |
|---|---|
| D1 | Current step |
| D2 | Start and current steps |
| D3 | Current minus start |
| D4 | Mean over (start, current] minus start |
| D5 | D2 concatenated with D4 |

| Training parameter | Setting |
|---|---|
| Qwen layers | Logic 48, Fact 47, Science 47 from WD 0.01 |
| Split / fit seed | 43 / 42 |
| History | Ordered retained_original_step_ids only. Frozen token states follow the original text. |
| Pool | Fixed exponential |
| Fits | Independent by domain, arm and lag (1, 2, 4, 8, 16, 32, 64) |
| Optimization | Adam, lr 0.001, WD 0.01, 15 epochs, batch 512, BCE |
| Inputs | No coordinate standardization. No labels as inputs. |
| Evaluation | All eligible VAL windows, no selection or TEST. Independent replay waived by instruction. |

TRAIN pools unresolved and recovered starts. VAL separates these groups. Matched AUROC counts only positive-negative pairs with equal lag and equal floor-log2 bins of start position, prior Prefix-positive count plus one and prior Step-positive count plus one. Ties count half. Empty cells have no comparable pairs. Overlapping windows are dependent.

Science uses science.py to materialize one representation at a time after the original implementation exhausted memory before fitting. Logic and Fact use train.py. Each lag has a separate probe per representation. U and R are pooled for fitting. VAL strata use ground truth solely for analysis. No inference on TEST.

Status Logic, Factuality, Science verified on VAL. 3/3 domains. [Results](result/RESULTS.md)
