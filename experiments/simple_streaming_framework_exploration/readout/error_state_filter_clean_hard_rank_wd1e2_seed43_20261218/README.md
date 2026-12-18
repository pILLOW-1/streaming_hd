# Cross-trajectory hard negative ranking

Can the Step head separate new errors from high-scoring clean steps across trajectories?

| Configuration | Features | Training change |
|---|---|---|
| Hard 10% | Current retained step, fixed exp(3r) pooling | Rank all Step positives above the top 10% of pre-error negatives by Step logit in each batch. Inference is unchanged. |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Fixed layers | Logic 48, Fact 47, Science 47 |
| Heads | Original three linear heads. Stop Step gradients in the filter. |
| Optimizer | Adam, lr 0.001, weight decay 0.01 |
| Batch | Whole shuffled trajectories targeting 256 positions with overflow |
| Loss | Mean Step BCE plus mean Prefix BCE plus ranking with weight 1. Average softplus(negative logit minus positive logit) over all positive and selected negative pairs in the batch. Include entirely clean trajectories. Round up the negative count and skip empty pair sets. |
| Schedule | Up to 100 epochs, patience 10 |

Use ordered retained_original_step_ids on all splits. Frozen token states retain original text context. Labels are training targets or evaluation groups only. Select by mean VAL AUROC, then AP and lower BCE. One frozen TEST per domain on previously inspected splits. Verify saved predictions. Additional replay waived by user instruction.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Hard 10% | 89.98 | 87.55 | 79.89 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Hard 10% | 85.07 | 89.90 | 77.58 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 11 | [Metrics](result/Logic.json) |
| Factuality | 47 | 16 | [Metrics](result/Factuality.json) |
| Science | 47 | 10 | [Metrics](result/Science.json) |
