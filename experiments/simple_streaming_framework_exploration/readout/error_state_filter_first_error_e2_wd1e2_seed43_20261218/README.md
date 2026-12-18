# E2 first and subsequent errors

Test whether separating first-error detection from later errors prevents early false positives from accumulating.

| Configuration | Features | Inference |
|---|---|---|
| E2 | Fixed exp(3r) pooling within the current retained step, four linear heads | Use predicted ever-error mass M=p+w to mix first and subsequent errors. With Step=(1-M)first+Mq, update p=Step+(1-q)[p(1-rho)+w eta] and w=(1-q)[p rho+w(1-eta)] simultaneously. |

| Training parameter | Value |
|---|---|
| Split / training seed | 43 / 42 |
| Optimizer | Adam, lr 0.001, decay 0.01 |
| Batch | Full shuffled trajectories targeting 256 positions with overflow |
| Loss | Step BCE uses the first head until and including the first retained Prefix positive and the subsequent head thereafter. Add marginal Prefix BCE. Detach both Step heads in the filter. Average over retained positions. |
| Schedule | 100 epochs maximum, patience 10 |
| Depth | Logic 48, Fact 47, Science 47 fixed |

Only ordered retained_original_step_ids participate on every split. Frozen token states retain original text context. Labels are targets only. Select by joint VAL mean AUROC, then AP and lower BCE. One frozen TEST per domain. Verify saved predictions, no additional replay. Previously inspected TEST split.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| E2 | 91.70 | 89.70 | 87.14 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| E2 | 85.85 | 89.21 | 77.56 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 8 | [Metrics](result/Logic.json) |
| Factuality | 47 | 7 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |

## First error versus clean history on TEST

Use the mixed Step score. Include retained rows before any earlier positive retained Prefix, excluding Prefix-only positives on those rows. Saved scores only.

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| WD | 93.01 | 92.54 | 92.25 |
| E2 | 93.08 | 91.84 | 90.94 |
