# Accepted-iteration TRAIN/VAL curves

All nine fixed probes completed in 14.40 minutes from budget start to GPU deletion. Maximum1000 accepted LBFGS iterations; original stopping rules retained. No TEST loading, scoring or selection.

The x axis counts accepted LBFGS updates, not line-search trials. Orange marks the former100-iteration budget. Curves end at the actual native stopping condition. Parameter/objective-change stopping does not imply meeting the gradient tolerance.

| Domain | Representation | Layer | Updates | VAL100 (%) | Final VAL (%) | Change (pp) | Best VAL (%) | Best update |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logic | last | 1 | 101 | 58.05 | 58.05 | +0.00 | 59.54 | 27 |
| Logic | e | 51 | 224 | 55.26 | 55.59 | +0.33 | 59.12 | 11 |
| Logic | c | 1 | 63 | — | 59.25 | — | 62.88 | 13 |
| Factuality | last | 4 | 107 | 61.80 | 61.80 | +0.00 | 62.77 | 26 |
| Factuality | e | 36 | 178 | 66.41 | 66.53 | +0.12 | 66.78 | 66 |
| Factuality | c | 39 | 227 | 73.12 | 73.44 | +0.32 | 73.44 | 224 |
| Science | last | 8 | 407 | 58.94 | 57.50 | -1.44 | 59.49 | 89 |
| Science | e | 28 | 351 | 57.03 | 56.36 | -0.68 | 61.32 | 36 |
| Science | c | 29 | 940 | 60.02 | 55.81 | -4.21 | 64.13 | 22 |

last = SAPLMA endpoint; e = Streaming Step pool; c = Streaming Prefix pool.

Science TRAIN BCE falls while final VAL drops relative to100: endpoint −1.44pp, e −0.68pp, c −4.21pp. Fact c improves +0.32pp; most Logic/Fact changes are small. These within-run descriptive comparisons are not TEST results or evidence that frozen states have no usable information. Best VAL describes this trajectory only.

Use the100th point of this run as comparator. Device arithmetic and max_eval125→1250 may differ from the old100-iteration execution; historical bitwise identity is not claimed.

![VAL AUROC](figures/val_auroc.png)

![TRAIN loss](figures/train_loss.png)

Raw features, no normalization. Previous adjacent original Prefix1/current Step0; current Prefix0 is positive. Instrumentation passed exact native model/optimizer state comparison on synthetic data. Final metrics independently recomputed from saved TRAIN/VAL logits/scores, without model replay. Current TEST rows removed before admission.

Two initial loader failures happened before optimization: a legacy full-container count assertion conflicted with the filtered TRAIN/VAL plan. A TRAIN/VAL-only physical-container adapter fixed admission. Healthy Science fits were preserved; failed groups had no fitted candidates. R1/R2 sources retained; objective and scientific eligibility unchanged.
