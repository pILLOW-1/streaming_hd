# State-conditioned Step detection

Can predicted unresolved state distinguish new errors from inherited errors?
The previous filtered probability is a causal proxy for the updated posterior.

| Configuration | Step | Prefix |
|---|---|---|
| StateStep | Mix two linear sigmoid heads using predicted unresolved mass | Condition no-new-error transitions on the same two heads |

q=(1-p)*q0+p*q1. Next p=q+p*(1-q1)*(1-rho)+omega*(1-q0)*eta. Next omega=p*(1-q1)*rho+omega*(1-q0)*(1-eta). Step detaches previous p. State transition detaches both Step heads while retaining gradients through state. Both states start at zero.

| Training parameter | Setting |
|---|---|
| Qwen fixed layer | Logic 48, Fact 47, Science 47 |
| Split / training seed | 43 / 42 |
| Pooling | Within-step normalized exponential slope 3 |
| Adam | LR 0.001, WD 0.01 |
| Batch | Complete shuffled trajectories to at least 256 positions, retain remainder |
| Loss | Step BCE + Prefix BCE, mean per position |
| Epoch cap / patience | 100 / 10 |

Use ordered retained_original_step_ids before detection for every split. Original frozen generator context and original IDs retained. Labels are targets only. Independent domain fits. Select epoch by VAL mean AUROC, mean AP, then lower mean BCE. One frozen TEST per domain. Verify saved IDs, coverage, labels, scores and AUROC decomposition. Extra inference waived by user. Previously inspected split.
Index pairs are AC weight, AC AUROC and other AUROC (Step AB, Prefix BC), all fractions.

Runtime uses instance-local training storage. For Science, link the historical learnable-aggregation input directory under /tmp/qwen_relation/results to its namesake under /workspace/qwen_relation/results. Only the immutable input index is reused.

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| StateStep | 91.94 | 89.98 | 87.16 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| StateStep | 86.11 | 90.17 | 77.73 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 8 | [Metrics](result/Logic.json) |
| Factuality | 47 | 8 | [Metrics](result/Factuality.json) |
| Science | 47 | 3 | [Metrics](result/Science.json) |
