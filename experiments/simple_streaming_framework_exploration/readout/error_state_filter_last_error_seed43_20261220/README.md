# Last-error conditioned filter

Can a direct comparison to the most recent new error avoid repeated attenuation by intermediate transition heads?

| Configuration | Step | Prefix |
|---|---|---|
| LastError | Linear sigmoid q | q[t] + sum over i<t of q[i] prod_{i<j<=t}(1-q[j]) S[i,t] |

S[i,t] = sigmoid(w1.e[i] + w2.e[t] + w3.(e[i] * e[t]) + b). Detach all q in Prefix. The weights are model assumptions. Prefix labels supervise only the aggregate.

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

Status: Logic, Factuality, Science accepted.

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| LastError | 91.60 | 89.87 | 87.14 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| LastError | 86.52 | 90.56 | 74.55 |

## Frozen checkpoints

| Domain | Layer | Epoch | Receipt |
|---|---|---|---|
| Logic | 48 | 9 | [Metrics](result/Logic.json) |
| Factuality | 47 | 5 | [Metrics](result/Factuality.json) |
| Science | 47 | 11 | [Metrics](result/Science.json) |
