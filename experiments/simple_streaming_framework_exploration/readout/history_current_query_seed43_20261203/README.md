# History-conditioned current-Step evidence for g1

Read current-Step evidence conditioned on the preceding reasoning Prefix, while retaining the original previous-state model. Test whether this improves held-out unresolved/recovered discrimination without degrading pre-error discrimination. This is a hypothesis, not an adopted mechanism.

| Configuration | g1 input | Other components | Status |
|---|---|---|---|
| Saved previous-state control | Fixed exponential c_t | Original Step, g0, detached gate, CE3 | Accepted reference; no refit |
| HistoryCurrentQuery | Original c_t logit plus zero-initialized residual from current-Step tokens queried by c_(t-1), rank16 | Identical | COMPLETE_INDEPENDENT_CPU_ACCEPTED |

alpha_tj = softmax_j((W_Q c_(t-1))^T W_K h_j / sqrt(16)), j in current original Step; z_t = sum_j alpha_tj h_j; g1_t = sigmoid(a1^T c_t+b1+v^T z_t). v starts at0; Q/K do not both start at0. First original Step query is0 and predicted gate0. No true history label enters any forward or candidate selection.

| Training parameter | Setting |
|---|---|
| Data | Corrected question-family seed43 Logic/Fact; frozen Qwen BF16 native token bank |
| Candidate layers |64 independent layers/domain;128 fits |
| Batch / optimizer |256 positions; Adam lr.001 wd.0001 |
| Training seed / budget |42; max100epochs; patience10 |
| Selection |Original joint VAL mean AUROC, AP, then lower marginal BCE |
| TEST |Selected frozen model once/domain; accept saved predictions, IDs, labels and coverage |
| Resources |Up to four approved cards; <=3.56 USD/hour; maximum safe independent layer concurrency, automatic refill |
| Timing |One-hour target; preserve recipe and report actual risks |

Public frozen source is under code/; machine source is maintained under workspaces/streaming_hd/ours/history_current_query_seed43_20261203. Remote source is separate from run artifacts. No raw samples, feature banks or weights are public result records.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 |  | 89.22 | 92.27 | 88.55 |
| Best baseline | 79.75 | 86.34 | 90.28 | 92.27 | 88.55 |
| Previous-state conditioned | 79.85 | 85.35 | 91.19 | 93.52 | 90.36 |
| History-conditioned current-Step query | | |91.17| |90.19|

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 |  | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Previous-state conditioned | 61.61 | 75.82 | 84.88 | 90.49 | 89.77 |
| History-conditioned current-Step query | | |85.00| |90.06|


## Completion and limits

All128 independent candidates and two once-only frozen TEST evaluations completed and passed independent saved-prediction, global VAL selection, threshold, IDs/labels/coverage and full Adam/RNG checks. Four4090 pods were deleted; the original feature volume and unrelated Science transport were preserved. Controls were reused without refitting. These are two-domain, single-training-seed point estimates; no mechanism claim is adopted.
