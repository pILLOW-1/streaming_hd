# Qwen | Factorized error persistence

Estimate whether an error occurred separately from whether it persists. Freeze the WD 0.01 Step head for every comparison. Use p = q + (1-q) a s. Each domain has its own detector.

| Configuration | History a | Persistence s |
|---|---|---|
| E0 | Archived WD 0.01 | Original transitions |
| E1 | Prior cumulative predicted error | Linear current step |
| E2 | Linear exponential prefix, zero at first step | Linear current step |
| E3 | Same as E2 | Original transition form on updated masses plus linear token evidence in log odds |

| Parameter | Value |
|---|---|
| Depth | Existing VAL depth. Logic and Multi-hop 48, others 47 |
| History | Frozen original generator text, only ordered retained_original_step_ids for detector input and recurrence. Labels only as targets |
| Training | Split 43, training 42, Adam 0.001, weight decay 0.01, shuffled trajectories to 256 positions |
| Loss | Prefix BCE + persistence BCE on Step negatives with prior Prefix error + 0.5 history BCE on Step negatives for E2 and E3. Frozen Step BCE constant omitted |
| Evidence | Frozen same-layer Step, correction and re-entry token logits. Ten statistics per direction, TRAIN-only centering and scaling, zero initial residual |
| Numerics | Prior denominator offset 1e-8. Clip to [1e-6,1-1e-6] before logit |

Up to 100 epochs with patience 10. Select on VAL Prefix AUROC, AP and BCE, equivalent to mean selection with fixed Step. Check saved scores and IDs without model replay. No TEST. Verified VAL domains: Science, Factuality, Logic, Math, Multi-hop. Empty cells are pending. [Results](result/RESULTS.md).
