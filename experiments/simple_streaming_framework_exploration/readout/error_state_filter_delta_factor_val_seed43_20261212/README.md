# Separating past error evidence and current persistence

Can different Delta layers provide complementary evidence for error onset and persistence? Use only saved VAL scores from the jointly trained associative Delta detectors. The generator saw original text. Detectors use ordered retained steps only. Labels are only for scoring.

| Configuration | Score |
|---|---|
| Control | Original current-step WD 0.01 filter |
| Delta factorization | Current error plus the remaining mass times a calibrated history risk and conditional persistence |

| Parameter | Value |
|---|---|
| Model | Qwen Logic, Fact, Science, split 43 |
| Layers | 1 through 64, joint Delta fits seeded at 42 |
| New fitting | None |
| Protocol | VAL feasibility only. No TEST inference or selection on TEST. |

Compare single-layer and top-five mean Step scores. For Prefix use either the direct prediction or the product of history evidence and conditional persistence given no new error, with history exponents 0.5, 1 and 2. Rank layers by Step, Prefix or Prefix post-error VAL AUROC. Independent per-head maxima are diagnostics only. Require at least +2 pp on both AUROCs per domain, nondecreasing A_pre and higher A_post on both tasks.

[VAL screen](result/RESULTS.md) complete. No TEST.
