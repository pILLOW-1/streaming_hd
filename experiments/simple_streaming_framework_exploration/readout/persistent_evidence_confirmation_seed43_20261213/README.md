# Persistent evidence confirmation

Distinguish brief changes from sustained evidence.

| Configuration | Adjustment |
|---|---|
| SmoothStep | Move Step toward recent level, capped by Prefix |
| LocalStep | Add recent minus slow Step, capped by Prefix |
| SmoothPrefix | Move Prefix toward recent level, floored at Step |
| LocalPrefix | Add recent minus slow Prefix, floored at Step |
| Conditional | LocalStep and SmoothPrefix attenuated by one minus correction, floor Prefix at Step |

| Setting | Value |
|---|---|
| Base | Separate Qwen WD 0.01 detectors, previous VAL depths |
| History | SHA-pinned VAL scores, retained_original_step_ids only in order. Labels for metrics only |
| Dynamics | Previous EMA of log odds at rates 0.35 and 0.04 initialized at first score. Clip differences at 2. Multiply by 0.35 except Step smoothing at 0.25 |
| Protocol | Fixed transformations, no refit, exploratory VAL only, no TEST. Inspect Step and Prefix overall, pre, post and cross-trajectory separation |

Status: complete. [VAL results](result/RESULTS.md)
