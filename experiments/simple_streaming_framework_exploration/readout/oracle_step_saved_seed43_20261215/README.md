# Qwen frozen Step oracle
How much post-error discrimination is lost through new-error detection alone?

| Configuration | Intervention |
|---|---|
| WD | Original saved Step and Prefix |
| Oracle Step | Set q to the current Step target in offline arithmetic, keep correction and re-entry frozen |

| Setting | Value |
|---|---|
| Model | Qwen WD 0.01, split 43, original VAL-selected checkpoint per domain |
| Training | None. User explicitly requested one additional frozen TEST score export. No extra model replay |
| History | Ordered retained_original_step_ids only. Original generator text. Gold Step only for the oracle intervention |
| Validation | Pinned checkpoint and TEST, original ID order, baseline score reconstruction error below 1e-6, saved-score AUROC checks |
| Status | [Five TEST diagnostics complete](result/README.md) |

Private feature banks, weights and per-position outputs stay on the source platforms. The code uses the original frozen feature loaders and private data paths.
