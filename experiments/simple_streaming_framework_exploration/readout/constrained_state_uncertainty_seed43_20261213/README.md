# Uncertainty of constrained state revision

Check sensitivity to removing a complete trajectory without repeating model inference.

| Configuration | Reference |
|---|---|
| Frozen state revision | Current-step WD 0.01 |

| Setting | Value |
|---|---|
| Input | Frozen Qwen TEST predictions checked against SHA, ordered retained IDs and labels. Distinct question families |
| Analysis | Paired delete-one-trajectory jackknife. Approximate normal 95% intervals, no adjustment for repeated development or selection |
| Training | None. No new predictions or layer selection |

Status: complete. [Saved predictions](result/RESULTS.md)
