# Net release guard

Can the filter avoid smoothing across corrections when only marginal scores survive? Use the minimum fraction of the previous unresolved mass that must have been removed given no new error. This is a lower bound, not the unobserved correction head.

| Configuration | Update |
|---|---|
| WD | Frozen selected detector |
| NetRelease | Smooth Prefix log odds when neither a sharp increase nor a large inferred release suggests a state change. Keep Step fixed |

| Setting | Value |
|---|---|
| Inputs | SHA-pinned WD predictions for each Qwen domain. Retained original steps in order, never use labels in inference. No shared fitting |
| Release | Conditional carry h=(p-q)/(1-q). If previous p>0, use max(0,1-h/previous p), otherwise zero |
| Smoothing | Previous log odds EMA, rate 0.15, initialized by the first score. Clip the change to 2 and use gain 0.3. For positive updates multiply by (1-release)^2. For negative updates multiply by exp(-min(2,current minus EMA)). Floor at Step |
| Selection | One fixed configuration across all five domains. No VAL tuning or per-domain substitution. This is a separate test of deployable Prefix correction, without the missing correction logits |
| Evaluation | One frozen TEST transformation of saved scores. Verify prediction hashes, IDs, labels and control AUROC. Recompute independently from saved outputs. Extra model replay waived by direct instruction |
| Interpretation | Previous experiments used the same test split. This evaluation is exploratory and cannot establish the performance of an independently held-out final model |

Status: complete. [Frozen TEST results](result/RESULTS.md)
