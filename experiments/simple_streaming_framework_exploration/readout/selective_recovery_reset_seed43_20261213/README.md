# Selective recovery reset

Can a correction head identify when the effect of history should end? Compare its log odds with the previous moving average. Measure immediate recovery separately because smoothing can delay a real correction.

| Arm | Adjustment |
|---|---|
| Guard | Discount smoothing when the correction signal surges or Prefix rises abruptly |
| Repair | Reduce old-error log odds by half the positive correction innovation times previous Prefix and current no-error probability |
| Both | Guard plus 0.4 times the same reduction on the marginal log odds |

| Setting | Value |
|---|---|
| Data | Separate frozen Qwen WD detectors. Only ordered retained_original_step_ids and SHA-pinned VAL outputs. No generation or refit |
| Timing | EMA rate 0.15 initialized at the first value. Correction innovation clip 3, marginal smoothing gain 0.3 and clip 2 |
| Constraints | Step unchanged. Prefix at least Step. Labels for evaluation only |
| Selection | Exploratory follow-up on reused VAL. Check all positives versus newly recovered negatives and report post. No TEST |

Status: complete. [VAL results](result/RESULTS.md)
