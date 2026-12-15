# Observing state age from Qwen Science layer 47
Test whether a frozen generator encodes the previous state and its duration beyond the filter's own predictions.

| Arm | Training input | Target | Readout at event t |
|---|---|---|---|
| D1 | Current step | Current five-state class | Previous output |
| D2 | Current step | Previous five-state class | Current output |
| D3 | Previous and current steps concatenated | Previous five-state class | Current output |
| D4 | Current step | Current log(1 + age) for U and R, zero when absent | Previous output |

| Parameter | Value |
|---|---|
| History | Ordered retained_original_step_ids only. Original generator context. No labels in features. First positions excluded from lagged fitting and all comparisons. |
| Features | Frozen step Exp-3, no normalization, zero-initialized independent linear probes |
| Training | Adam 0.001, decay 0.01, shuffled 512 positions, seed 42, split 43 |
| Selection | Minimum VAL CE (D1-D3) or MSE (D4), up to 50 epochs, patience 10. No TEST. |
| Status | [Complete on VAL](result/README.md) |
