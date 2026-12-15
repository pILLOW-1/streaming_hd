# Localizing correction within an uninterrupted error episode
Can a linear readout rank the correction above earlier continuations without simply favoring later positions?

| Arm | Negative sampling for the same correction anchors |
|---|---|
| WD | Frozen correction head |
| D1 | A different trajectory |
| D2 | Same trajectory, any episode |
| D3 | Same uninterrupted positive Prefix episode |

| Parameter | Value |
|---|---|
| Data | Qwen Science layer 47, split 43, original frozen generator, step Exp-3 on ordered retained_original_step_ids |
| Candidates | Prior retained Prefix positive, current Step zero. Anchor is a correction with at least one earlier eligible continuation in its episode. Labels only define pairs and metrics. |
| Training | Linear, zero initialization, softplus of negative minus positive, one uniform negative per anchor per epoch, seed 42, batch 256 |
| Adam | LR 0.001, decay 0.01 |
| Selection | Highest episode-balanced VAL win rate, up to 30 epochs, patience 10. Same validation split used for reporting. No TEST. |
| Status | [Complete on VAL](result/README.md) |
