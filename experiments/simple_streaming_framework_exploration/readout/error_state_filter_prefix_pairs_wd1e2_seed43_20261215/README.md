# E2-E4 | Prefix pairs for the event heads

Does separating the current step from its preceding context help detect correction and re-entry?

| Configuration | Step | Event inputs in concatenation order |
|---|---|---|
| E0 archived | Current step | Current step |
| E2 | Current step | Current step, current prefix |
| E3 | Current step | Previous prefix, current prefix |
| E4 | Current step | Current step, previous prefix |

| Parameter | Setting |
|---|---|
| Domains | Qwen3.8-27B Logic, Factuality and Science, separate detectors |
| Inputs | Frozen generator states, local exponential rate 3 on normalized positions, prefix rate 0.003 per retained token |
| History | Ordered retained_original_step_ids across all splits. Reset previous prefix to zero per trajectory. Preserve original IDs. Labels only as targets. |
| Training | Split 43, seed 42, Adam 0.001, weight decay 0.01, complete shuffled trajectories to 256 positions. Detached Step for recurrence. Step and Prefix BCE |
| Selection | Independent layers 1-64 per arm, at most 100 epochs with patience 10, VAL mean AUROC then mean AP then lower BCE |
| Evaluation | Frozen TEST once per domain and arm, independent saved-prediction checks. Additional replay waived by user. |

**Status** 9/9 independently verified. [Results](result/RESULTS.md)
