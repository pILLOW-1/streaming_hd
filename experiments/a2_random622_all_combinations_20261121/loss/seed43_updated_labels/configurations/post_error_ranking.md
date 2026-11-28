# A2 + post-error ranking: updated labels, seed43

Motivation: repeat the original post-error ranking ablation under the active corrected labels and split; isolate the additional supervision while retaining A2 readouts and predicted error memory.

Only TRAIN positions with an earlier Prefix error enter the auxiliary groups: N=(Step=1,Prefix=1), U=(0,1), R=(0,0). Add the four original pairwise softplus terms, Step N>U/N>R and final Prefix N>R/U>R, each averaged separately and divided by four. Use all available cross-trajectory pairs inside each original shuffled batch; absent pair types contribute graph-connected zero. No true history labels are given at inference.

| Parameter | Setting |
|---|---|
| Model/domains | Frozen Qwen; Logic and Factuality |
| Labels/split | Updated annotations; question-family random6:2:2 seed43 |
| Training seed | 42 |
| Features/history | Original A2 fixed exponential Step/Prefix features; complete native prior-step predicted-q weighted memory |
| Objective | Original three-class CE plus lambda times the four-term ranking mean |
| Lambda/layers | .1/.3/1, all64 layers;192 candidates/domain |
| Optimization | Adam .001, weight decay .0001;batch256;max100 epochs,patience10 |
| Selection | Joint mean Step/Prefix VAL AUROC, mean AP, lower mean BCE; jointly select lambda,layer,checkpoint |
| Thresholds/TEST | Per-task VAL F1 threshold; one frozen TEST pass |
| Acceptance | Independent saved-prediction CPU checks of all192 selection records, selected VAL, thresholds, TEST IDs/labels/coverage and metrics; no model replay |

Factuality completed and independently accepted. Logic remains in progress. Original A2 results are reused from the active seed43 comparison, not refitted. This is exploratory single-seed evidence, not a robust improvement or mechanism claim.
