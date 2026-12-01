# TRAIN correction AUROC

Use the original VAL-selected frozen checkpoints; TRAIN forward evaluation only on one RunPod4090. No training, optimizer updates, VAL/TEST replay or selection change. Population: valid previous original Prefix=1 and current Step=0; positive correction (current Prefix=0), negative continuation (current Prefix=1).

## Effective conditional r

Score1-r with r=(saved Prefix-saved Step)/(1-saved Step), identical to the earlier TEST posthoc definition.

| Configuration | Logic | Fact |
|---|---:|---:|
| Previous-state conditioned | 68.60 | 88.02 |
| g1 event supervision | 71.23 | 91.07 |

AUROC(%). Improvement:Logic+2.63percentage points;Fact+3.05percentage points.

## Isolated g1 head (additional TRAIN diagnostic)

Score1-g1, on the same population and saved TRAIN outputs. This is distinct from the effective mixture r.

| Configuration | Logic | Fact |
|---|---:|---:|
| Previous-state conditioned | 65.49 | 85.45 |
| g1 event supervision | 91.87 | 93.62 |

Logic:644correction/2835continuation positions. Fact:356/4742; one missing previous original label is excluded from the eligible mask. All saved IDs/labels/masks/hashes and checkpoint selections independently verified on CPU. These are TRAIN results; no held-out isolated-g1 metric or mechanism conclusion is implied.
