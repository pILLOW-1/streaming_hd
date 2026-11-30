# Correction AUROC from saved TEST predictions

Population: valid immediately previous original Prefix=1 and current Step=0. Positive: correction (current Prefix=0); negative: continuation (current Prefix=1). Score: 1-r, where r=(saved Prefix probability-saved Step probability)/(1-saved Step probability). This evaluates the effective conditional mixture r; isolated g1 outputs are not saved in these files.

Use each configuration's original VAL-selected frozen checkpoint. No training, model replay, threshold tuning, clipping or extra TEST inference. Every selected denominator is positive; no positions omitted as undefined. Both configurations use identical IDs, labels and masks.

| Configuration | Logic | Fact |
|---|---:|---:|
| Previous-state conditioned | 47.93 | 68.83 |
| g1 event supervision | 49.29 | 69.10 |

AUROC in percent. Delta: Logic +1.37 percentage points; Fact +0.28 percentage points. Logic:362 correction/923 continuation positions. Fact:151 correction/1331 continuation positions. These are descriptive results from two domains and one seed; no mechanism or motivation claim is adopted.
