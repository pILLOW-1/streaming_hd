# Science VAL diagnostic

Each online variant uses WD q unchanged, without label inputs. Apply the stated multiplier to the two event probabilities before recurrence. No training or TEST. The reference was reproduced on 39,445 retained positions in 218 trajectories. The largest original reconstruction error was below 3e-8.

| Variant | Overall | Pre | Post |
|---|---:|---:|---:|
| WD | 74.05 | 92.53 | 64.28 |
| Both off | 67.51 | 96.43 | 52.23 |
| Both constant 0.05 | 71.73 | 95.36 | 59.24 |
| Scale 0.10 | 76.10 | 94.65 | 66.29 |
| Scale 0.05 | 76.40 | 95.24 | 66.44 |
| Correction times 0.10, re-entry fixed at 0.05 | 76.45 | 95.01 | 66.64 |

At scale 0.10, 500 paired trajectory bootstrap percentile intervals for gains were [0.80,3.62], [0.54,3.90], [0.44,3.96] pp respectively. Exploratory, no multiple comparison adjustment. Reconstructed re-entry fallback 0, 0.5 or 1 below coefficient 1e-6 agreed to two decimals for this variant. Archived aggregate thresholds and sensitivity in scale.txt and compete.txt.

Label-based interventions are separate. Setting only the eligible head to zero on all stable steps gives 96.53 post, but reveals which state was active. Closing both heads there yields just 68.27. Matching the number per trajectory and event type (4,213 each, 32 repetitions) gives 71.89 for correcting missed events and 70.58 for suppressing stable false triggers. The oracle does not establish a deployable upper bound. Scripts require private WD score archives. No raw data included.
