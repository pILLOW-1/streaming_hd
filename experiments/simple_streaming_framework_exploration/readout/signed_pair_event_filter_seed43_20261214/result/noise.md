# Event noise sensitivity on VAL

Use frozen q and offline label-defined hard correction and re-entry pulses. At each Step-negative position after an earlier Prefix error, either miss a true pulse with probability 0.05 or insert a false pulse on a stable position with probability 0.05 times the ratio of events to stable positions. A false pulse switches in the direction opposite to the unchanged true state. Other rows stay intact. The expected number of corruptions matches within each domain. Average 12 random replicates at seed 43. This stress test uses true labels, so it is not a deployable score or an estimate of the trained model's error rates.

| Prefix post AUROC (%) | Logic | Fact | Science |
|---|---:|---:|---:|
| Hard oracle | 93.030 | 94.979 | 95.859 |
| Missed events | 90.547 | 93.549 | 93.369 |
| False triggers, equal expected count | 87.284 | 92.802 | 87.102 |

| Positions | Logic | Fact | Science |
|---|---:|---:|---:|
| Stable | 1909 | 1744 | 25921 |
| Events | 517 | 258 | 5182 |

False triggers may occur on long stretches of stable state. The simulation does not match time-to-next-event or error direction. It cannot determine the best decision threshold.
