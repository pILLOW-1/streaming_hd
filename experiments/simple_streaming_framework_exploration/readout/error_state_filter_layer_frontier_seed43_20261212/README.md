# Layer selection under component constraints

Can a single alternative layer improve both tasks under the pre/post constraints? Each model-domain detector is independent. No pooling across domains or checkpoints. Ordered retained IDs only, targets excluded from inputs.

| Configuration | Readout |
|---|---|
| a | Original three-head error-state filter |
| b | a plus Prefix innovation damping |
| c | b plus a previous Prefix offset to Step |

| Parameter | Value |
|---|---|
| Sources | Archived Qwen per-domain WD 0.01 fits, 64 layers, split 43 and seed 42 |
| Training | Original Adam 0.001, trajectory batches targeting 256 retained positions. No retraining |
| Damping | Subtract asinh(8k) minus asinh(8 previous p) from Prefix logit where k=(p-q)/(1-q) |
| Step offset | Add half asinh(8 previous p) to Step logit |
| Selection | Preserve both pre scores and improve both post scores against original WD. Maximize smaller overall gain among admissible checkpoints. |
| Protocol | VAL only. No TEST. No model replay, waived by user. |

Completed VAL screen. Only Math met both pre/post constraints. No TEST. [Results](result/RESULTS.md)
