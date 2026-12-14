# Does an accurate Prefix judgment survive?
Measure how much discrimination is lost within stable gold Prefix runs from the first positive onward. Diagnostic only. No fitting or TEST.

| Arm | Rule |
|---|---|
| Raw | Frozen saved VAL Prefix probability |
| Keep | Running maximum in unresolved runs, minimum in recovered runs |
| Repair | Only on incorrect positions after a correct call in this run, reuse the first correct score (0.5 threshold) |
| Boundary | Hold the initial score of each run |
| Mean / strongest | Running mean or highest absolute distance from 0.5 within the current gold run |
| Noise | Uniform random scores before and after Keep |

| Parameter | Value |
|---|---|
| Inputs | Selected WD (five domains) and shared gate (three domains), Qwen split 43 |
| History | Ordered retained original positions. Reset at each trajectory and each Prefix change. Pre-error scores unchanged |
| Evaluation | All positives vs all, pre-error or post-error negatives. Labels define offline interventions only |
| Fitting | None. No replay. Noise seed 43 |
| Status | [Complete, WD five domains and shared gate three domains](result/README.md) |
