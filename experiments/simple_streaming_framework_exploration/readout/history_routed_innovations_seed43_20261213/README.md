# History-routed innovations

Test whether using predicted error history to route score changes can preserve pre-error ranking. Assess each domain independently.

| Configuration | Fixed readout |
|---|---|
| Onset | Previous peak Prefix times Step log-odds innovation |
| Inherited | Discount Step according to predicted persistence |
| Release | Downweight falling conditional carry |
| Surprise | Contrast current carry against its exponential average |
| Combined | Onset, Inherited and Release together |

| Parameter | Setting |
|---|---|
| Base | Qwen WD 0.01 frozen, independently VAL-selected per domain |
| Inputs | SHA-pinned saved VAL outputs over retained_original_step_ids in order. Original generator text. Step and Prefix labels only for metrics |
| Updates | Step EMA 0.2, innovation clip 2, gain 0.35. Persistence penalty 0.6. Carry EMA 0.15, contrast gain 1.25, release gain 1.5. Cap Step by Prefix |
| Protocol | Fixed transformations, no refit, exploratory VAL only, no TEST. Inspect Step and Prefix overall, pre, post and cross-trajectory separation |

Status: complete. [VAL results](result/RESULTS.md)
