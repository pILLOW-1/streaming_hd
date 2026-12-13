# State pair attribution on Qwen
Separate new-error and carry positives against recovered negatives, within and across trajectories. Count ties at half loss. Archived WD selected-layer scores only.

| Configuration | Revision |
|---|---|
| Local | Step log odds relative to previous EMA |
| Excursion | Prefix log odds relative to asymmetric running floor |
| Boundary | Prefix one-step change weighted by no-new-error score |
| Joint | All three terms |
| Damp | Attenuate a one-step change |
| Anchor | Shrink to running floor |
| Quiet | Attenuate all three terms |

| Training parameter | Setting |
|---|---|
| Fit | None. Fixed WD 0.01 predictions per domain |
| History | Ordered retained_original_step_ids only. Original IDs preserved. Labels only for metrics. |
| Evaluation | VAL only. Require positive Step and Prefix changes across domains, post improvement and pre decline at most 0.5 pp vs WD before TEST. |
| Status | Development only. TEST unopened. |

## Step TEST

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Local | | | | | |
| Excursion | | | | | |
| Boundary | | | | | |
| Joint | | | | | |
| Damp | | | | | |
| Anchor | | | | | |
| Quiet | | | | | |

## Prefix TEST

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Local | | | | | |
| Excursion | | | | | |
| Boundary | | | | | |
| Joint | | | | | |
| Damp | | | | | |
| Anchor | | | | | |
| Quiet | | | | | |
