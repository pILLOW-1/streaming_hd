# State evidence following correction
Does the frozen generator retain recovery evidence beyond the transition, including recoveries missed at onset?

| Configuration | Score for unresolved state |
|---|---|
| WD | Archived Prefix |
| Probe | Current step balanced linear logit |
| Combined | WD log odds plus probe logit, diagnostic only |

| Setting | Value |
|---|---|
| Qwen | Independent Science 47, Logic 48, Fact 47 |
| History | Frozen original text, ordered retained_original_step_ids only. Labels define targets and evaluation strata only |
| Fit | TRAIN previously Prefix positive, current Step zero. Exponential 3 pooling, unit norm times 32, zero initialization, balanced BCE, Adam .001, decay .01, 12 epochs, batch 512, seed 42 |
| Evaluation | Fixed VAL, no selection, no TEST. Recovery lag 0,1,2,3-5,6+ vs uninterrupted unresolved controls present since at least one step before each lower bound. Current Step zero. Missed means WD at recovery >= .5 |
| Matching | Same floor log2 of retained position (1 based), current tokens, previous positive count plus one. Pool pairs within bins. Conditional adds WD score decile-width bins |
| Status | [Three VAL diagnostics complete](result/README.md). TEST excluded. No model replay. Private per-position predictions retain original IDs |


Step and full Prefix are not evaluated for the probe. The check uses archived WD probabilities in order (new error, unresolved without new error, no unresolved error). Science was rescored from saved VAL probe logits after correcting the WD column sum. The superseded first summary is excluded.
