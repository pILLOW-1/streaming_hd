# Onset and stability on Qwen

Can recent evidence help distinguish persistence from recovery without amplifying isolated fluctuations? Test a score proxy for H3. No hidden states are read.

| Arm | Prefix logit adjustment |
|---|---|
| WD | None |
| Damp | Attenuate one-step changes |
| Contrast | Recent Step log odds minus pre-onset mean, averaged over possible last onsets |
| Combined | Damp plus Contrast |
| Constant | Combined with constant onset probability 0.1 |
| Adaptive | Damp on changes of direction plus Contrast |
| Reverse | Damp minus Contrast |

| Training parameter | Setting |
|---|---|
| Fit | None, archived WD 0.01 seed 43 |
| Step | Frozen, independent per domain |
| History | Ordered retained original IDs only. Labels used only for evaluation. |
| EMA | 0.25 |
| Adjustment | 0.2 per term, clip each input to +/-2 |
| Selection | Exploratory reused VAL only, no TEST or replay. Require higher overall and post in every domain. |

[Five-domain VAL diagnostic complete](result/RESULTS.md). No TEST candidates advanced. Step is unchanged. No independent replay per protocol.

