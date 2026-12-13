# Sequential consensus on Qwen
Dampen isolated fluctuations and shorten the averaging window after sustained changes. Development follows the state pair attribution screen.

| Configuration | Revision |
|---|---|
| Stable | Two timescales, sustained change accelerates the slow average |
| Fast | Weaker shrinkage |
| Switch | Protect upward jumps |
| Decouple | Stable plus Step versus conditional carry |
| Onset | Stable plus signed Prefix change for Step |
| FastRelative | Relative with weaker shrinkage |
| Relative | Onset minus local Step innovation |

| Parameter | Setting |
|---|---|
| Training | None. Independent frozen WD 0.01 scores per domain |
| History | Ordered retained_original_step_ids, preserved IDs. Labels for metrics only |
| Selection | Require positive Step and Prefix gains, improving Prefix post and pre loss at most 0.5 pp across domains |
| Status | VAL screen. TEST unopened |

## Step TEST

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Stable | | | | | |
| Fast | | | | | |
| Switch | | | | | |
| Decouple | | | | | |
| Onset | | | | | |
| Relative | | | | | |
| FastRelative | | | | | |

## Prefix TEST

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---|---|---|---|---|
| Stable | | | | | |
| Fast | | | | | |
| Switch | | | | | |
| Decouple | | | | | |
| Onset | | | | | |
| Relative | | | | | |
| FastRelative | | | | | |
