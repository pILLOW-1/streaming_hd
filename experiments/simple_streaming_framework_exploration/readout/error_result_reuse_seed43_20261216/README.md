# Does a previously wrong result get used again?
Qwen3.8-27B, seed 43. Exploratory VAL diagnostic only. Test whether later use of a prior result separates unresolved from recovered prefixes without a new error. No TEST, no model replay. Frozen generator context unchanged. The detector uses ordered retained_original_step_ids only.

| Configuration | Evidence |
|---|---|
| Oracle | Earlier Step labels used only for retrospective grouping of matched sources |
| WD | Frozen WD 0.01 Step scores on the same sources |
| Control | Any matched earlier source |

| Training parameter | Value |
|---|---|
| Fits and selection | None |
| Split | VAL only |
| Evaluation | Prior positive Prefix, current negative Step. Compare persistence vs correction and re-entry vs continued recovery separately. |

Status: complete. All five VAL alignments and six raw AUROCs per nonempty subset independently checked. No Step or Prefix classifier is being fit.


## Protocol

A strict link joins an operand or premise cue to the most recent earlier matching quantity or proper name following a result cue. Exclude question mentions, numbers up to two and likely denial contexts. Denied mentions are counted separately. The broader sensitivity check, added after observing sparse links, allows any previous mention of a quantity, name or bigram of long words outside the question. No coreference, formula equivalence or semantic verification. These are noisy lexical proxies. Even a gold Step label does not identify the exact wrong span.

Maximum earlier WD Step probability over linked source steps, zero if absent. Binary controls use any link, or any link to a gold Step error for the retrospective diagnostic. All reported AUROCs rank unresolved above recovered at positions with a prior positive Prefix and negative current Step. These are not full A_post or classifier TEST scores. Matched comparisons pool opposite-label pairs within strata of previous Prefix and log2 bins of previous positive count, current run length through t-1, retained position and whitespace word count. This changes eligible pairs. Percentile intervals in the index resample whole trajectories 2,000 times for strict hit-rate differences.

## Qwen VAL diagnostic

| Statistic | Science | Math | Factuality | Logic | Multi-hop |
|---|---:|---:|---:|---:|---:|
| Eligible positions | 31103 | 75666 | 2002 | 2426 | 6814 |
| Strict links | 1836 | 5808 | 37 | 0 | 740 |
| Strict links to Step errors | 163 | 382 | 8 | 0 | 126 |
| Broad links | 17614 | 44789 | 1191 | 1845 | 5575 |
| all oracle (%) | 49.97 | 50.12 | 50.09 | 50.00 | 50.62 |
| all oracle matched (%) | 49.77 | 50.08 | 49.75 | 50.00 | 50.42 |
| all wd (%) | 49.99 | 51.63 | 49.86 | 50.00 | 51.88 |
| all wd matched (%) | 49.23 | 50.68 | 48.60 | 50.00 | 50.21 |
| all control (%) | 49.97 | 51.63 | 49.86 | 50.00 | 51.83 |
| all control matched (%) | 49.19 | 50.66 | 48.64 | 50.00 | 50.30 |
| all broad (%) | 50.31 | 48.82 | 52.33 | 51.28 | 51.40 |
| all broad matched (%) | 50.21 | 49.74 | 47.36 | 49.76 | 51.89 |
| all broad_wd (%) | 50.73 | 47.50 | 49.18 | 55.21 | 56.03 |
| all broad_wd matched (%) | 49.48 | 48.70 | 48.35 | 49.35 | 53.75 |
| all broad_control (%) | 49.57 | 48.67 | 47.21 | 52.37 | 51.79 |
| all broad_control matched (%) | 48.98 | 48.75 | 46.33 | 49.29 | 53.47 |
| prev_U oracle (%) | 49.69 | 49.94 | 49.91 | 50.00 | 50.63 |
| prev_U wd (%) | 49.33 | 51.04 | 49.99 | 50.00 | 51.85 |
| prev_U control (%) | 49.32 | 51.05 | 50.00 | 50.00 | 51.78 |
| prev_U broad (%) | 48.84 | 46.63 | 50.55 | 50.14 | 49.30 |
| prev_U broad_wd (%) | 49.42 | 45.32 | 49.73 | 52.64 | 56.24 |
| prev_U broad_control (%) | 49.89 | 47.80 | 48.89 | 53.58 | 52.78 |
| prev_R oracle (%) | 50.21 | 50.16 | 50.00 | 50.00 | 50.15 |
| prev_R wd (%) | 50.87 | 51.15 | 48.91 | 50.00 | 50.42 |
| prev_R control (%) | 50.85 | 51.15 | 48.91 | 50.00 | 50.46 |
| prev_R broad (%) | 51.55 | 51.14 | 52.13 | 50.01 | 52.61 |
| prev_R broad_wd (%) | 52.08 | 50.75 | 48.89 | 53.43 | 49.58 |
| prev_R broad_control (%) | 50.14 | 49.73 | 47.01 | 50.50 | 50.11 |

prev_U compares persistence with correction. prev_R compares re-entry with continued recovery. Constant scores give 50 by ties, including strict Logic with zero links. No consistent benefit from identifying the earlier error source. Low coverage prevents conclusions about semantic dependence. No experiment on generation probabilities or question priors here.

[Aggregate results](result/index.json)
