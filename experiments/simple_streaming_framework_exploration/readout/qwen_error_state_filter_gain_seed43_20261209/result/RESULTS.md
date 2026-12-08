# Qwen error-state filter results

2 of five domains have independently accepted TEST predictions. Values are AUROC percentages. Differences are percentage points.

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Error-state filter (VAL-selected pooled and token readouts) | 81.11 |  |  | 94.05 |  |
| Best reported baseline | 81.09 | 86.34 | 90.28 | 92.27 | 88.55 |
| Difference (pp) | +0.02 |  |  | +1.78 |  |
| Baseline method | SAPLMA | SAPLMA | HaMI | Streaming | Streaming |

Mean difference across the 2 accepted domains is +0.90 pp.

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Factuality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Error-state filter (VAL-selected pooled and token readouts) | 68.04 |  |  | 92.53 |  |
| Best reported baseline | 67.72 | 73.98 | 83.96 | 91.64 | 89.05 |
| Difference (pp) | +0.32 |  |  | +0.88 |  |
| Baseline method | Streaming | Global Mean | Streaming | Streaming | Global Mean |

Mean difference across the 2 accepted domains is +0.60 pp.

## Baseline coverage

The reference is the maximum reported for each task and domain in the frozen Qwen comparison. The following baseline entries had no reported value at that revision.

| Domain | Step entries without a value | Prefix entries without a value |
| --- | --- | --- |
| Math | HaMI | HaMI, ICR Probe |
| Science | HaMI, Streaming | HaMI, Streaming |
| Logic | None | HaMI |
| Multi-hop | HaMI | HaMI |
| Factuality | None | HaMI |

Reference revision uses Git blob `406b7f0c4ec6342906b663bdbeb1bf02c09c34de`. [Frozen baseline table](../baseline_reference.json)

Differences use the unrounded archived TEST AUROCs. The source record pins each public file by commit, path and SHA-256. [Exact comparator values and source locations](../baseline_exact.json)
