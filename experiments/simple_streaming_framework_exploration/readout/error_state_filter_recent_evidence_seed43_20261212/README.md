# Recent evidence in the error-state filter

Test whether stale Step evidence inflates Prefix scores after recovery. This is a causal readout of archived predictions on ordered retained steps. The frozen generator saw original text. Only labels for evaluation and VAL model selection are used.

| Configuration | Prefix score |
|---|---|
| Current-step WD 0.01 | p |
| Recent evidence | q + (p - q) (recent / cumulative)^a |

Both masses start at zero. After scoring, update each mass as q + (1-q) decay mass, using decay 1 for cumulative and 2^(-1/H) for recent. A zero denominator gives ratio one.

| Parameter | Value |
|---|---|
| Qwen layer (Logic, Fact, Science) | 48, 47, 47 |
| Source | Frozen current-step WD 0.01, split 43, seed 42 |
| Additional training | None |
| Half-life H | 1, 2, 4, 8, 16, 32, 64 retained steps |
| Exponent a | 0.125, 0.25, 0.5, 1, plus original control |

Select one common setting maximizing mean Prefix VAL A_post with mean Prefix AUROC at least the control and no domain losing more than 1 pp overall. Ties favor earlier candidates, starting with the control. Apply the frozen choice once to saved TEST predictions only. No generator or detector replay.

**Status** All three Qwen domains verified. [Results](result/RESULTS.md)

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 87.38 | 91.40 |  | 90.13 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 87.38 | 91.40 |  | 90.13 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 77.53 | 86.19 |  | 90.59 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 77.28 | 86.11 |  | 90.20 |

## Prefix TEST A_pre (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 94.65 | 95.00 |  | 95.04 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 93.52 | 94.21 |  | 94.34 |

## Prefix TEST A_post (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Current-step WD 0.01 |  | 64.85 | 53.89 |  | 72.66 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 65.25 | 56.37 |  | 73.55 |
