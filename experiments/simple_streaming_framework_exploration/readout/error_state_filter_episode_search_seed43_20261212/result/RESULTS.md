# Qwen multi-onset episode filter on VAL

Each cell gives AUROC / A_pre / A_post in percent. The original filter and the episode filter each select one layer per domain for both tasks. The middle row fixes the original filter at the layer selected by the episode filter.

[All layer metrics](index.json)

## Step

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Current step WD 0.01 | L48 · 94.42 / 95.75 / 89.99 | L47 · 90.11 / 93.48 / 87.08 | L47 · 84.35 / 89.89 / 83.16 |
| Current step at episode layer | L48 · 94.42 / 95.75 / 89.99 | L47 · 90.11 / 93.48 / 87.08 | L46 · 84.07 / 90.21 / 82.74 |
| Episode | L48 · 94.42 / 95.75 / 89.99 | L47 · 90.11 / 93.48 / 87.08 | L46 · 84.07 / 90.22 / 82.74 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---|---|---|
| Current step WD 0.01 | L48 · 86.70 / 91.17 / 59.51 | L47 · 88.91 / 93.69 / 66.79 | L47 · 74.05 / 92.53 / 64.28 |
| Current step at episode layer | L48 · 86.70 / 91.17 / 59.51 | L47 · 88.91 / 93.69 / 66.79 | L46 · 74.20 / 92.42 / 64.56 |
| Episode | L48 · 86.64 / 91.00 / 60.11 | L47 · 88.85 / 93.54 / 67.19 | L46 · 74.18 / 92.51 / 64.50 |

## Selection checks

Count layers with neither pre metric more than 1 pp below the original selected filter and both post metrics strictly higher. The last column additionally requires VAL changes against this control to cover the remaining published gaps to best baseline +1 pp Step and +3 pp Prefix, assuming equal changes on TEST. This is an exploratory screen. It cannot establish superiority over the best baseline on TEST.

| Domain | Layers meeting pre and post conditions | Also meeting both remaining gaps |
|---|---|---|
| Logic | 0 | 0 |
| Factuality | 1 | 0 |
| Science | 0 | 0 |

## Prefix-only sensitivity

Maximizing only Prefix AUROC gives the same layers for Logic and Fact. Science selects L32 instead of L46. Relative to the original L47 filter, L32 gains 0.87 pp in Prefix AUROC and 1.33 pp in Prefix A_post while losing 2.32 pp in Step AUROC. This alternative is outside the joint selection rule.
