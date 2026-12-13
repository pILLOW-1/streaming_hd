# Qwen VAL changes from WD

AUROC differences in pp. Each cell shows overall / pre / post. Each domain uses only its own previous predictions. No TEST evaluation.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Step | -0.702 / +0.531 / -0.826 | -0.336 / +0.943 / -0.612 | +0.000 / +0.000 / +0.000 | -1.417 / -0.092 / -2.153 | -2.102 / -0.219 / -3.790 |
| Prefix | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Joint | -1.525 / -2.081 / -1.469 | -0.851 / +0.759 / -1.199 | -1.062 / -0.424 / -3.195 | -1.017 / +1.067 / -2.176 | -2.364 / -0.120 / -4.376 |
| Robust | -3.931 / -9.332 / -3.391 | -3.276 / -3.400 / -3.249 | -3.878 / -3.309 / -5.780 | -2.904 / -1.362 / -3.763 | -2.141 / -0.990 / -3.172 |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Step | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 / +0.000 |
| Prefix | +0.546 / +0.315 / +0.614 | +0.433 / +0.234 / +0.538 | -1.888 / -2.029 / -1.032 | -2.249 / -0.896 / -7.322 | -1.749 / -1.316 / -3.749 |
| Joint | +0.582 / +0.341 / +0.654 | +0.699 / +0.563 / +0.771 | -1.789 / -1.967 / -0.711 | -1.902 / -0.761 / -6.176 | -1.547 / -1.296 / -2.710 |
| Robust | +0.371 / +0.174 / +0.429 | +0.474 / +0.388 / +0.520 | -2.131 / -2.325 / -0.949 | -1.341 / -0.664 / -3.877 | -0.930 / -0.915 / -1.000 |

## Cross-trajectory unresolved vs recovered

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Step | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| Prefix | +0.693 | +0.597 | -0.791 | -6.727 | -3.164 |
| Joint | +0.633 | +0.717 | -0.661 | -5.773 | -2.508 |
| Robust | +0.390 | +0.455 | -0.927 | -3.810 | -1.284 |

## Recovery decomposition

Changes in pp against WD for the Prefix-only arm. The comparison uses all positives and partitions post-error negatives by the preceding retained Prefix label. Contributions weight each change by its share of post-error negatives.

| Domain | Negative subset | Count | AUROC change | Contribution |
|---|---|---:|---:|---:|
| Math | newly recovered | 7303 | -1.202 | -0.343 |
| Math | still recovered | 18297 | +1.339 | +0.957 |
| Multi-hop | newly recovered | 472 | -8.851 | -4.144 |
| Multi-hop | still recovered | 536 | -5.975 | -3.177 |
