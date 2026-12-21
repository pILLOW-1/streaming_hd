# Qwen Step incremental evidence aggregation

Fixed layers only. The internal run name predates the user change to fixed layers. Original ID and label coverage, checkpoint identity, validation ranking and saved TEST rank AUROC checked. Single frozen TEST, extra replay waived by instruction. Prefix was outside scope.

## TEST Step AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| IEA | 88.875 | 80.551 | 80.909 |

## VAL Step AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| IEA | 90.155 | 81.768 | 79.281 |

