# Qwen frozen TEST results

AUROC in percent. Each cell gives overall / pre / post. The selected row uses one independently frozen configuration per domain.

## Step

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 91.404 / 93.960 / 85.690 | 90.126 / 93.191 / 87.344 | 87.380 / 91.604 / 86.201 |
| Selected | 91.364 / 94.067 / 85.322 | 90.164 / 93.385 / 87.241 | 87.541 / 92.090 / 86.271 |

## Prefix

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| WD | 86.191 / 94.999 / 53.890 | 90.588 / 95.045 / 72.663 | 77.535 / 94.652 / 64.852 |
| Selected | 86.268 / 94.989 / 54.284 | 90.477 / 94.988 / 72.336 | 78.211 / 94.741 / 65.965 |

## Reference comparisons

Changes in pp. The best baseline includes Streaming. The final three columns use the original current-step filter as the control.

| Domain | Step vs best | Prefix vs best | Prefix pre vs WD | Prefix post vs WD | Cross-trajectory U/R vs WD |
|---|---:|---:|---:|---:|---:|
| Logic | +1.084 | +2.308 | -0.009 | +0.394 | +0.144 |
| Factuality | +1.614 | +1.427 | -0.057 | -0.327 | -0.826 |
| Science | +0.531 | +2.551 | +0.088 | +1.113 | +0.618 |

Only Logic clears both targets of +1 pp Step and +2 pp Prefix. Fact loses post-error separation relative to WD. The Science gain is smaller than on VAL.

