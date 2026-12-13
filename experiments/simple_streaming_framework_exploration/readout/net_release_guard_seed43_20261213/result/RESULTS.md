# Qwen frozen TEST

AUROC in percent. Each cell gives overall / pre / post. Fixed transformation on previously saved predictions, with no additional backbone or detector pass. The TEST split has been used in earlier experiments.

## Step

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| WD | 81.046 / 90.538 / 80.211 | 87.380 / 91.604 / 86.201 | 91.404 / 93.960 / 85.690 | 93.555 / 95.947 / 92.255 | 90.126 / 93.191 / 87.344 |
| NetRelease | 81.046 / 90.538 / 80.211 | 87.380 / 91.604 / 86.201 | 91.404 / 93.960 / 85.690 | 93.555 / 95.947 / 92.255 | 90.126 / 93.191 / 87.344 |

## Prefix

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| WD | 68.099 / 96.915 / 60.616 | 77.535 / 94.652 / 64.852 | 86.191 / 94.999 / 53.890 | 92.546 / 97.134 / 74.222 | 90.588 / 95.045 / 72.663 |
| NetRelease | 68.365 / 97.276 / 60.858 | 77.859 / 94.963 / 65.186 | 86.310 / 95.154 / 53.874 | 92.645 / 97.184 / 74.516 | 90.621 / 95.056 / 72.784 |

## Cross-trajectory unresolved vs recovered

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| WD | 60.311 | 65.190 | 54.308 | 74.296 | 73.961 |
| NetRelease | 60.568 | 65.569 | 54.370 | 74.641 | 74.068 |

## Differences in pp

Baseline scores use the two-decimal readout. The last three columns compare to WD.

| Domain | Step vs best | Prefix vs best | Prefix overall | Prefix pre | Prefix post |
|---|---:|---:|---:|---:|---:|
| Math | -0.044 | +0.645 | +0.266 | +0.360 | +0.242 |
| Science | +0.370 | +2.199 | +0.324 | +0.311 | +0.334 |
| Logic | +1.124 | +2.350 | +0.118 | +0.155 | -0.017 |
| Multi-hop | +0.685 | +1.005 | +0.099 | +0.050 | +0.294 |
| Factuality | +1.576 | +1.571 | +0.033 | +0.011 | +0.121 |
