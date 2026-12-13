# Qwen transition confirmation, validation only

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Hold | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Clear | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Repeat | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Agree | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Contrast | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Confirm | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Adaptive | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Hold | 86.925 | 89.125 | 74.904 | 69.128 | 92.744 |
| Clear | 86.917 | 88.708 | 74.457 | 68.961 | 92.775 |
| Repeat | 87.064 | 88.389 | 73.246 | 68.629 | 92.521 |
| Agree | 87.205 | 88.917 | 72.630 | 69.070 | 91.777 |
| Contrast | 86.008 | 88.803 | 72.055 | 69.116 | 91.772 |
| Confirm | 80.967 | 88.806 | 73.142 | 66.965 | 92.578 |
| Adaptive | 86.677 | 88.889 | 74.238 | 68.650 | 92.568 |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Hold | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Clear | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Repeat | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Agree | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Contrast | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Confirm | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Adaptive | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 | 97.852 | 97.810 |
| Hold | 91.433 | 93.997 | 93.331 | 98.293 | 97.865 |
| Clear | 91.330 | 93.394 | 91.766 | 97.926 | 97.736 |
| Repeat | 91.363 | 92.934 | 89.858 | 97.905 | 97.807 |
| Agree | 91.404 | 93.711 | 86.632 | 98.461 | 97.875 |
| Contrast | 90.047 | 93.663 | 85.179 | 97.957 | 97.875 |
| Confirm | 84.393 | 93.560 | 84.252 | 90.662 | 97.726 |
| Adaptive | 91.150 | 93.666 | 91.305 | 97.153 | 97.783 |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Hold | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Clear | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Repeat | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Agree | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Contrast | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Confirm | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Adaptive | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 | 59.946 | 72.693 |
| Hold | 59.465 | 66.611 | 65.163 | 60.512 | 73.557 |
| Clear | 60.036 | 67.051 | 65.308 | 60.404 | 74.190 |
| Repeat | 60.879 | 67.382 | 64.465 | 59.980 | 72.717 |
| Agree | 61.626 | 66.764 | 65.228 | 60.387 | 68.926 |
| Contrast | 61.409 | 66.343 | 65.117 | 60.596 | 68.905 |
| Confirm | 60.103 | 66.835 | 67.270 | 59.964 | 73.292 |
| Adaptive | 59.431 | 66.810 | 65.216 | 60.229 | 73.027 |

## Unresolved without a new error versus recovered, WD (%)

Compare the same positives against newly recovered or still recovered negatives. These conditional AUROCs use different negative sets from full post AUROC. The final column assigns each position its trajectory mean, using future observations for diagnosis only.

| Domain | New recovery | Continued recovery | New recovery share of recovered | Retrospective mean |
|---|---:|---:|---:|---:|
| Logic | 47.79 | 62.66 | 21.50 | 57.09 |
| Factuality | 67.84 | 66.91 | 40.67 | 66.09 |
| Science | 56.83 | 67.00 | 22.87 | 62.50 |
| Math | 47.23 | 64.23 | 28.53 | 54.21 |
| Multi-hop | 66.60 | 77.82 | 46.83 | 60.86 |

## Where WD loses post pairs

Loss shares are percentages of all post inversions (ties cost half). Both slices use unresolved positives without a new error and with earlier positive history. Other positives account for the remainder. The gap scenario equates newly recovered and continued recovery AUROC in this subset, holding all other pairs fixed. This accounting exercise does not predict attainable gains. The last column is the post gain needed for +2 pp overall at fixed pre.

| Domain | Post weight (%) | Newly recovered loss (%) | Continued loss (%) | Gap scenario post (pp) | Gap scenario overall (pp) | Required post (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Logic | 14.10 | 24.99 | 65.26 | +2.88 | +0.41 | 14.18 |
| Factuality | 17.79 | 31.87 | 47.84 | -0.31 | -0.05 | 11.24 |
| Science | 65.42 | 25.37 | 65.42 | +2.13 | +1.40 | 3.06 |
| Math | 77.19 | 34.88 | 59.25 | +4.50 | +3.47 | 2.59 |
| Multi-hop | 21.07 | 50.91 | 38.39 | +4.67 | +0.98 | 9.49 |
