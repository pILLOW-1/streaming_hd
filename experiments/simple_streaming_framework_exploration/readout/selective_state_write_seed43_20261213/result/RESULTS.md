# Selective state writing on Qwen VAL

## Step VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| Discount | 93.879 | 89.510 | 83.422 | 79.695 | 92.610 |
| Change | 94.423 | 90.108 | 84.354 | 80.691 | 93.471 |
| BothFixed | 93.879 | 89.510 | 83.422 | 79.695 | 92.610 |
| Matched | 94.277 | 90.097 | 84.195 |  |  |
| Constant | 94.423 | 90.108 | 84.354 |  |  |
| Switch | 94.423 | 90.108 | 84.354 |  |  |
| Joint | 94.277 | 90.097 | 84.195 |  |  |
| Reverse | 94.423 | 90.108 | 84.354 |  |  |
| Fresh | 94.423 | 90.108 | 84.354 |  |  |
| JointFresh | 94.277 | 90.097 | 84.195 |  |  |

## Prefix VAL AUROC (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 86.702 | 88.909 | 74.049 | 68.591 | 92.518 |
| Discount | 86.664 | 88.842 | 73.801 | 68.625 | 92.429 |
| Change | 86.498 | 89.148 | 76.181 | 67.169 | 92.707 |
| BothFixed | 86.419 | 89.120 | 75.771 | 68.498 | 92.532 |
| Matched | 86.675 | 88.851 | 74.001 |  |  |
| Constant | 86.966 | 89.285 | 75.894 |  |  |
| Switch | 86.812 | 89.254 | 75.797 |  |  |
| Joint | 86.844 | 89.225 | 75.759 |  |  |
| Reverse | 86.814 | 88.936 | 74.433 |  |  |
| Fresh | 83.479 | 88.946 | 74.878 |  |  |
| JointFresh | 83.238 | 88.985 | 74.870 |  |  |

## Step VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| Discount | 94.761 | 90.232 | 84.438 | 83.959 | 92.780 |
| Change | 95.749 | 93.483 | 89.889 | 90.547 | 95.759 |
| BothFixed | 94.761 | 90.232 | 84.438 | 83.959 | 92.780 |
| Matched | 95.377 | 92.727 | 88.607 |  |  |
| Constant | 95.749 | 93.483 | 89.889 |  |  |
| Switch | 95.749 | 93.483 | 89.889 |  |  |
| Joint | 95.377 | 92.727 | 88.607 |  |  |
| Reverse | 95.749 | 93.483 | 89.889 |  |  |
| Fresh | 95.749 | 93.483 | 89.889 |  |  |
| JointFresh | 95.377 | 92.727 | 88.607 |  |  |

## Prefix VAL A_pre (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 91.166 | 93.695 | 92.533 | 97.852 | 97.810 |
| Discount | 91.152 | 93.714 | 92.397 | 97.869 | 97.796 |
| Change | 91.077 | 94.200 | 94.772 | 98.049 | 97.856 |
| BothFixed | 91.060 | 94.171 | 94.996 | 98.514 | 97.844 |
| Matched | 91.148 | 93.632 | 92.487 |  |  |
| Constant | 91.525 | 94.126 | 94.320 |  |  |
| Switch | 91.478 | 94.106 | 94.235 |  |  |
| Joint | 91.501 | 94.059 | 94.155 |  |  |
| Reverse | 91.286 | 93.715 | 92.857 |  |  |
| Fresh | 86.492 | 94.119 | 93.710 |  |  |
| JointFresh | 86.174 | 94.141 | 93.464 |  |  |

## Step VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| Discount | 90.930 | 88.864 | 83.202 | 79.268 | 92.516 |
| Change | 89.988 | 87.083 | 83.158 | 79.704 | 92.197 |
| BothFixed | 90.930 | 88.864 | 83.202 | 79.268 | 92.516 |
| Matched | 90.601 | 87.739 | 83.242 |  |  |
| Constant | 89.988 | 87.083 | 83.158 |  |  |
| Switch | 89.988 | 87.083 | 83.158 |  |  |
| Joint | 90.601 | 87.739 | 83.242 |  |  |
| Reverse | 89.988 | 87.083 | 83.158 |  |  |
| Fresh | 89.988 | 87.083 | 83.158 |  |  |
| JointFresh | 90.601 | 87.739 | 83.242 |  |  |

## Prefix VAL A_post (%)

| Arm | Logic | Fact | Science | Math | Multi-hop |
|---|---:|---:|---:|---:|---:|
| WD | 59.513 | 66.791 | 64.279 | 59.946 | 72.693 |
| Discount | 59.329 | 66.321 | 63.971 | 59.986 | 72.319 |
| Change | 58.608 | 65.801 | 66.353 | 58.046 | 73.416 |
| BothFixed | 58.153 | 65.775 | 65.609 | 59.631 | 72.626 |
| Matched | 59.433 | 66.755 | 64.229 |  |  |
| Constant | 59.198 | 66.912 | 66.155 |  |  |
| Switch | 58.387 | 66.828 | 66.050 |  |  |
| Joint | 58.475 | 66.879 | 66.036 |  |  |
| Reverse | 59.571 | 66.850 | 64.694 |  |  |
| Fresh | 65.125 | 65.037 | 64.924 |  |  |
| JointFresh | 65.357 | 65.156 | 65.041 |  |  |

## Direct gate performance on VAL

No current Step error and an earlier positive Prefix. The gate predicts any change. Previous positive and negative subsets measure correction and re-entry respectively. Scores in percent.

| Domain | Change | Correction | Re-entry |
|---|---:|---:|---:|
| Logic | 48.24 | 42.47 | 52.78 |
| Factuality | 66.00 | 70.28 | 50.08 |
| Science | 53.07 | 47.26 | 62.98 |

## Prefix pair diagnostics

AUROC changes from WD, in pp. Both endpoints have prior error history and no current Step error. Stable compares persistent error with continued recovery. Flip compares re-entry with immediate correction. Comparisons use dependent pairs on reused VAL data.

| Domain | Arm | Stable | Flip |
|---|---|---:|---:|
| Logic | Discount | -0.03 | +0.13 |
| Logic | Change | -1.01 | -1.85 |
| Logic | BothFixed | -1.45 | -1.44 |
| Logic | Matched | +0.06 | +0.08 |
| Logic | Constant | +0.10 | -2.45 |
| Logic | Switch | -1.05 | -2.28 |
| Logic | Joint | -0.81 | -2.06 |
| Logic | Reverse | +0.18 | -0.47 |
| Logic | Fresh | +8.06 | -3.12 |
| Logic | JointFresh | +8.48 | -2.91 |
| Factuality | Discount | -0.13 | +0.65 |
| Factuality | Change | -1.56 | +0.78 |
| Factuality | BothFixed | -2.11 | +0.27 |
| Factuality | Matched | -0.06 | +0.18 |
| Factuality | Constant | +0.11 | -0.09 |
| Factuality | Switch | -0.07 | -0.05 |
| Factuality | Joint | -0.13 | -0.11 |
| Factuality | Reverse | +0.06 | -0.06 |
| Factuality | Fresh | -1.85 | +0.68 |
| Factuality | JointFresh | -1.81 | +0.57 |
| Science | Discount | -0.18 | +0.03 |
| Science | Change | +2.53 | -0.58 |
| Science | BothFixed | +1.71 | -0.21 |
| Science | Matched | -0.04 | +0.01 |
| Science | Constant | +2.32 | -0.53 |
| Science | Switch | +2.21 | -0.46 |
| Science | Joint | +2.19 | -0.42 |
| Science | Reverse | +0.52 | -0.06 |
| Science | Fresh | +0.69 | -1.86 |
| Science | JointFresh | +0.80 | -1.82 |
| Math | Discount | +0.18 | +0.12 |
| Math | Change | -2.16 | -0.98 |
| Math | BothFixed | +0.07 | -0.42 |
| Multi-hop | Discount | -0.03 | +0.17 |
| Multi-hop | Change | +1.48 | -1.79 |
| Multi-hop | BothFixed | +1.14 | -1.01 |
