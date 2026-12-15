# Qwen direct kappa ablation

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 91.195 | 90.126 | 87.380 |
| Kc | 91.080 | 90.126 | 87.380 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 93.402 | 93.191 | 91.604 |
| Kc | 93.642 | 93.191 | 91.604 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 86.263 | 87.344 | 86.201 |
| Kc | 85.350 | 87.344 | 86.201 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 83.833 | 87.796 | 75.582 |
| Kc | 84.409 | 89.170 | 76.890 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 92.369 | 92.976 | 91.722 |
| Kc | 93.369 | 93.903 | 93.388 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| Ke | 52.529 | 66.966 | 63.623 |
| Kc | 51.550 | 70.131 | 64.666 |

## Selected layer / epoch

|Configuration|Logic|Fact|Science|
|---|---:|---:|---:|
| Ke | 47 / 4 | 47 / 8 | 47 / 3 |
| Kc | 35 / 4 | 47 / 8 | 47 / 3 |
