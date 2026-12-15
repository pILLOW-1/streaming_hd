# Qwen H3 independent selection

## Step TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 91.596 | 89.868 | 87.380 |

## Step TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 93.939 | 92.834 | 91.604 |

## Step TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 86.357 | 87.176 | 86.201 |

## Prefix TEST AUROC (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 86.584 | 90.568 | 77.339 |

## Prefix TEST A_pre (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 95.150 | 95.539 | 96.766 |

## Prefix TEST A_post (%)

| Configuration | Logic | Fact | Science |
|---|---:|---:|---:|
| H3ind | 55.171 | 70.577 | 62.945 |

## Selected layer / epoch

| Domain | Step | Prefix |
|---|---:|---:|
| Logic | 48 / 9 | 33 / 11 |
| Factuality | 47 / 5 | 48 / 8 |
| Science | 47 / 3 | 6 / 1 |
