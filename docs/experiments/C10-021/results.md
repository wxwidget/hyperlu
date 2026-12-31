# C10-021 · Baseline time divided by HyperLU time

## paired · 36 successful runs on 3 matrices

| Baseline | HyperLU threads | Matrix | First | Updates | Complete |
|---|---:|---|---:|---:|---:|
| reference 2T | 2 | hcircuit | 1.327× | 0.984× | 1.196× |
| reference 2T | 2 | rajat26 | 1.641× | 1.013× | 1.456× |
| reference 2T | 2 | transient | 1.307× | 0.831× | 0.991× |
| reference 2T | 2 | Geomean | 1.417× | 0.939× | 1.199× |
| reference 4T | 4 | hcircuit | 1.488× | 1.022× | 1.327× |
| reference 4T | 4 | rajat26 | 1.153× | 0.964× | 1.103× |
| reference 4T | 4 | transient | 1.367× | 0.981× | 1.116× |
| reference 4T | 4 | Geomean | 1.328× | 0.989× | 1.178× |

## live · 40 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Updates | Complete |
|---|---:|---|---:|---:|---:|
| reference 1T | 1 | Geomean | 0.978× | 1.299× | 1.125× |
| reference 2T | 2 | Geomean | 1.445× | 1.097× | 1.321× |
| reference 4T | 4 | Geomean | 1.131× | 1.042× | 1.084× |
| cktso 1T | 1 | Geomean | 4.199× | 1.228× | 3.096× |
| cktso 2T | 2 | Geomean | 2.414× | 0.994× | 1.890× |
| cktso 4T | 4 | Geomean | 2.089× | 1.037× | 1.647× |
| klu 1T | 1 | Geomean | 0.519× | 1.677× | 0.926× |
| klu 1T | 2 | Geomean | 0.481× | 1.404× | 0.841× |
| klu 1T | 4 | Geomean | 0.418× | 1.343× | 0.738× |

## reg · 51 successful runs on 51 matrices
