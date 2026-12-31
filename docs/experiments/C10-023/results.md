# C10-023 · Baseline time divided by HyperLU time

## release · 24 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 4T | 4 | hcircuit | 1.060× | 0.961× | 0.940× | 0.957× | 1.056× |
| reference 4T | 4 | rajat26 | 0.831× | 1.022× | 1.044× | 1.027× | 0.892× |
| reference 4T | 4 | rajat29 | 1.054× | 2.208× | 1.306× | 2.066× | 1.247× |
| reference 4T | 4 | transient | 1.164× | 1.508× | 1.145× | 1.459× | 1.316× |
| reference 4T | 4 | Geomean | 1.020× | 1.345× | 1.100× | 1.312× | 1.115× |

## three · 8 successful runs on 2 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 3T | 3 | rajat29 | 0.963× | 2.008× | 1.198× | 1.879× | 1.174× |
| reference 3T | 3 | transient | 1.414× | 1.732× | 2.094× | 1.757× | 1.610× |
| reference 3T | 3 | Geomean | 1.167× | 1.865× | 1.584× | 1.817× | 1.375× |

## live · 16 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 4T | 4 | Geomean | 1.000× | 1.230× | 1.135× | 1.214× | 1.065× |
| cktso 4T | 4 | Geomean | 2.640× | 1.225× | 1.416× | 1.244× | 2.074× |
| klu 1T | 4 | Geomean | 0.483× | 1.640× | 1.454× | 1.634× | 0.892× |

## reg · 51 successful runs on 51 matrices

## fixed-pairs · 12 successful runs on 2 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 4T | 4 | rajat29 | 1.086× | 1.064× | 0.995× | 1.081× | 1.086× |
| reference 4T | 4 | transient | 0.978× | 1.116× | 0.986× | 1.104× | 1.042× |
| reference 4T | 4 | Geomean | 1.031× | 1.090× | 0.991× | 1.092× | 1.064× |
