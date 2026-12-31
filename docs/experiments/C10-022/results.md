# C10-022 · Baseline time divided by HyperLU time

## release · 24 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 2T | 2 | hcircuit | 0.954× | 0.972× | 1.004× | 0.978× | 0.962× |
| reference 2T | 2 | rajat26 | 1.013× | 0.972× | 0.985× | 0.975× | 1.006× |
| reference 2T | 2 | rajat29 | 0.812× | 2.104× | 1.559× | 2.059× | 1.132× |
| reference 2T | 2 | transient | 0.878× | 1.027× | 0.919× | 1.016× | 1.065× |
| reference 2T | 2 | Geomean | 0.911× | 1.195× | 1.091× | 1.188× | 1.039× |

## live · 16 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 2T | 2 | Geomean | 1.063× | 1.238× | 1.070× | 1.214× | 1.118× |
| cktso 2T | 2 | Geomean | 2.446× | 1.202× | 1.420× | 1.234× | 1.964× |
| klu 1T | 2 | Geomean | 0.484× | 1.705× | 1.371× | 1.684× | 0.918× |

## reg · 51 successful runs on 51 matrices
