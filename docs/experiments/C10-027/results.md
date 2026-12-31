# C10-027 · Baseline time divided by HyperLU time

## release · 22 successful runs · matrices tested = 1

| Baseline | HyperLU threads | First | Refactor | Solve | Updates | Complete |
|---|---:|---:|---:|---:|---:|---:|
| reference 4T | 4 | 0.989× | 1.560× | 1.011× | 1.407× | 1.210× |

## live · 70 successful runs · matrices tested = 1

| Baseline | HyperLU threads | First | Refactor | Solve | Updates | Complete |
|---|---:|---:|---:|---:|---:|---:|
| hyperlu 1T | 2 | 1.267× | 1.420× | 0.985× | 1.209× | 1.235× |
| hyperlu 1T | 4 | 1.259× | 1.569× | 1.008× | 1.406× | 1.324× |
| reference 1T | 1 | 1.035× | 1.001× | 1.027× | 1.012× | 1.024× |
| reference 2T | 2 | 1.004× | 1.435× | 0.961× | 1.217× | 1.144× |
| reference 4T | 4 | 1.012× | 1.413× | 0.999× | 1.274× | 1.122× |
| klu 1T | 1 | 0.494× | 1.141× | 1.283× | 1.174× | 0.880× |
| klu 1T | 2 | 0.626× | 1.641× | 1.263× | 1.588× | 1.165× |
| klu 1T | 4 | 0.619× | 1.674× | 1.279× | 1.539× | 1.108× |
| cktso 1T | 1 | 5.153× | 0.863× | 0.931× | 0.880× | 2.707× |
| cktso 2T | 2 | 4.429× | 1.070× | 0.830× | 1.038× | 2.514× |
| cktso 4T | 4 | 3.225× | 1.037× | 0.732× | 0.926× | 2.032× |

## reg · 51 successful runs · matrices tested = 51

## KLU 1T / HyperLU · first solve plus N updates

| Requested threads | N=0 | N=1 | N=10 | N=30 |
|---:|---:|---:|---:|---:|
| 1 | 0.494× | 0.523× | 0.700× | 0.880× |
| 2 | 0.626× | 0.656× | 0.879× | 1.165× |
| 4 | 0.619× | 0.645× | 0.838× | 1.108× |
