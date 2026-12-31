# C10-025 · Baseline time divided by HyperLU time

## release · 10 successful runs on 1 matrix

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 4T | 4 | rajat29 | 1.371× | 1.013× | 1.067× | 1.026× | 1.163× |
| reference 4T | 4 | Geomean | 1.371× | 1.013× | 1.067× | 1.026× | 1.163× |

## live · 32 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 4T | 4 | Geomean | 1.072× | 1.050× | 1.034× | 1.046× | 1.065× |
| cktso 4T | 4 | Geomean | 3.457× | 1.239× | 1.498× | 1.270× | 2.530× |
| klu 1T | 4 | hcircuit | 0.743× | 1.335× | 1.346× | 1.337× | 1.041× |
| klu 1T | 4 | rajat26 | 0.535× | 1.176× | 1.273× | 1.196× | 0.747× |
| klu 1T | 4 | rajat29 | 0.521× | 1.510× | 1.399× | 1.487× | 0.852× |
| klu 1T | 4 | transient | 0.931× | 3.925× | 1.914× | 3.757× | 2.366× |
| klu 1T | 4 | Geomean | 0.663× | 1.747× | 1.463× | 1.729× | 1.119× |

## reg · 51 successful runs on 51 matrices

## First solve · median ms from two external trials

| Matrix | Solver | Setup and analyze | Factor | Solve |
|---|---|---:|---:|---:|
| hcircuit | hyperlu | 37.39 | 6.63 | 1.35 |
| hcircuit | klu | 18.39 | 13.93 | 1.39 |
| hcircuit | reference | 37.98 | 6.90 | 1.29 |
| rajat26 | hyperlu | 50.81 | 3.73 | 0.79 |
| rajat26 | klu | 20.65 | 8.10 | 0.83 |
| rajat26 | reference | 50.63 | 3.78 | 0.77 |
| rajat29 | hyperlu | 414.24 | 341.80 | 12.88 |
| rajat29 | klu | 222.33 | 155.27 | 17.02 |
| rajat29 | reference | 533.54 | 376.53 | 8.49 |
| transient | hyperlu | 202.08 | 49.68 | 2.44 |
| transient | klu | 60.64 | 167.59 | 5.98 |
| transient | reference | 212.90 | 57.66 | 3.32 |
