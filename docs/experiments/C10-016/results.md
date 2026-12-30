# C10-016 · Large circuit workloads

Median milliseconds for the first solve plus ten updates. A dash indicates incomplete coverage.

| Matrix | HyperLU | Previous | CKTSO | KLU | HyperLU first | HyperLU updates |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 278.70 | 262.26 | 411.97 | 98.90 | 219.84 | 57.90 |
| twotone | 990.13 | 1022.19 | 8081.91 | — | 524.02 | 466.11 |
| scircuit | 1091.70 | 1002.08 | 1554.36 | 636.81 | 743.13 | 346.86 |
| transient | 1058.32 | 1047.98 | 1547.74 | 1319.24 | 677.71 | 373.93 |
| ASIC_680k | 2107.44 | 2230.63 | 4135.17 | 5389.19 | 1154.42 | 935.16 |
| circuit5M_dc | 24088.32 | 24489.72 | 36564.49 | 86969.53 | 16216.57 | 8205.38 |

Speedup is baseline / HyperLU. Parentheses give valid pairs out of six.

| Baseline | First | Updates | Complete | Setup | Factor | Refactor | Solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| previous | 1.010× (6) | 0.980× (6) | 0.991× (6) | 1.013× (6) | 0.994× (6) | 0.982× (6) | 0.956× (6) |
| cktso | 2.081× (6) | 1.681× (6) | 2.044× (6) | 2.021× (6) | 2.496× (6) | 1.747× (6) | 1.128× (6) |
| klu | 0.352× (5) | 2.888× (5) | 1.192× (5) | 0.101× (5) | 3.348× (5) | 3.138× (5) | 1.169× (5) |

## Per-case speedups

| Matrix | Baseline | First | Ten updates | Complete |
|---|---|---:|---:|---:|
| hcircuit | cktso | 1.62× | 0.93× | 1.48× |
| hcircuit | klu | 0.17× | 1.07× | 0.36× |
| twotone | cktso | 4.73× | 12.02× | 8.16× |
| twotone | klu | — | — | — |
| scircuit | cktso | 1.65× | 1.02× | 1.39× |
| scircuit | klu | 0.23× | 1.34× | 0.58× |
| transient | cktso | 1.66× | 1.10× | 1.45× |
| transient | klu | 0.35× | 2.92× | 1.25× |
| ASIC_680k | cktso | 2.33× | 1.49× | 1.97× |
| ASIC_680k | klu | 0.59× | 5.00× | 2.58× |
| circuit5M_dc | cktso | 1.65× | 1.20× | 1.52× |
| circuit5M_dc | klu | 0.67× | 9.57× | 3.62× |

## HyperLU time breakdown (ms)

Setup includes initialization and Analyze. Solve includes all eleven solves. The medians of the components need not sum to the median total.

| Matrix | Setup | First factor | Ten refactors | Eleven solves |
|---|---:|---:|---:|---:|
| hcircuit | 206.14 | 7.61 | 46.34 | 13.35 |
| twotone | 440.33 | 77.71 | 408.03 | 64.06 |
| scircuit | 690.95 | 46.33 | 289.85 | 63.00 |
| transient | 575.81 | 67.16 | 335.58 | 42.53 |
| ASIC_680k | 1023.60 | 132.32 | 727.26 | 240.94 |
| circuit5M_dc | 15189.64 | 908.73 | 7223.25 | 1102.71 |

## Index maps and process memory

| Matrix | Order | nnz | Previous maps MiB | Current maps MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| hcircuit | 105676 | 513072 | 3.91 | 1.96 | 49.85 |
| twotone | 120750 | 1206265 | 0.00 | 0.00 | 195.97 |
| scircuit | 170998 | 958936 | 7.32 | 3.66 | 148.95 |
| transient | 178866 | 961368 | 7.33 | 3.67 | 126.76 |
| ASIC_680k | 682862 | 2638997 | 31.80 | 15.90 | 420.57 |
| circuit5M_dc | 3523317 | 14865409 | 113.41 | 56.71 | 2442.13 |

## Coverage

- hyperlu 6/6
- previous 6/6
- cktso 6/6
- klu 5/6

## Incomplete trials

- twotone klu trial 1 residual 1.9245666960506327e-07
- twotone klu trial 2 residual 1.9245666960506327e-07
- twotone klu trial 3 residual 1.9245666960506327e-07
