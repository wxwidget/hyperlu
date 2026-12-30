# C10-017 · Measured times and speedups

## paired · 3 trial(s)

- hyperlu 6/6
- reference 6/6

| Matrix | Baseline | Baseline ms | HyperLU ms | Setup | First | Ten updates | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| hcircuit | reference | 278.11 | 136.83 | 3.576× | 3.206× | 0.938× | 2.085× |
| twotone | reference | 1044.23 | 957.77 | 1.035× | 1.029× | 1.018× | 1.039× |
| scircuit | reference | 1023.67 | 565.37 | 3.341× | 2.919× | 0.999× | 1.811× |
| transient | reference | 1019.09 | 817.93 | 1.563× | 1.447× | 0.898× | 1.159× |
| ASIC_680k | reference | 2304.61 | 2013.09 | 1.185× | 1.141× | 1.096× | 1.134× |
| circuit5M_dc | reference | 31383.29 | 17804.81 | 2.359× | 2.276× | 1.077× | 1.763× |
| Geomean (6) | reference | | | 1.944× | 1.819× | 1.002× | 1.445× |

## holdout · 3 trial(s)

- hyperlu 4/4
- reference 4/4

| Matrix | Baseline | Baseline ms | HyperLU ms | Setup | First | Ten updates | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| ASIC_100k | reference | 764.91 | 812.87 | 0.962× | 0.957× | 1.084× | 0.895× |
| ASIC_320ks | reference | 1896.84 | 1887.10 | 0.968× | 1.003× | 0.982× | 1.005× |
| rajat26 | reference | 213.08 | 205.66 | 1.027× | 1.029× | 1.027× | 1.044× |
| rajat29 | reference | 3110.80 | 1502.78 | 3.383× | 2.577× | 1.025× | 2.113× |
| Geomean (4) | reference | | | 1.341× | 1.263× | 1.029× | 1.187× |

## live · 1 trial(s)

- hyperlu 4/4
- cktso 4/4
- klu 4/4

| Matrix | Baseline | Baseline ms | HyperLU ms | Setup | First | Ten updates | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| ASIC_100k | cktso | 2421.78 | 783.92 | 3.238× | 3.387× | 2.793× | 3.089× |
| ASIC_320ks | cktso | 3071.48 | 2068.91 | 1.800× | 1.541× | 1.370× | 1.485× |
| rajat26 | cktso | 386.66 | 205.50 | 2.014× | 2.022× | 0.912× | 1.882× |
| rajat29 | cktso | 4381.88 | 1759.00 | 4.647× | 2.963× | 1.240× | 2.491× |
| Geomean (4) | cktso | | | 2.717× | 2.365× | 1.442× | 2.153× |
| ASIC_100k | klu | 8452.08 | 783.92 | 0.170× | 2.391× | 19.138× | 10.782× |
| ASIC_320ks | klu | 12376.89 | 2068.91 | 0.113× | 0.878× | 16.326× | 5.982× |
| rajat26 | klu | 62.65 | 205.50 | 0.117× | 0.168× | 1.250× | 0.305× |
| rajat29 | klu | 1584.62 | 1759.00 | 0.553× | 0.592× | 1.720× | 0.901× |
| Geomean (4) | klu | | | 0.188× | 0.676× | 5.090× | 2.052× |

## large-results · 1 trial(s)

- hyperlu 6/6
- reference 6/6

| Matrix | Baseline | Baseline ms | HyperLU ms | Setup | First | Ten updates | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| G2_circuit | reference | 2968.00 | 3339.11 | 0.956× | 0.645× | 1.030× | 0.889× |
| torso2 | reference | 1152.58 | 1136.60 | 1.056× | 1.135× | 0.956× | 1.014× |
| bcircuit | reference | 231.71 | 139.57 | 3.516× | 2.837× | 0.966× | 1.660× |
| apache1 | reference | 6343.43 | 5494.50 | 0.942× | 1.780× | 1.002× | 1.155× |
| lung2 | reference | 89.47 | 88.26 | 1.019× | 1.013× | 1.015× | 1.014× |
| poisson3Db | reference | 56461.41 | 52215.25 | 1.053× | 1.661× | 0.963× | 1.081× |
| Geomean (6) | reference | | | 1.237× | 1.356× | 0.988× | 1.112× |

## main · 1 trial(s)

- Incomplete twotone klu trial 1 residual 1.9245666960506327e-07
- hyperlu 6/6
- cktso 6/6
- klu 5/6

| Matrix | Baseline | Baseline ms | HyperLU ms | Setup | First | Ten updates | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| hcircuit | cktso | 435.26 | 180.42 | 3.690× | 3.396× | 0.886× | 2.412× |
| twotone | cktso | 8344.89 | 898.47 | 4.555× | 6.215× | 12.416× | 9.288× |
| scircuit | cktso | 1556.46 | 582.77 | 5.450× | 4.743× | 1.067× | 2.671× |
| transient | cktso | 1406.28 | 643.20 | 3.322× | 3.018× | 1.355× | 2.186× |
| ASIC_680k | cktso | 3875.69 | 2222.24 | 2.146× | 1.938× | 1.466× | 1.744× |
| circuit5M_dc | cktso | 38204.43 | 19918.74 | 3.061× | 2.504× | 1.141× | 1.918× |
| Geomean (6) | cktso | | | 3.549× | 3.371× | 1.728× | 2.755× |
| hcircuit | klu | 226.82 | 180.42 | 0.196× | 0.336× | 2.688× | 1.257× |
| twotone | klu | — | 898.47 | — | — | — | — |
| scircuit | klu | 798.46 | 582.77 | 0.470× | 0.798× | 1.812× | 1.370× |
| transient | klu | 1157.55 | 643.20 | 0.206× | 0.611× | 2.988× | 1.800× |
| ASIC_680k | klu | 5581.39 | 2222.24 | 0.075× | 0.478× | 5.429× | 2.512× |
| circuit5M_dc | klu | 96760.55 | 19918.74 | 0.237× | 1.192× | 9.717× | 4.858× |
| Geomean (5) | klu | | | 0.202× | 0.622× | 3.776× | 2.068× |

## Baseline Analyze probe (ms)

| Matrix | Matching + scaling | SCC | Block order | Whole order | Symbolic + plan |
|---|---:|---:|---:|---:|---:|
| hcircuit | 21.02 | 3.67 | 0.01 | 236.96 | 20.29 |
| twotone | nested Schur | — | — | — | — |
| scircuit | 21.20 | 9.10 | 0.03 | 595.96 | 59.75 |
| transient | 16.84 | 6.21 | 0.01 | 456.05 | 50.22 |
| ASIC_680k | 178.25 | 33.60 | 428.20 | 0.00 | 648.16 |
| circuit5M_dc | 59.55 | 389.33 | 0.03 | 14907.06 | 3811.72 |

## First factor storage · outside timed runs

| Matrix | Previous method | Current method | Previous entries | Current entries | Change |
|---|---:|---:|---:|---:|---:|
| hcircuit | 5 | 7 | 640342 | 642662 | +0.362% |
| twotone | 11 | 11 | 3482804 | 3482804 | +0.000% |
| scircuit | 7 | 7 | 2264760 | 2264760 | +0.000% |
| transient | 8 | 8 | 1900308 | 1900308 | +0.000% |
| ASIC_680k | 8 | 8 | 4797902 | 4797902 | +0.000% |
| circuit5M_dc | 7 | 7 | 49948855 | 49948855 | +0.000% |
| ASIC_100k | 11 | 11 | 3264033 | 3264033 | +0.000% |
| ASIC_320ks | 5 | 5 | 3444363 | 3444363 | +0.000% |
| rajat26 | 8 | 8 | 334645 | 334645 | +0.000% |
| rajat29 | 7 | 7 | 4339897 | 4339897 | +0.000% |

## Ten updates by phase · one trial, ms

| Matrix | Solver | Refactor | Solve | Refactor share |
|---|---|---:|---:|---:|
| hcircuit | hyperlu | 56.75 | 13.94 | 80.3% |
| hcircuit | cktso | 51.60 | 11.03 | 82.4% |
| hcircuit | klu | 160.07 | 29.93 | 84.2% |
| twotone | hyperlu | 388.96 | 56.32 | 87.4% |
| twotone | cktso | 5366.87 | 161.62 | 97.1% |
| twotone | klu | — | — | — |
| scircuit | hyperlu | 273.75 | 54.82 | 83.3% |
| scircuit | cktso | 287.43 | 63.29 | 82.0% |
| scircuit | klu | 507.17 | 88.33 | 85.2% |
| transient | hyperlu | 288.56 | 33.13 | 89.7% |
| transient | cktso | 397.34 | 38.52 | 91.2% |
| transient | klu | 920.58 | 40.53 | 95.8% |
| ASIC_680k | hyperlu | 708.77 | 204.01 | 77.6% |
| ASIC_680k | cktso | 1190.57 | 147.47 | 89.0% |
| ASIC_680k | klu | 4830.56 | 125.26 | 97.5% |
| circuit5M_dc | hyperlu | 7451.55 | 1114.10 | 87.0% |
| circuit5M_dc | cktso | 8473.74 | 1301.73 | 86.7% |
| circuit5M_dc | klu | 80440.93 | 2790.63 | 96.6% |
| ASIC_100k | hyperlu | 351.37 | 41.40 | 89.5% |
| ASIC_100k | cktso | 1013.96 | 83.00 | 92.4% |
| ASIC_100k | klu | 7413.04 | 103.82 | 98.6% |
| ASIC_320ks | hyperlu | 598.24 | 85.35 | 87.5% |
| ASIC_320ks | cktso | 849.05 | 87.37 | 90.7% |
| ASIC_320ks | klu | 11031.02 | 129.33 | 98.8% |
| rajat26 | hyperlu | 20.76 | 5.25 | 79.8% |
| rajat26 | cktso | 18.77 | 4.93 | 79.2% |
| rajat26 | klu | 25.50 | 7.00 | 78.5% |
| rajat29 | hyperlu | 386.90 | 95.23 | 80.2% |
| rajat29 | cktso | 491.32 | 106.68 | 82.2% |
| rajat29 | klu | 700.69 | 128.36 | 84.5% |
