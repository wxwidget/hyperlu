# C10-024 · Baseline time divided by HyperLU time

## release · 24 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 4T | 4 | hcircuit | 1.626× | 1.143× | 1.076× | 1.144× | 1.397× |
| reference 4T | 4 | rajat26 | 1.448× | 1.017× | 1.028× | 1.026× | 1.322× |
| reference 4T | 4 | rajat29 | 1.120× | 0.879× | 0.818× | 0.880× | 1.043× |
| reference 4T | 4 | transient | 0.976× | 0.976× | 1.451× | 0.985× | 0.981× |
| reference 4T | 4 | Geomean | 1.267× | 0.999× | 1.071× | 1.005× | 1.173× |

## live · 32 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| reference 4T | 4 | Geomean | 1.342× | 1.027× | 0.989× | 1.022× | 1.224× |
| cktso 4T | 4 | Geomean | 3.271× | 1.236× | 1.514× | 1.277× | 2.417× |
| klu 1T | 4 | hcircuit | 0.699× | 1.295× | 1.482× | 1.330× | 1.013× |
| klu 1T | 4 | rajat26 | 0.540× | 1.165× | 1.226× | 1.177× | 0.745× |
| klu 1T | 4 | rajat29 | 0.436× | 1.670× | 1.716× | 1.678× | 0.779× |
| klu 1T | 4 | transient | 0.974× | 3.747× | 1.734× | 3.571× | 2.397× |
| klu 1T | 4 | Geomean | 0.633× | 1.753× | 1.525× | 1.750× | 1.090× |

## reg · 51 successful runs on 51 matrices

## First solve · median ms from two external trials

| Matrix | Solver | Setup and analyze | Factor | Solve |
|---|---|---:|---:|---:|
| hcircuit | hyperlu | 38.17 | 8.15 | 1.35 |
| hcircuit | klu | 18.13 | 13.76 | 1.39 |
| hcircuit | reference | 73.97 | 7.61 | 1.34 |
| rajat26 | hyperlu | 50.41 | 3.74 | 0.73 |
| rajat26 | klu | 20.42 | 8.29 | 0.91 |
| rajat26 | reference | 80.72 | 4.76 | 0.86 |
| rajat29 | hyperlu | 583.16 | 424.74 | 7.71 |
| rajat29 | klu | 261.84 | 156.28 | 12.98 |
| rajat29 | reference | 669.80 | 468.79 | 7.96 |
| transient | hyperlu | 181.41 | 45.62 | 2.91 |
| transient | klu | 59.18 | 160.26 | 4.56 |
| transient | reference | 187.29 | 49.57 | 2.77 |

## scale · 32 successful runs on 4 matrices

| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |
|---|---:|---|---:|---:|---:|---:|---:|
| klu 1T | 1 | hcircuit | 0.466× | 1.441× | 1.397× | 1.433× | 0.829× |
| klu 1T | 1 | rajat26 | 0.505× | 1.114× | 1.153× | 1.122× | 0.701× |
| klu 1T | 1 | rajat29 | 0.416× | 1.794× | 1.310× | 1.688× | 0.763× |
| klu 1T | 1 | transient | 0.617× | 3.333× | 1.416× | 3.139× | 1.802× |
| klu 1T | 1 | Geomean | 0.496× | 1.760× | 1.315× | 1.709× | 0.945× |
| klu 1T | 2 | hcircuit | 0.608× | 1.370× | 1.266× | 1.350× | 0.926× |
| klu 1T | 2 | rajat26 | 0.539× | 1.164× | 1.245× | 1.180× | 0.745× |
| klu 1T | 2 | rajat29 | 0.501× | 1.372× | 1.255× | 1.350× | 0.807× |
| klu 1T | 2 | transient | 0.733× | 3.947× | 2.234× | 3.813× | 2.139× |
| klu 1T | 2 | Geomean | 0.589× | 1.714× | 1.450× | 1.692× | 1.045× |
| klu 1T | 4 | hcircuit | 0.813× | 1.500× | 1.425× | 1.485× | 1.154× |
| klu 1T | 4 | rajat26 | 0.514× | 0.880× | 0.975× | 0.899× | 0.646× |
| klu 1T | 4 | rajat29 | 0.408× | 1.524× | 1.458× | 1.510× | 0.729× |
| klu 1T | 4 | transient | 0.738× | 3.908× | 1.860× | 3.719× | 2.134× |
| klu 1T | 4 | Geomean | 0.596× | 1.674× | 1.393× | 1.655× | 1.038× |

## HyperLU one thread divided by HyperLU parallel time

| Threads | First | Updates | Complete |
|---:|---:|---:|---:|
| 2 | 1.184× | 0.991× | 1.107× |
| 4 | 1.213× | 0.967× | 1.105× |
