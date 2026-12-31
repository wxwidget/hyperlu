# C10-019 · Baseline time / HyperLU time

- paired reference 4/4
- paired hyperlu 4/4
- live reference 4/4
- live hyperlu 4/4
- live klu 4/4
- live cktso 4/4
- retest reference 4/4
- retest hyperlu 4/4
- long reference 4/4
- long hyperlu 4/4

## Seven paired trials vs 515ecc3, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 7 | 1.017× | 1.344× | 1.215× | 1.342× | 1.141× |
| transient | 7 | 1.020× | 1.225× | 1.120× | 1.225× | 1.142× |
| rajat26 | 7 | 1.028× | 0.959× | 0.991× | 0.968× | 1.020× |
| rajat29 | 7 | 0.953× | 1.164× | 1.058× | 1.146× | 1.002× |
| Geomean (4) | | 1.004× | 1.164× | 1.093× | 1.162× | 1.074× |

## One paired trial vs 515ecc3, 100 updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 1 | 1.165× | 1.662× | 1.344× | 1.592× | 1.547× |
| transient | 1 | 0.761× | 1.174× | 1.110× | 1.168× | 1.120× |
| rajat26 | 1 | 0.827× | 0.983× | 1.012× | 0.989× | 0.920× |
| rajat29 | 1 | 1.118× | 1.290× | 1.084× | 1.242× | 1.216× |
| Geomean (4) | | 0.952× | 1.254× | 1.131× | 1.229× | 1.180× |

## First external run vs reference, one trial, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 1 | 0.696× | 0.667× | 1.215× | 0.731× | 0.714× |
| transient | 1 | 1.685× | 0.935× | 0.864× | 0.927× | 1.285× |
| rajat26 | 1 | 1.028× | 0.959× | 1.001× | 0.968× | 1.020× |
| rajat29 | 1 | 0.715× | 1.164× | 1.058× | 1.141× | 0.821× |
| Geomean (4) | | 0.964× | 0.913× | 1.027× | 0.930× | 0.936× |

## Additional trials

- external hyperlu 4/4
- external klu 4/4
- external cktso 4/4

## External runs vs cktso, three trials, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 3 | 3.979× | 0.907× | 1.147× | 0.924× | 2.565× |
| transient | 3 | 3.509× | 1.361× | 1.342× | 1.359× | 2.294× |
| rajat26 | 3 | 1.736× | 0.913× | 0.889× | 0.914× | 1.626× |
| rajat29 | 3 | 3.195× | 1.744× | 1.273× | 1.643× | 2.809× |
| Geomean (4) | | 2.966× | 1.184× | 1.149× | 1.172× | 2.277× |

## External runs vs klu, three trials, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 3 | 0.400× | 0.859× | 1.337× | 0.904× | 0.633× |
| transient | 3 | 0.717× | 3.667× | 1.479× | 3.456× | 2.075× |
| rajat26 | 3 | 0.182× | 1.123× | 1.201× | 1.147× | 0.311× |
| rajat29 | 3 | 0.340× | 1.714× | 1.276× | 1.621× | 0.668× |
| Geomean (4) | | 0.365× | 1.569× | 1.319× | 1.552× | 0.723× |

## Regression · one update

- reg reference 51/51
- reg hyperlu 51/51
- dev 21/21, lost []
- heldout 15/15, lost []
- blind 15/15, lost []
