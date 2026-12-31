# C10-020 · Baseline time / HyperLU time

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

## Seven paired trials vs d0dc06b, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 7 | 1.359× | 0.994× | 1.016× | 0.990× | 1.172× |
| transient | 7 | 0.847× | 1.027× | 1.005× | 1.023× | 0.922× |
| rajat26 | 7 | 3.050× | 1.021× | 1.008× | 1.019× | 2.423× |
| rajat29 | 7 | 1.213× | 1.055× | 1.039× | 1.034× | 1.141× |
| Geomean (4) | | 1.437× | 1.024× | 1.017× | 1.016× | 1.315× |

## One paired trial vs d0dc06b, 100 updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 1 | 2.880× | 1.167× | 1.172× | 1.168× | 1.326× |
| transient | 1 | 0.838× | 0.973× | 0.976× | 0.973× | 0.961× |
| rajat26 | 1 | 3.107× | 1.122× | 1.107× | 1.119× | 1.475× |
| rajat29 | 1 | 1.135× | 1.243× | 1.094× | 1.211× | 1.195× |
| Geomean (4) | | 1.708× | 1.122× | 1.085× | 1.114× | 1.224× |

## First external run vs reference, one trial, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 1 | 1.359× | 1.003× | 1.062× | 1.014× | 1.183× |
| transient | 1 | 0.810× | 1.066× | 1.027× | 1.062× | 0.934× |
| rajat26 | 1 | 2.884× | 0.855× | 0.791× | 0.842× | 2.202× |
| rajat29 | 1 | 1.243× | 1.116× | 1.082× | 1.109× | 1.208× |
| Geomean (4) | | 1.409× | 1.005× | 0.983× | 1.001× | 1.309× |

## Additional trials

- external hyperlu 4/4
- external klu 4/4
- external cktso 4/4

## External runs vs cktso, three trials, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 3 | 8.978× | 1.168× | 1.044× | 1.144× | 4.935× |
| transient | 3 | 3.140× | 1.319× | 1.377× | 1.325× | 2.315× |
| rajat26 | 3 | 5.465× | 0.871× | 0.900× | 0.877× | 4.168× |
| rajat29 | 3 | 3.359× | 1.541× | 1.192× | 1.478× | 2.849× |
| Geomean (4) | | 4.770× | 1.199× | 1.114× | 1.184× | 3.413× |

## External runs vs klu, three trials, ten updates

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| hcircuit | 3 | 0.750× | 1.316× | 1.387× | 1.330× | 1.040× |
| transient | 3 | 0.671× | 3.628× | 1.510× | 3.435× | 2.038× |
| rajat26 | 3 | 0.492× | 1.160× | 1.244× | 1.179× | 0.703× |
| rajat29 | 3 | 0.349× | 1.678× | 1.277× | 1.593× | 0.668× |
| Geomean (4) | | 0.542× | 1.746× | 1.351× | 1.711× | 0.999× |

## Regression · one update

- reg reference 51/51
- reg hyperlu 51/51
- dev 21/21, lost []
- heldout 15/15, lost []
- blind 15/15, lost []

## rajat26 · ablations, seven pairs each

- full-pairs reference 1/1
- full-pairs hyperlu 1/1

## Compared with AMO2 on the full block

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| rajat26 | 7 | 1.072× | 1.011× | 0.981× | 1.013× | 1.050× |
| Geomean (1) | | 1.072× | 1.011× | 0.981× | 1.013× | 1.050× |
- prefix-pairs reference 1/1
- prefix-pairs hyperlu 1/1

## Compared with waves without interleaving

| Matrix | Pairs | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|
| rajat26 | 7 | 0.993× | 1.031× | 1.006× | 1.026× | 1.002× |
| Geomean (1) | | 0.993× | 1.031× | 1.006× | 1.026× | 1.002× |
