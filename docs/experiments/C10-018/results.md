# C10-018 · Baseline time / HyperLU time

- pair hyperlu 1T 2/2
- pair reference 1T 2/2
- epair hyperlu 1T 2/2
- epair reference 1T 2/2

## Kernel screening

| Matrix | Pairs | setup | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| scircuit | 3 | 0.987× | 0.997× | 1.049× | 1.013× | 1.043× | 1.037× |
| ASIC_680k | 3 | 1.154× | 1.150× | 1.281× | 0.964× | 1.183× | 1.132× |
| circuit5M_dc | 3 | 0.886× | 0.900× | 1.256× | 1.085× | 1.232× | 1.035× |
| ASIC_320ks | 3 | 0.972× | 0.980× | 1.337× | 1.061× | 1.298× | 1.052× |
| Geomean (4) | | 0.995× | 1.003× | 1.226× | 1.030× | 1.185× | 1.063× |

## Coverage and failures

- live ('twotone', 'klu', 1, 1) residual 1.9245666960506327e-07
- live hyperlu 1T 10/10
- live reference 1T 10/10
- live cktso 1T 10/10
- live klu 1T 9/10
- smp hyperlu 2T 4/4
- smp hyperlu 4T 4/4
- clean hyperlu 1T 4/4
- clean reference 1T 4/4

## Clean builds vs 2ced57f

| Matrix | Pairs | setup | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| scircuit | 3 | 1.010× | 1.019× | 1.046× | 1.009× | 1.040× | 1.031× |
| ASIC_680k | 3 | 1.071× | 1.100× | 1.214× | 1.015× | 1.162× | 1.127× |
| circuit5M_dc | 3 | 0.988× | 1.004× | 1.150× | 0.945× | 1.119× | 1.037× |
| ASIC_320ks | 3 | 0.782× | 0.798× | 1.470× | 1.010× | 1.404× | 0.997× |
| Geomean (4) | | 0.956× | 0.974× | 1.211× | 0.994× | 1.174× | 1.047× |

## All seven pairs vs 2ced57f, mixed link layouts

| Matrix | Pairs | setup | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| scircuit | 7 | 1.010× | 1.019× | 1.049× | 1.013× | 1.043× | 1.037× |
| ASIC_680k | 7 | 1.071× | 1.100× | 1.246× | 0.989× | 1.173× | 1.127× |
| circuit5M_dc | 7 | 0.988× | 0.980× | 1.153× | 0.999× | 1.131× | 1.035× |
| ASIC_320ks | 7 | 0.820× | 0.826× | 1.337× | 1.010× | 1.298× | 1.052× |
| Geomean (4) | | 0.968× | 0.976× | 1.191× | 1.003× | 1.157× | 1.062× |

## Ten circuits vs reference, one trial

| Matrix | Pairs | setup | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| hcircuit | 1 | 2.113× | 1.976× | 0.999× | 1.044× | 1.008× | 1.492× |
| twotone | 1 | 1.076× | 1.079× | 1.072× | 1.079× | 1.073× | 1.076× |
| scircuit | 1 | 1.454× | 1.323× | 1.096× | 1.026× | 1.084× | 1.190× |
| transient | 1 | 1.264× | 1.304× | 1.067× | 1.001× | 1.061× | 1.173× |
| ASIC_680k | 1 | 0.662× | 0.705× | 1.316× | 1.070× | 1.253× | 0.913× |
| circuit5M_dc | 1 | 1.023× | 0.980× | 1.003× | 0.645× | 0.936× | 0.959× |
| ASIC_100k | 1 | 0.666× | 0.631× | 0.983× | 1.097× | 0.994× | 0.773× |
| ASIC_320ks | 1 | 0.820× | 0.731× | 1.160× | 1.001× | 1.138× | 0.859× |
| rajat26 | 1 | 1.223× | 1.224× | 1.009× | 0.997× | 1.006× | 1.196× |
| rajat29 | 1 | 1.021× | 0.962× | 1.013× | 0.980× | 1.006× | 0.974× |
| Geomean (10) | | 1.068× | 1.033× | 1.068× | 0.985× | 1.053× | 1.042× |

## Ten circuits vs cktso, one trial

| Matrix | Pairs | setup | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| hcircuit | 1 | 5.578× | 5.118× | 1.171× | 1.261× | 1.188× | 3.154× |
| twotone | 1 | 3.729× | 5.239× | 18.047× | 3.313× | 16.245× | 10.332× |
| scircuit | 1 | 6.010× | 4.983× | 1.172× | 1.316× | 1.198× | 2.875× |
| transient | 1 | 3.893× | 3.554× | 1.318× | 1.305× | 1.317× | 2.349× |
| ASIC_680k | 1 | 2.446× | 2.338× | 2.529× | 0.754× | 2.072× | 2.237× |
| circuit5M_dc | 1 | 2.913× | 2.775× | 1.210× | 0.749× | 1.124× | 1.993× |
| ASIC_100k | 1 | 2.383× | 2.424× | 2.795× | 1.815× | 2.700× | 2.531× |
| ASIC_320ks | 1 | 1.622× | 1.440× | 1.682× | 0.970× | 1.584× | 1.486× |
| rajat26 | 1 | 1.684× | 1.697× | 0.931× | 0.955× | 0.936× | 1.599× |
| rajat29 | 1 | 4.829× | 2.800× | 1.300× | 1.062× | 1.252× | 2.379× |
| Geomean (10) | | 3.190× | 2.957× | 1.886× | 1.219× | 1.799× | 2.598× |

## Ten circuits vs klu, one trial

| Matrix | Pairs | setup | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| hcircuit | 1 | 0.323× | 0.567× | 1.080× | 1.217× | 1.106× | 0.837× |
| twotone | — | — | — | — | — | — | — |
| scircuit | 1 | 0.404× | 1.000× | 1.503× | 1.344× | 1.476× | 1.265× |
| transient | 1 | 0.256× | 0.734× | 3.291× | 1.713× | 3.132× | 2.025× |
| ASIC_680k | 1 | 0.078× | 0.562× | 8.851× | 0.689× | 6.752× | 2.907× |
| circuit5M_dc | 1 | 0.248× | 1.369× | 11.563× | 1.433× | 9.671× | 5.300× |
| ASIC_100k | 1 | 0.114× | 1.316× | 18.479× | 2.238× | 16.904× | 7.389× |
| ASIC_320ks | 1 | 0.110× | 0.996× | 19.166× | 1.755× | 16.777× | 5.950× |
| rajat26 | 1 | 0.118× | 0.168× | 1.202× | 1.275× | 1.217× | 0.303× |
| rajat29 | 1 | 0.365× | 0.337× | 1.449× | 1.133× | 1.385× | 0.623× |
| Geomean (9) | | 0.192× | 0.660× | 4.114× | 1.358× | 3.785× | 1.866× |

## Regression coverage, one changed matrix per case

- regression hyperlu 1T 51/51
- regression reference 1T 51/51
- dev reference 21/21, HyperLU 21/21, lost []
- heldout reference 15/15, HyperLU 15/15, lost []
- blind reference 15/15, HyperLU 15/15, lost []

## Extra first-solve check

- recheck hyperlu 1T 1/1
- recheck reference 1T 1/1

## ASIC_320ks independent retest vs 2ced57f

| Matrix | Pairs | setup | first | refactor | solve | updates | complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| ASIC_320ks | 7 | 1.006× | 0.983× | 1.194× | 1.004× | 1.164× | 1.041× |
| Geomean (1) | | 1.006× | 0.983× | 1.194× | 1.004× | 1.164× | 1.041× |
