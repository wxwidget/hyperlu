# Isothermal DFN · CKTSO / HyperLU

11 paired runs per grid, 24 steps per run. Both completed 2,376 steps and 7,238 Newton updates. Total includes setup. Warm excludes the first step. Kernel is a separate diagnostic.

| Cells per electrode | Radial nodes | Unknowns | CKTSO ms | HyperLU ms | Total | Warm | Kernel |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12 | 248 | 0.7935 | 0.0878 | 9.11× | 5.55× | 10.31× |
| 8 | 24 | 440 | 1.1519 | 0.0954 | 11.88× | 8.20× | 9.09× |
| 8 | 48 | 824 | 2.1928 | 0.1135 | 18.52× | 12.94× | 18.22× |
| 16 | 12 | 496 | 1.3845 | 0.1706 | 8.18× | 5.46× | 5.34× |
| 16 | 24 | 880 | 2.2677 | 0.1886 | 11.92× | 8.26× | 12.83× |
| 16 | 48 | 1648 | 4.2547 | 0.2733 | 15.45× | 11.09× | 26.17× |
| 32 | 12 | 992 | 2.9865 | 0.3436 | 8.64× | 5.68× | 18.31× |
| 32 | 24 | 1760 | 4.6696 | 0.3951 | 11.51× | 8.06× | 12.57× |
| 32 | 48 | 3296 | 8.4735 | 0.4820 | 17.71× | 13.15× | 18.56× |
| Geomean | | | | | 12.04× | 8.25× | 13.31× |

Maximum errors across steps

- `state_inf` 6.4393e-15
- `full_inf` 8.956e-11
- `balance` 1.4155e-15
- `projected_rel` 1.7732e-13
- `ck_rel` 2.139e-13
- `raw_defect_inf` 6.8397e-13
- `rhs_drift_inf` 6.8397e-13
- `raw_rel` 0.0020757
