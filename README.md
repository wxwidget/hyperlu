# HyperLU

[简体中文](README_zh.md) · [Public C API](include/hyperlu.h) · [Benchmark metrics](benchmarks/METRICS.md)

HyperLU solves sparse systems **Ax = b** with direct LU factorization. It supports real and complex matrices, including nonsymmetric systems from circuit simulation and scientific computing. The HyperLU core is open source under MIT and builds without SuiteSparse or a commercial solver. The source, benchmark drivers, and archived data are public so readers can inspect the algorithms and reproduce the comparison.

## Why HyperLU

- **Choose a factorization path from the matrix structure.** Ordering and block triangular decomposition expose independent work and reduce fill. Sparse updates suit irregular regions, while supernodal and multifrontal kernels group work into dense blocks when the structure permits.
- **Reuse work when only the values change.** Analyze the matrix pattern once. Refactor with the same pattern for each new set of values, or reuse the numerical factors directly when only the right-hand side changes.
- **Measure each stage separately.** Analysis, factorization, refactorization, and single-RHS solve have different costs. A solver that wins on factorization can still lose on analysis or solve.

See the [implementation references](REFERENCES.md#methods-in-the-source) for the corresponding algorithms and source files.

## Build and run your first example

On Linux, install a C and C++ compiler and GNU Make. For example, on Debian or Ubuntu install `build-essential`. The default build targets x86-64 with AVX2 and FMA.

```sh
git clone https://github.com/wxwidget/hyperlu.git
cd hyperlu
make -j4
./build/demo_real
```

The demo prints the solution to a six-variable system. See [its complete source](demo/demo_real.c) and [the complex example](demo/demo_complex.c). The build places the static and shared libraries in `build/`. Use `make int64` for the 64-bit index variant and compile callers with `-D__HYPERLU_INT64`. Use `make nofma` for the shared library built without the default AVX2/FMA compiler flags.

## Use the library

1. Call `HyperLU_Initialize` to create a solver handle.
2. Call `HyperLU_Analyze` with the matrix. For real CSR input, use `MATRIX_ROW_REAL`. The row pointer has `n + 1` entries, starts at zero, and ends at the number of stored entries. Column indices are zero-based.
3. Call `HyperLU_FactorizeMatrix`, then `HyperLU_Solve`. In the demo, passing a null output pointer overwrites the right-hand side with the solution. Check each API return code in application code.
4. Reuse the factors for more right-hand sides. For changed values with the same sparsity pattern, call `HyperLU_FactorizeMatrix` again. Reanalyze if the pattern changes. Release the handle with `HyperLU_Free`.

To compile the real example against the static library:

```sh
cc -Iinclude demo/demo_real.c build/libhyperlu.a -pthread -lm -o build/first_solve
./build/first_solve
```

## Compare solvers

| Baseline | Role in the workflow |
| --- | --- |
| NICSLU | Parallel sparse LU comparison for circuit matrices |
| CKTSO | Parallel sparse LU comparison and paired performance target |
| KLU | SuiteSparse single-threaded baseline designed for circuit simulation |
| UMFPACK | SuiteSparse single-threaded multifrontal baseline |
| Intel oneMKL PARDISO | Optional parallel sparse LU baseline using the external LP64 library |

Install Python 3, the SuiteSparse development package (`libsuitesparse-dev` on Debian/Ubuntu), and the BLAS development package (`libblas-dev`). Then run:

```sh
make -C benchmarks download
make -C benchmarks workflow-all
```

The workflow runs `dev`, `heldout`, and `blind`. Use `eval-dev`, `eval-heldout`, or `eval-blind` to select one split. KLU and UMFPACK run locally. NICSLU and CKTSO use saved CSVs by default. For same-machine comparisons, supply external libraries and their required licenses:

```sh
make -C benchmarks workflow-all \
  NICSLU_INCLUDE=/path/to/nicslu/include \
  NICSLU_LIB=/path/to/libnicslu.so \
  CKTSO_LIB=/path/to/libcktso.so
```

Run `CKTSO_LIB=/path/to/libcktso.so make -C benchmarks workflow-cktso WORKFLOW_REPEATS=3` for repeated paired CKTSO measurements. Report the relative residuals, valid pair counts, missing cases, and geometric mean speedup for each stage. For KLU and UMFPACK, the comparison uses their single-threaded timings as the reference for the corresponding four-thread HyperLU stages where a timing exists. A 2× speedup in all six stages is a project target. See the [measurement protocol](benchmarks/METRICS.md).

### Intel oneMKL PARDISO

Install the oneMKL C headers and threaded runtime. Run the same three splits
with PARDISO enabled:

```sh
make -C benchmarks workflow-all PARDISO=1 MKLROOT=/opt/intel/oneapi/mkl/latest
```

Set `MKL_LIB_DIR` if the runtime library lives outside `MKLROOT/lib`. Use a
threaded oneMKL runtime configuration for the four-thread comparison. Each
split writes `data/pardiso_<split>.csv` and includes PARDISO in the report.
Historical tables below predate this adapter. See the [PARDISO timing protocol](benchmarks/METRICS.md#intel-onemkl-pardiso).

### Recorded performance

The pre-migration verified run passed **51/51** HyperLU cases at a relative residual below `1e-8` (maximum `4.69e-12`). The CKTSO rows use **same-machine** timings. CKTSO results were unavailable for `mplate` and `poisson3Db`. The NICSLU, KLU and UMFPACK rows use **archived baseline timings** against that HyperLU run. Machine and build equivalence was not verified for those rows, so use them as historical comparisons.

| Split | Baseline | Valid cases | Analyze | F1 | R1 | F4 | R4 | Solve |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | CKTSO | 21/21 | 1.28× (21) | 1.87× (21) | 1.54× (21) | 1.83× (21) | 1.58× (21) | 1.57× (21) |
| dev | NICSLU | 21/21 | 1.76× (21) | 4.53× (21) | 3.81× (21) | 4.74× (21) | 2.42× (21) | 3.07× (21) |
| dev | KLU | 17/21 | 0.45× (17) | 10.29× (17) | 5.35× (17) | 13.08× (17) | 6.78× (17) | 3.48× (17) |
| dev | UMFPACK | 21/21 | 0.61× (21) | 20.24× (21) | — (0) | 26.62× (21) | — (0) | 17.96× (21) |
| heldout | CKTSO | 14/15 | 1.10× (14) | 2.08× (14) | 1.99× (14) | 1.94× (14) | 1.88× (14) | 1.87× (14) |
| heldout | NICSLU | 12/15 | 1.52× (12) | 4.40× (12) | 3.66× (12) | 3.57× (12) | 1.60× (12) | 3.02× (12) |
| heldout | KLU | 11/15 | 0.37× (11) | 12.61× (11) | 6.72× (11) | 13.43× (11) | 6.88× (11) | 4.04× (11) |
| heldout | UMFPACK | 12/15 | 0.45× (12) | 16.38× (12) | — (0) | 17.37× (12) | — (0) | 22.21× (12) |
| blind | CKTSO | 14/15 | 1.05× (14) | 1.85× (14) | 1.53× (14) | 1.76× (14) | 1.58× (14) | 1.49× (14) |
| blind | NICSLU | 13/15 | 2.12× (13) | 4.73× (13) | 3.87× (13) | 5.47× (13) | 6.24× (13) | 3.09× (13) |
| blind | KLU | 11/15 | 0.35× (11) | 9.03× (11) | 4.72× (11) | 10.12× (11) | 5.48× (11) | 3.53× (11) |
| blind | UMFPACK | 13/15 | 0.57× (13) | 23.58× (13) | — (0) | 27.78× (13) | — (0) | 20.33× (13) |
| All | CKTSO | 49/51 | 1.16× (49) | 1.92× (49) | 1.65× (49) | 1.84× (49) | 1.66× (49) | 1.63× (49) |
| All | NICSLU | 46/51 | 1.78× (46) | 4.55× (46) | 3.79× (46) | 4.58× (46) | 2.84× (46) | 3.06× (46) |
| All | KLU | 39/51 | 0.39× (39) | 10.50× (39) | 5.51× (39) | 12.26× (39) | 6.41× (39) | 3.64× (39) |
| All | UMFPACK | 46/51 | 0.55× (46) | 20.00× (46) | — (0) | 24.10× (46) | — (0) | 19.66× (46) |

Each cell is the geometric mean of baseline time divided by HyperLU time, followed by the valid timing count. A case must pass the residual check in both solvers and have finite positive timings for that stage. F1/R1 and F4/R4 are factorization/refactorization with one and four requested threads. For KLU and UMFPACK, F4 and R4 compare against their single-thread times when available. UMFPACK refactor timings are unavailable in this dataset.

Against CKTSO on the same machine, the largest aggregate gains were **1.92× in single-thread factorization** and **1.84× in four-thread factorization**. Analyze had the smallest gain at **1.16×**. These are matrix-level geometric means, so on matrices such as `qc2534`, CKTSO still led in factorization. The six-stage 2× target remains open. On `twotone`, HyperLU used 3.48 million factor entries versus 7.06 million for CKTSO, and single-thread factorization took 41.57 ms versus 492.79 ms. This example shows why the report tracks fill as well as time. [Raw per-matrix timings and residuals](benchmarks/results/validated-baseline-runs.csv) · [Summary](benchmarks/results/validated-baseline.json) · [Archived baselines](benchmarks/baselines/)

## Proposed release cadence

- **0.1.0** establishes the public API, documents build options, and publishes a reproducible benchmark baseline.
- **0.x minor releases** are planned every 4–6 weeks when changes pass review. Each release lists algorithm changes and publishes per-split results versus the previous tag.
- **Patch releases** ship as needed for correctness, build, or documentation fixes. Mark intentional API changes in the changelog. Reserve **1.0.0** for a stable API with documented compatibility.
- **Release candidates** use dev for tuning and freeze the candidate before heldout and blind verification. Publish commit, compiler flags, CPU, thread counts, solver versions, raw timings, residuals, and missing cases with the release. Investigate coverage losses and reproducible regressions before tagging.

## References and license

Cite HyperLU by repository URL and Git commit. The [references](REFERENCES.md) list the sparse LU and ordering literature, the matrix collection, and baseline projects.

HyperLU contributions are licensed under the [MIT License](LICENSE). Third-party material retains its existing notices and terms.
