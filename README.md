# HyperLU

HyperLU is a sparse direct LU solver for real and complex matrices. It supports
symbolic analysis, numeric factorization, refactorization, and triangular solves.

## Build

Run `make` to build the static and shared libraries and the C and C++ examples.
The public interface is in [include/hyperlu.h](include/hyperlu.h).
Run `make int64` for 64-bit indices or `make nofma` for the build without
the default AVX2 and FMA compiler flags.

## Benchmarks

Download the SuiteSparse inputs with `make -C benchmarks download`. Supply an
authorized CKTSO library and run the paired benchmark on the same machine.

```sh
CKTSO_LIB=/path/to/libcktso.so make -C benchmarks workflow-cktso WORKFLOW_REPEATS=3
```

The workflow records each run and reports geometric mean speedups separately for
Analyze, Factor1, Refactor1, Factor4, Refactor4, and Solve. Inspect numerical
residuals, failed cases, and pair counts with the speedups. Use identical matrix
inputs and thread settings, and report missing baseline results with any claim.
See [benchmark metrics](benchmarks/METRICS.md) for the measurement protocol.

## Attribution

The public interface files retain their original copyright notices.

HyperLU contributions are available under the [MIT License](LICENSE).
Third-party material retains its existing notices and terms.

## Four-baseline workflow

Install SuiteSparse development headers and libraries, then run
`make -C benchmarks workflow-all` for the dev, heldout, and blind splits.
Run `eval-dev`, `eval-heldout`, or `eval-blind` in the same directory to
select one split. KLU and UMFPACK run locally. NICSLU and CKTSO use the
included historical CSVs by default. Pass the following paths to measure
all four baselines locally.

```sh
make -C benchmarks workflow-all \
  NICSLU_INCLUDE=/path/to/nicslu/include \
  NICSLU_LIB=/path/to/libnicslu.so \
  CKTSO_LIB=/path/to/libcktso.so
```

Supply the external solvers and their licenses separately. Use the live
measurements for same-machine comparisons.
