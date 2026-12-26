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
