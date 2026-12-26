# HyperLU

[简体中文](README_zh.md) · [Public C API](include/hyperlu.h) · [Benchmark metrics](benchmarks/METRICS.md)

HyperLU solves sparse systems **Ax = b** with direct LU factorization. It supports real and complex matrices, including nonsymmetric systems from circuit simulation and scientific computing. The core library builds without SuiteSparse or a commercial solver.

## Why HyperLU

- **Choose a factorization path from the matrix structure.** Ordering and block triangular decomposition expose independent work and reduce fill. Sparse updates suit irregular regions, while supernodal and multifrontal kernels group work into dense blocks when the structure permits.
- **Reuse work when only the values change.** Analyze the matrix pattern once. Refactor with the same pattern for each new set of values, or reuse the numerical factors directly when only the right-hand side changes.
- **Measure each stage separately.** Analysis, factorization, refactorization, and single-RHS solve have different costs. A solver that wins on factorization can still lose on analysis or solve.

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

A historical same-machine run of the pre-migration implementation passed 51 HyperLU cases and had 49 valid CKTSO pairs. The geometric mean speedups were 1.16× Analyze, 1.92× Factor1, 1.65× Refactor1, 1.84× Factor4, 1.66× Refactor4, and 1.63× Solve. See the [recorded summary](benchmarks/results/validated-baseline.json).

## References and license

Cite HyperLU by repository URL and Git commit. The [references](REFERENCES.md) list the sparse LU and ordering literature, the matrix collection, and baseline projects.

HyperLU contributions are licensed under the [MIT License](LICENSE). Third-party material retains its existing notices and terms.
