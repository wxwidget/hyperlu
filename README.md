# HyperLU

[简体中文](README_zh.md) · [C API](include/hyperlu.h) · [Benchmark protocol](benchmarks/METRICS.md) · [Contribute](docs/CONTRIBUTING.md)

**HyperLU is an open-source sparse LU solver for large circuit simulations.** Use it for DC operating points, transient analysis and nonsymmetric systems whose coefficients change at fixed sparsity. It accepts real and complex CSR or CSC matrices with 32-bit or 64-bit indices. The MIT-licensed C core builds without external solver libraries.

**Four circuit matrices, one thread, three trials per solver.** All three solvers passed 4/4. With [independent-set ordering](docs/experiments/C10-020/README.md) and [pivot-ordered scaling](docs/experiments/C10-019/README.md), HyperLU was **3.413×** as fast as CKTSO and tied KLU (**0.999×**) for a first solve plus ten full coefficient changes. KLU led on the first solve. [Per-matrix results](docs/experiments/C10-020/results.md)

| Baseline | First solve | Ten updates | Complete |
|---|---:|---:|---:|
| CKTSO | 4.770× | 1.184× | 3.413× |
| KLU | 0.542× | 1.711× | 0.999× |
| HyperLU d0dc06b (seven paired trials) | 1.437× | 1.016× | 1.315× |

The ordering change improved three of four sequences. On transient, the cost check rejected the reduced order after the extra work, giving 0.922×. The earlier ten-case experiment below used a different version and suite.

**Earlier C10-018 benchmark · Ten real circuit matrices, one thread, one trial each.** For a first solve and ten full coefficient updates, HyperLU ran **2.598×** as fast as CKTSO and **1.866×** as fast as KLU on common successes. KLU led on first-solve time overall. [Experiment and reproduction](docs/experiments/C10-018/README.md)

| Baseline | Solved | First solve | Ten updates | Complete |
|---|---:|---:|---:|---:|
| HyperLU | 10/10 | 1.000× | 1.000× | 1.000× |
| CKTSO | 10/10 | 2.957× | 1.799× | 2.598× |
| KLU | 9/10 | 0.660× | 3.785× | 1.866× |

Ratios are geometric means of baseline time divided by HyperLU time. Values above 1 favor HyperLU. Every solve must have relative residual below 10⁻⁸. KLU missed this threshold on twotone. [Case timings and failures](docs/experiments/C10-018/results.md) · [Previous six-case benchmark](docs/experiments/C10-017/README.md)

**Why repeated solves benefit.** The solver precomputes where each input coefficient lands in a dense front. Small single-pivot fronts write the updated block directly to its destination. The extended multifrontal engine reuses the triangular solve traversal to avoid recursive scheduling during refactorization. This benefits specific matrix structures. Measure your own first solve and sequence length.

The benchmark selects `cfg[3] = ORDERING_BEST_SEQUENTIAL`. Set `cfg[27] = -1` before analysis to disable the [ordering screen](docs/experiments/C10-017/README.md) if it increases fill. The library default remains parallel ordering.

[Adaptive parallel refactorization](docs/experiments/C10-027/README.md) · On rajat26 with two threads requested, HyperLU reached 1.641× KLU for refactorization. Including setup and the first solve, it reached 0.879× after ten updates and 1.165× after thirty. Seven paired trials against single-thread KLU under a two-CPU quota. [All thread budgets](docs/experiments/C10-027/results.md).

[Block ordering on rajat26](docs/experiments/C10-026/README.md) · With four threads requested under a two-CPU quota, earlier graph reduction reached 1.104× overall against 392dccc in 11 paired trials. Three separate trials gave 0.854× overall against single-thread KLU and 2.893× against four-thread CKTSO.

[Early pivot screening](docs/experiments/C10-025/README.md) · On rajat29, five paired trials against 64deb6c gave 1.371× for the first solve and 1.163× for the first solve plus ten coefficient updates. Across four circuits, HyperLU requested four threads under a two-CPU quota. Against single-thread KLU the geometric means were 0.663× for the first solve, 1.729× for updates and 1.119× overall. KLU won all four first solves and two full sequences. [Timings and CKTSO comparison](docs/experiments/C10-025/results.md).

[Parallel first-solve audit](docs/experiments/C10-024/README.md) · On four circuits with four threads requested and a two-CPU quota, a leaf-based ordering screen reached 1.267× for the first solve and 1.173× overall versus fa6eb05 in three paired trials. Against single-thread KLU, the two external trials gave 0.633× for the first solve, 1.750× for ten updates and 1.090× overall. The first solve remains the main gap.

[Work-balanced branches](docs/experiments/C10-023/README.md) · With four threads requested on a two-CPU quota, HyperLU ran ten coefficient updates 1.312× faster than 4b535ce across four circuits. Including the first solve gives 1.115×. Compared with fixed two-branch scheduling in the same pool, the two eligible circuits gained 1.064× overall.

[Parallel refactorization and triangular solve](docs/experiments/C10-022/README.md) · Two independent ranges of the LU factors can share a small trailing block. On rajat29, ten updates ran 2.059× faster than bebb1b2 with two threads. Including the first solve gives 1.132× on rajat29 and 1.039× across four circuits. The first solve alone fell to 0.911× across those circuits.

[Parallel ordering experiment](docs/experiments/C10-021/README.md) · Testing two orderings first shortened the full sequence on three circuits by a geometric mean factor of 1.199× at two threads. The ten updates alone ran at 0.939×. The weighted critical path selected the same candidates as arithmetic cost on all four circuits tested.

## Get your first solution

Install a C and C++ compiler and GNU Make (on Debian/Ubuntu, install build-essential). The default build requires x86-64 with AVX2 and FMA.

```sh
git clone https://github.com/wxwidget/hyperlu.git
cd hyperlu
make -j4
./build/demo_real
```

Expected output is **x = [1, 2, 3]**. The example solves the three equations below and checks each API call. [Runnable C example](demo/demo_real.c)

```text
4x₀ +  x₁       =  6
2x₀ + 5x₁ + x₂ = 15
       x₁ + 3x₂ = 11
```

Sparse formats store only the matrix entries you supply. With **CSR**, row i occupies the half-open range [row_ptr[i], row_ptr[i+1]). Each position has a zero-based column index and a value. **CSC** groups entries by column instead. HyperLU accepts both formats. Complex entries are consecutive real and imaginary doubles. [API usage guide](docs/api-guide.md)

| What changes? | What to call |
| --- | --- |
| First matrix or a different sparsity pattern | Initialize once, then Analyze → FactorizeMatrix → Solve |
| Values change at the same stored positions | FactorizeMatrix → Solve, or explicitly select ReFactorize |
| Only the right-hand side changes | Solve using the existing factors |

Check each return code and validate the residual when accuracy matters. In particular, a successful refactorization call does not by itself establish that the updated solution meets a residual target. Release the handle with HyperLU_Free. [Known reuse regression](docs/experiments/workload-001/README.md)

To use the static library from another program, link with build/libhyperlu.a, pthread and libm. Use `make BUILD=build/portable OPT_FMA= all` for a portable Linux build, and `make int64` with `-D__HYPERLU_INT64` on the caller for 64-bit indices.

## How HyperLU works

```mermaid
flowchart LR
    A["CSR / CSC matrix"] --> B["1. Match, scale, find blocks"]
    B --> C["2. Reduce and reuse block structure"]
    C --> D["3. Select an elimination order"]
    D --> E["4. Build factor pattern and dependencies"]
    E --> F["5. Factor or refactor, then solve"]
    F --> G["Solution"]
```

| Stage | Algorithm and purpose |
| --- | --- |
| Discover structure | Weighted diagonal matching and scaling prepare the matrix. Strongly connected components expose block-triangular structure. [Matching and BTF](hyperlu_discover.c) |
| Reduce work | Small components bypass general ordering. Identical local sparsity graphs can reuse an ordering within the current analysis. [Block reduction](hyperlu_reduce.c) |
| Choose an order | Approximate minimum-degree and nested-dissection candidates reduce predicted fill and work. An exact bound can stop eligible small serial searches. [Ordering policy](hyperlu_analyze.c) |
| Plan the factors | Symbolic LU builds the factor pattern and dependencies. The winning whole-graph elimination tree can be reused for level construction. [Symbolic plan](hyperlu_symbolic.c) |
| Execute numerically | Sparse row, supernode, and multifrontal paths handle different structures. Multifrontal execution groups subtrees and processes large separators. [Real factorization](hyperlu_factor_real.c) · [Subtrees and fronts](hyperlu_mf_real.c) |

Fill-in means new entries created in L and U. It adds arithmetic and memory traffic. An ordering that reduces fill can help both first factorization and repeated solves. Dense fronts can also make additional entries worthwhile if they allow more regular updates. [Algorithm citations](REFERENCES.md) · [Five-layer measurements](docs/experiments/H1-004/README.md) · [Phase 1 design roadmap](docs/phase-1-design.md)

[Performance exploration roadmap](docs/performance-roadmap.md) defines the end-to-end milestones and adoption criteria against CKTSO. [Luna task cards (Chinese)](docs/luna-tasks.md) break the plan into individual experiments. Run `python3 docs/luna.py A01` to start with archived data.

[Single-thread update experiment](docs/experiments/H1-007/README.md) measured a 2.039× geometric mean speedup over the previous HyperLU on 50 valid pairs for small, smooth changes and a fixed RHS. The solution-only candidate passed 51/51 versus 50/51. Direct LU with fresh factors measured 1.270× on dev. Both experiments are opt-in.

## Quality and API documentation

| Command | Coverage |
| --- | --- |
| `make check` | Real CSR/CSC and complex solves, API errors, changed-value refactorization, reanalysis, recovery, and benchmark accounting |
| `make check-int64` | Numerical unit and regression tests with 64-bit indices |
| `make test` | The standard checks plus existing demonstrations |
| `make docs` | Doxygen HTML API reference at build/api-docs/html/index.html |

The checks need GNU Make, a compiler and Python 3. Generating HTML also needs Doxygen. CI defines portable, AVX2/FMA, 64-bit-index and sanitizer jobs, and uploads generated API documentation. [CI workflow](.github/workflows/ci.yml) · [Worked examples and experiment guide](docs/README.md)

## Compare solvers

### Large circuit workflow

Install the SuiteSparse development package and supply a licensed CKTSO shared library. Run from the repository root. The workflow downloads six matrices, runs three single-thread trials and writes results to build/circuits. KLU always uses one thread. HyperLU itself requires neither baseline.

```sh
make -C benchmarks workflow-circuits CKTSO_LIB=/path/to/libcktso.so WORKFLOW_OUT=../build/circuits
```

[Protocol and flags](benchmarks/METRICS.md#大规模电路工作流) · [Single-entry changes](docs/experiments/C10-013/README.md) · [Rank-one updates](docs/experiments/C10-012/README.md)

### Other benchmarks and previous results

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
See the [PARDISO timing protocol](benchmarks/METRICS.md#intel-onemkl-pardiso).

Measure the complete time to the first solution and the cost of ten coefficient changes with the [workload benchmark](benchmarks/METRICS.md#完整求解工作负载).

Use the [standard workload workflow](benchmarks/METRICS.md#标准工作负载评测) to report success rates and paired timings at 1, 2, and 4 requested threads, including repeated solves with changed coefficients.

### End-to-end performance

HyperLU is **1.95×** as fast as CKTSO for the first solution and **2.15×** for that solution plus ten coefficient updates. It wins 45 of 49 valid complete pairs. Both solvers request four numerical threads under a two-CPU quota. First solution includes initialization, Analyze, thread setup, Factorize and Solve. Each update changes values at fixed sparsity and runs refactorization and solve. Every solve must have relative residual below 1e-8.

| Split | First solution | Ten updates | First plus ten updates | Complete pairs |
| --- | ---: | ---: | ---: | ---: |
| dev | 1.73× | 1.99× | 1.91× | 21/21 |
| test (heldout) | 2.46× | 2.86× | 2.75× | 15/15 |
| blind | 1.83× | 1.78× | 1.95× | 13/15 |
| All | 1.95× | 2.16× | 2.15× | 49/51 |

These are same-host, single-round geometric means. CKTSO timed out on poisson3Db. Both passed the first solve on mhd1280a and exceeded the residual threshold on the fourth update. [Workload data and protocol](docs/experiments/workload-cktso-001/README.md)

### Solver comparison by stage

Ratios are baseline time divided by HyperLU time, with valid timing pairs in parentheses. KLU and UMFPACK use single-thread numeric times as the baseline for F4/R4. NICSLU 202110 uses the official license and was paired with the same HyperLU build in a follow-up run.

| Baseline | Source | Analyze | F1 | R1 | F4 | R4 | Solve |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CKTSO | Same host | 1.20× (49) | 2.03× (49) | 1.76× (49) | 1.91× (49) | 1.66× (49) | 1.72× (49) |
| KLU | Same host | 0.19× (42) | 5.35× (42) | 3.20× (42) | 6.18× (42) | 3.69× (42) | 2.02× (42) |
| UMFPACK | Same host | 0.31× (50) | 9.23× (50) | — | 11.00× (50) | — | 8.60× (50) |
| PARDISO | Same host | 1.09× (50) | 2.98× (50) | — | 3.58× (50) | — | 3.33× (50) |
| NICSLU 202110 | Same-host pair | 0.99× (48) | 2.37× (48) | 2.02× (48) | 3.57× (48) | 1.90× (48) | 1.86× (48) |

[Per-split results, protocol, and reproduction](docs/experiments/solver-comparison/README.md)

### Where the gains come from

- **Less fill.** On twotone, HyperLU and CKTSO store 3.48 million and 7.06 million factor entries, respectively. Estimated factorization work is 778 million versus 3.00 billion operations. HyperLU uses directed ordering and a Schur path on this pattern. [Per-matrix data](docs/experiments/solver-comparison/runs.csv)
- **Reuse in analysis.** Identical BTF blocks share an ordering. The combined analysis changes sped up crystm02 by 1.66× in a seven-trial confirmation and Analyze by 1.067× across 51 matrices, with matching fill and structural fingerprints. The baseline is the previous HyperLU build. [Analysis experiment](docs/experiments/H1-004/README.md)
- **Kernels selected by structure.** In isolated experiments on two complex conf5 matrices, the envelope path improved F1 and R1 by about 1.53× and 1.51×. It uses about 5% more factor entries to obtain more regular dense front updates. [Paired measurements](docs/experiments/solver-comparison/complex-envelope-pairs.csv)

Analysis remains a cost for short workloads, especially against KLU and UMFPACK. Complete workload timings measure the combined effect.

## Proposed release cadence

- **0.1.0** establishes the public API, documents build options, and publishes a reproducible benchmark baseline.
- **0.x minor releases** are planned every 4–6 weeks when changes pass review. Each release lists algorithm changes and publishes per-split results versus the previous tag.
- **Patch releases** ship as needed for correctness, build, or documentation fixes. Mark intentional API changes in the changelog. Reserve **1.0.0** for a stable API with documented compatibility.
- **Release candidates** use dev for tuning and freeze the candidate before heldout and blind verification. Publish commit, compiler flags, CPU, thread counts, solver versions, raw timings, residuals, and missing cases with the release. Investigate coverage losses and reproducible regressions before tagging.

## References and license

Cite HyperLU by repository URL and Git commit. The [references](REFERENCES.md) list the sparse LU and ordering literature, the matrix collection, and baseline projects.

HyperLU contributions are licensed under the [MIT License](LICENSE). Third-party material retains its existing notices and terms.
