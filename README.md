# HyperLU

[简体中文](README_zh.md) · [C API](include/hyperlu.h) · [Benchmark protocol](benchmarks/METRICS.md) · [Contribute](docs/CONTRIBUTING.md)

**Direct sparse LU for circuits and engineering simulations.** HyperLU solves real and complex systems Ax = b, including nonsymmetric matrices. The MIT-licensed C core builds on Linux without an external solver library.

**2.15× the speed of CKTSO for the first solve plus ten coefficient updates.** In a single same-host run across dev, heldout, and blind, HyperLU was faster in 45 of 49 valid pairs. Both solvers requested four numerical threads under a two-CPU quota. The full report includes the two excluded cases and links to the raw timings. [End-to-end results](#end-to-end-performance)

**Small changes over many solves.** With one changed coefficient per step, HyperLU ran **14.94×** as fast as CKTSO over the first solve and 100 updates. All six real multifrontal dev cases exceeded 10× in a single-thread trial. Both solvers completed 6/6. The separate 16-step run reached 7.97×. Set `cfg[24] = 1; cfg[25] = 64; cfg[26] = 1;` before Analyze to try [rank-one LU updates](docs/experiments/C10-012/README.md). This experimental mode is off by default. Check residuals. With 32 changes per step it fell back to replay and ran about 5% slower than the prior mode.

**Changing just a few coefficients?** Set `cfg[24] = 1` before Analyze to try [incremental LU](docs/experiments/C10-008/README.md) on serial real multifrontal problems. With one changed entry per step on six development matrices, the first solve plus 20 updates ran **2.161×** as fast as full HyperLU and **4.537×** as fast as CKTSO. With 32 scattered changes per step, the six-step speedup over full HyperLU was only 1.015×. This mode is off by default.

**32 scattered edits per step.** Set `cfg[24] = 1; cfg[25] = 64;` before Analyze to try [budgeted subtree caching](docs/experiments/C10-009/README.md). In a single-thread run on six dev matrices, first solve plus 24 updates was **1.157×** as fast as coarse incremental LU and **2.708×** as fast as CKTSO (6/6 solved by each). The first solve was slower than coarse LU in all six cases. Allow up to 64 MiB extra per plan and leave this off for bulk changes.

[Single-entry update study](docs/experiments/C10-010/README.md) · On six dev cases, one thread and a 64 MiB cache budget, the first solve plus 16 updates ran **4.893×** as fast as CKTSO in one trial (6/6 solved by both). Writing only changed snapshot entries improved paired refactor time by 1.099× against the previous version. End-to-end gains over that version varied across runs.

[New single-thread study](docs/experiments/C10-001/README.md) · On 48 complete pairs with CKTSO, experimental direct LU reached **2.158×** and solution-only prediction and correction reached **3.495×**. The three workflows completed 50/51, 51/51 and 48/51 cases for direct LU, prediction and CKTSO, respectively. The study uses one run per matrix with ten smooth coefficient updates and a fixed RHS. [Per-case results](docs/experiments/C10-001/results.md)
[Cold solve and changing values](docs/experiments/C10-003/README.md) · One thread, 21 development cases, strict LU and solution-only reuse.

[Strict refactorization study](docs/experiments/C10-006/README.md) · Fused AVX-512 writes improved isolated refactorization by 1.024× on six real multifrontal cases. The study also reports a 21-case comparison with CKTSO.

[Panel updates](docs/experiments/C10-007/README.md) · Deferring trailing updates and solving in column strips improved isolated refactorization by 1.029× over the preceding kernel on six real matrices.

[Follow-up experiments](docs/experiments/C10-002/README.md) · Two ordering candidates improved end-to-end time by a factor of 1.1495 on 21 development cases over three paired trials. Defaults remain unchanged.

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
