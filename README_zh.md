# HyperLU

[English](README.md) · [C API](include/hyperlu.h) · [评测口径](benchmarks/METRICS.md) · [贡献指南](docs/CONTRIBUTING.md)

**HyperLU 是面向大规模电路仿真的开源稀疏 LU 求解器。** 适用于直流工作点、瞬态仿真，以及非零位置固定、系数反复变化的非对称方程组。支持实数和复数、CSR 和 CSC、32 位和 64 位索引。C 核心采用 MIT 许可，构建无需其他求解器。

**四个电路矩阵，单线程，每个求解器三轮，全部通过 4/4。** 采用[低度独立集降阶](docs/experiments/C10-020/README.md)与[消元顺序缩放缓存](docs/experiments/C10-019/README.md)后，首解加十次全量变系数更新，HyperLU 对 CKTSO 为 **3.413×**，与 KLU 基本持平（**0.999×**）。KLU 首解更快。[逐题结果](docs/experiments/C10-020/results.md)

| 对照 | 首解倍率 | 十次更新倍率 | 全程倍率 |
|---|---:|---:|---:|
| CKTSO | 4.770× | 1.184× | 3.413× |
| KLU | 0.542× | 1.711× | 0.999× |
| HyperLU d0dc06b（七轮配对） | 1.437× | 1.016× | 1.315× |

新排序让四题中的三题全程提速。transient 在试算后因成本过高恢复原排序，全程仅 0.922×。下方十题使用的版本和题集不同。

**历史评测 C10-018 · 十个真实电路矩阵，单线程，每题一轮。** 首解加十次全量变系数更新，HyperLU 在共同成功题上的全程倍率相对 CKTSO 为 **2.598×**，相对 KLU 为 **1.866×**。单看首解，KLU 总体领先。[实验设计与复现](docs/experiments/C10-018/README.md)

| 对照 | 成功题数 | 首解倍率 | 十次更新倍率 | 全程倍率 |
|---|---:|---:|---:|---:|
| HyperLU | 10/10 | 1.000× | 1.000× | 1.000× |
| CKTSO | 10/10 | 2.957× | 1.799× | 2.598× |
| KLU | 9/10 | 0.660× | 3.785× | 1.866× |

倍率为对照耗时除以 HyperLU 耗时的几何平均，超过 1 表示 HyperLU 更快。每次求解相对残差须低于 10⁻⁸。KLU 在 twotone 上未通过。[逐题数据及失败记录](docs/experiments/C10-018/results.md) · [上一版六题基准](docs/experiments/C10-017/README.md)

**为什么重复求解能受益。** 多前沿算法预先算好输入系数在局部稠密矩阵中的位置。小型单主元前沿直接写出更新块，扩展多前沿复用三角求解的遍历顺序，省去重分解时的递归调度。收益取决于矩阵结构和更新次数，建议分别测量首解与完整序列。

单线程工作流设置 `cfg[3] = ORDERING_BEST_SEQUENTIAL`。如果[排序筛选](docs/experiments/C10-017/README.md)增加了填充，可在分析前设 `cfg[27] = -1` 关闭。库默认仍选并行排序。

[自适应并行重分解](docs/experiments/C10-027/README.md) · rajat26 两核配额，请求两线程，对单线程 KLU 七轮配对重分解 1.641×。计入准备和首解，十次更新全程 0.879×，三十次更新全程 1.165×。[各线程预算对照](docs/experiments/C10-027/results.md)。

[rajat26 分块排序](docs/experiments/C10-026/README.md) · 两核配额下请求四线程，提前降阶对 392dccc 十一轮配对全程 1.104×。另三轮对单线程 KLU 全程 0.854×，对四线程 CKTSO 全程 2.893×。

[提前检测主元抵消](docs/experiments/C10-025/README.md) · rajat29 对 64deb6c 五轮配对，首解 1.371×，首次加十次变系数更新 1.163×。四个电路矩阵请求四线程，两核配额。对单线程 KLU，首解、十次更新、全程几何平均分别为 0.663×、1.729×、1.119×。KLU 赢得全部四题首解和两题全程。[阶段耗时与 CKTSO 对照](docs/experiments/C10-025/results.md)。

[并行首解审计](docs/experiments/C10-024/README.md) · 四题请求四线程，两核配额。根据叶节点数量决定是否先降阶，对 fa6eb05 三轮配对首解 1.267×，全程 1.173×。两轮外部对照中，对单线程 KLU 首解 0.633×，十次更新 1.750×，全程 1.090×。首解仍是主要差距。

[按工作量划分并行分支](docs/experiments/C10-023/README.md) · 两核配额、请求四线程，四题三轮对比 4b535ce，十次变系数更新 1.312×，含首解全程 1.115×。固定同一线程池，与强制双分支相比，两个适用电路全程 1.064×。

[并行重分解和三角求解](docs/experiments/C10-022/README.md) · 从实际因子中找到两段可独立计算的行。双线程对比 bebb1b2，rajat29 十次更新 2.059×，含首解全程 1.132×。四题全程几何平均 1.039×，首解单独看为 0.911×。

[并行排序实验](docs/experiments/C10-021/README.md) · 双线程先试两个排序，三题三轮全程几何平均 1.199×，十次更新单独看为 0.939×。四个电路上，加权依赖链和单看运算量选出的候选相同。

## 跑通第一个方程组

在 Linux 上安装 C/C++ 编译器和 GNU Make。Debian/Ubuntu 可安装 build-essential。默认构建面向支持 AVX2 和 FMA 的 x86-64。

```sh
git clone https://github.com/wxwidget/hyperlu.git
cd hyperlu
make -j4
./build/demo_real
```

预期输出为 **x = [1, 2, 3]**。示例求解下列三元方程组，并检查每次 API 调用的返回值。[可运行的 C 示例](demo/demo_real.c)

```text
4x₀ +  x₁       =  6
2x₀ + 5x₁ + x₂ = 15
       x₁ + 3x₂ = 11
```

稀疏格式只存显式提供的元素。**CSR** 按行组织，第 i 行使用从 row_ptr[i] 到 row_ptr[i+1] 之前的一段，每个位置存零基列编号和数值。**CSC** 改为按列组织。HyperLU 支持两种格式，复数以实部、虚部交错存储。[C API 入门](docs/api-guide.md)

| 发生什么变化 | 如何调用 |
| --- | --- |
| 首个矩阵或非零结构变化 | 首次 Initialize，随后 Analyze → FactorizeMatrix → Solve |
| 已存位置不变，系数变化 | FactorizeMatrix → Solve，或显式使用 ReFactorize |
| 只变右端项 | 直接调用 Solve，复用已有因子 |

检查每一步的返回值。有精度要求时，进一步用原矩阵验算残差，尤其是更新系数后的重分解。完成后调用 HyperLU_Free。[已知重分解回归用例](docs/experiments/workload-001/README.md)

应用可以链接 build/libhyperlu.a、pthread 和 libm。使用 `make BUILD=build/portable OPT_FMA= all` 构建无 AVX2/FMA 编译要求的 Linux 版本。需要 64 位索引时运行 `make int64`，调用方也用 `-D__HYPERLU_INT64` 编译。

## 系统架构与算法

```mermaid
flowchart LR
    A["CSR / CSC 矩阵"] --> B["1. 匹配、缩放与分块"]
    B --> C["2. 降阶和复用块结构"]
    C --> D["3. 选择消元顺序"]
    D --> E["4. 构造因子结构和依赖"]
    E --> F["5. 数值分解或重分解，再回代"]
    F --> G["解向量"]
```

| 层次 | 算法与作用 |
| --- | --- |
| 结构发现 | 加权对角匹配与缩放准备主元，强连通分量识别块三角结构。[匹配与 BTF](hyperlu_discover.c) |
| 图降阶 | 小块直接处理，局部稀疏图完全相同的块可以共享排序。[块降阶](hyperlu_reduce.c) |
| 自适应排序 | 近似最小度和嵌套剖分根据填充、运算量选择顺序，适用的小图串行候选用下界停止搜索。[排序策略](hyperlu_analyze.c) |
| 符号计划 | 构造 L/U 结构、依赖和层级，可直接使用获胜整图排序的消元树。[符号分析](hyperlu_symbolic.c) |
| 数值执行 | 不规则区采用稀疏行更新，有足够稠密度时采用超节点或多前沿内核。多前沿执行按子树与汇聚区组织计算。[实数分解](hyperlu_factor_real.c) · [多前沿子树](hyperlu_mf_real.c) |

填充是指原来为零的位置在 L/U 中新增条目。排序可以减少填充和计算量，尤其影响首次分解和反复求解。对稠密前沿，少量额外填充可能换来更规则的计算。[算法引用](REFERENCES.md) · [五层架构实验](docs/experiments/H1-004/README.md) · [Phase 1 路线设计](docs/phase-1-design.md)

[端到端性能探索路线](docs/performance-roadmap.md)列出对标 CKTSO 的实验、里程碑与采纳条件。 [Luna 任务卡](docs/luna-tasks.md)将研究计划拆成可单独验证的实验。运行 `python3 docs/luna.py A01` 即可从已归档的数据开始。

[单线程变系数实验](docs/experiments/H1-007/README.md)在固定右端项、小幅连续变化下，用历史解预测与旧 LU 修正，50 个有效配对的端到端几何平均为旧版的 2.039×。候选通过 51/51，旧版 50/51。该实验只返回解。要求每步生成新因子的直接法在 dev 为 1.270×。两个实验均默认关闭。

## 质量验证与 API 文档

| 命令 | 覆盖内容 |
| --- | --- |
| `make check` | 实数 CSR/CSC、复数、边界错误、变系数重分解、重新分析、失败恢复和评测记账 |
| `make check-int64` | 64 位索引的数值单元与回归测试 |
| `make test` | 标准检查与现有示例 |
| `make docs` | 生成 Doxygen HTML API 文档，入口为 build/api-docs/html/index.html |

测试只需编译器、GNU Make 和 Python 3。HTML 文档另需 Doxygen。CI 定义了通用构建、AVX2/FMA、64 位索引和 sanitizer 检查，并归档生成的 API 文档。[CI workflow](.github/workflows/ci.yml) · [本科生学习手册](docs/README.md)

## 求解器对比

### 大规模电路对标

准备 SuiteSparse 开发包和已授权的 CKTSO 库，在仓库根目录运行。首次自动下载六个矩阵，默认单线程、三轮，结果写到 build/circuits。KLU 始终单线程。无需基线库即可构建和使用 HyperLU。

```sh
make -C benchmarks workflow-circuits CKTSO_LIB=/path/to/libcktso.so WORKFLOW_OUT=../build/circuits
```

[评测口径与参数](benchmarks/METRICS.md#大规模电路工作流) · [单点变化](docs/experiments/C10-013/README.md) · [秩一更新](docs/experiments/C10-012/README.md)

### 其他基准与历史结果

| 对照 | 评测用途 |
| --- | --- |
| NICSLU | 电路矩阵上的并行稀疏 LU 对照 |
| CKTSO | 并行稀疏 LU 对照，也是配对测试的性能目标 |
| KLU | SuiteSparse 中面向电路仿真的单线程对照 |
| UMFPACK | SuiteSparse 中的单线程多波前对照 |
| Intel oneMKL PARDISO | 使用外部 LP64 库的可选并行稀疏 LU 对照 |

安装 Python 3、SuiteSparse 和 BLAS 开发包。Debian 或 Ubuntu 上对应的库包为 `libsuitesparse-dev` 和 `libblas-dev`。

```sh
make -C benchmarks download
make -C benchmarks workflow-all
```

完整流程跑 `dev`、`heldout`、`blind` 三组。用 `eval-dev`、`eval-heldout` 或 `eval-blind` 可单独跑一组。KLU 和 UMFPACK 本地运行，NICSLU 和 CKTSO 默认使用历史 CSV。同机对照应提供外部库和所需许可：

```sh
make -C benchmarks workflow-all \
  NICSLU_INCLUDE=/path/to/nicslu/include \
  NICSLU_LIB=/path/to/libnicslu.so \
  CKTSO_LIB=/path/to/libcktso.so
```

重复测量 CKTSO 可运行 `CKTSO_LIB=/path/to/libcktso.so make -C benchmarks workflow-cktso WORKFLOW_REPEATS=3`。报告应包含相对残差、有效配对数、缺失样本及各阶段加速比的几何平均。对于 KLU 和 UMFPACK，有对应阶段数据时用其单线程耗时作为 HyperLU 四线程阶段的参考。六个阶段各达到 2× 是项目目标。详见[测量协议](benchmarks/METRICS.md)。

### Intel oneMKL PARDISO

安装 oneMKL 的 C 头文件和多线程运行库后，用以下命令在同样的三组矩阵上加入 PARDISO：

```sh
make -C benchmarks workflow-all PARDISO=1 MKLROOT=/opt/intel/oneapi/mkl/latest
```

如果运行库位于 `MKLROOT/lib` 之外，请设置 `MKL_LIB_DIR`。四线程对比需要使用多线程 oneMKL 运行库。每组会生成 `data/pardiso_<split>.csv` 并将 PARDISO 纳入汇总。[PARDISO 计时口径](benchmarks/METRICS.md#intel-onemkl-pardiso)

需要评估完整求解效率时，使用[工作负载评测](benchmarks/METRICS.md#完整求解工作负载)测量首次求解与十次数值更新的累计耗时。

使用[标准工作负载入口](benchmarks/METRICS.md#标准工作负载评测)可以一次生成 1、2、4 线程的成功率和配对耗时，并评估固定结构下的重复数值更新。

### 端到端性能

HyperLU 首次求解为 CKTSO 的 **1.95×**，首次加十次数值更新为 **2.15×**，在 49 个有效完整配对中赢下 45 个。双方请求四个数值线程，容器配额两核。首次计入初始化、Analyze、线程准备、Factorize 和 Solve。十次更新改变系数并保持结构，每步执行重分解与回代。使用相对残差小于 1e-8 验收。

| 数据组 | 首次求解 | 十次更新 | 首次加十次更新 | 完整配对 |
| --- | ---: | ---: | ---: | ---: |
| dev | 1.73× | 1.99× | 1.91× | 21/21 |
| test (heldout) | 2.46× | 2.86× | 2.75× | 15/15 |
| blind | 1.83× | 1.78× | 1.95× | 13/15 |
| 合计 | 1.95× | 2.16× | 2.15× | 49/51 |

以上为同机单轮几何平均。阶段对比的超时上限与本表不同。CKTSO 在 poisson3Db 上超时。mhd1280a 在双方首次求解均通过，第四次更新后残差均超限。 [Workload data and protocol](docs/experiments/workload-cktso-001/README.md)

### 多求解器分阶段对比

倍率为对照时间除以 HyperLU 时间，括号内为各阶段有效配对数。KLU、UMFPACK 的 F4/R4 使用对照的单线程数值时间。NICSLU 202110 使用官网授权，在后续批次与同一 HyperLU 构建逐矩阵配对。

| 求解器 | 来源 | Analyze | F1 | R1 | F4 | R4 | Solve |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CKTSO | 同机 | 1.20× (49) | 2.03× (49) | 1.76× (49) | 1.91× (49) | 1.66× (49) | 1.72× (49) |
| KLU | 同机 | 0.19× (42) | 5.35× (42) | 3.20× (42) | 6.18× (42) | 3.69× (42) | 2.02× (42) |
| UMFPACK | 同机 | 0.31× (50) | 9.23× (50) | — | 11.00× (50) | — | 8.60× (50) |
| PARDISO | 同机 | 1.09× (50) | 2.98× (50) | — | 3.58× (50) | — | 3.33× (50) |
| NICSLU 202110 | 同机配对 | 0.99× (48) | 2.37× (48) | 2.02× (48) | 3.57× (48) | 1.90× (48) | 1.86× (48) |

[分组结果、计时协议与复算](docs/experiments/solver-comparison/README.md)

### 性能收益从哪里来

- **降低填充。** 在 twotone，HyperLU 与 CKTSO 分别存储约 348 万和 706 万个因子非零元，估算分解运算量分别为 7.78 亿和 30.01 亿。HyperLU 对该结构使用有向排序和 Schur 路径。[逐矩阵实测](docs/experiments/solver-comparison/runs.csv)
- **复用分析。** 相同的 BTF 子块共享排序。五层架构组合优化使 crystm02 的 Analyze 在独立七轮复测中达到 1.66×，51 个矩阵总体为 1.067×，填充和结构摘要一致。基线为上一版 HyperLU。[结构复用实验](docs/experiments/H1-004/README.md)
- **按结构选数值内核。** 复数包络实验中，两个 conf5 的 F1、R1 分别约为 1.53×、1.51×，多约 5% 的因子条目换来更规则的稠密前沿更新。[独立配对](docs/experiments/solver-comparison/complex-envelope-pairs.csv)

启动成本仍是短工作负载的瓶颈，尤其是对 KLU 和 UMFPACK。最终以完整调用链实测衡量收益。

## 版本发布计划

- **0.1.0** 建立公开 API、构建说明和可复现的性能基线。
- **0.x 次版本**计划在改动通过评审时每 4–6 周发布。每次记录算法改动，逐评测集与上一个标签做对比。
- **补丁版本**按需发布，处理正确性、构建和文档问题。API 变更写入更新日志。**1.0.0** 用于公开 API 稳定、兼容规则明确后的版本。
- **发布候选**在 dev 调优，冻结后运行 heldout 和 blind。发布时随附提交号、编译选项、CPU、线程数、对照求解器版本、原始耗时、残差和缺失用例。打标签前排查覆盖率下降与可复现的性能回退。

## 引用与许可

引用 HyperLU 时请注明仓库地址和 Git 提交号。[参考文献](REFERENCES.md)包括稀疏 LU、排序、矩阵集和对照求解器。

HyperLU 自有贡献采用 [MIT 许可](LICENSE)。第三方材料保留原有声明和条款。
