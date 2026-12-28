# HyperLU Phase 1 工程设计

**目标**　用 C++20 实现可独立构建的串行稀疏直接求解器。支持实数、非对称 CSR，完成匹配、缩放、符号分析、固定主元分解及重分解、三角求解和精化。Phase 1 交付可验证的数值内核与同机评测协议。**CKTSO 是性能主基线**，PARDISO 用于后续衡量通用性，KLU 用于诊断与交叉校验。全面超越 CKTSO 是产品目标，Phase 1 验收报告实际快慢和覆盖率。

现有 C 工程保留为独立历史实现和迁移对照。它已有匹配、BTF、符号 LU 与多前沿路径。新核心先在单独的 CMake 目标中构建。已观察到复数 `mhd1280a` 在变化系数重分解时成功返回但残差超限，因此求解成功必须由原系统上的误差检查确认。[现有工作负载记录](experiments/workload-001/README.md)

## 1. 目录与依赖

```text
CMakeLists.txt
include/hyperlu/      公共 CSR 视图、分析选项、求解结果
src/core/            索引、溢出检查、Arena 和状态码
src/structure/       CSR 规范化、匹配与缩放、排序和提示验证
src/symbolic/        固定主元符号 LU、EGraph、保守 ETree
src/numeric/         串行上看式 LU、重分解、带交换的回退
src/solve/           前代、回代、原系统残差与迭代精化
src/backends/        MC64 和未来 BLAS 后端适配器
benchmarks/          Matrix Market 驱动、CKTSO 适配器、配对汇总
tests/               单元、端到端、故障注入、无分配检查
docs/                推导、实验记录与复现说明
```

- **构建**　`hyperlu_p1` 为新 C++20 库目标，CTest 驱动验证。第一阶段用内置标量内核。预留 `HYPERLU_BLAS=NONE|OPENBLAS|MKL`，Phase 1 默认 `NONE`，外部 BLAS 能力随 Phase 3 接入。OpenMP 或线程池随 Phase 2 接入数值执行。Phase 1 并行工作仅限 Analyze 的排序候选。
- **结构层 → 符号层 → 数值层**　结构层产出排列和缩放。符号层在该有向模式上生成精确的固定主元 L/U 结构。数值层读计划和系数，产出有效因子或带主元行号的失败。
- **求解层 → 数值层**　求解读因子，精化用原 CSR 计算残差，再调用同一个三角求解做修正。评测驱动只通过公开入口调用核心，CKTSO 适配器只属于评测目标。
- **发布路径**　MC64 通过独立适配器接入已获得授权的实现，构建时明确选定提供方并记录版本与许可。现有 C 匹配路径可作迁移对照，复用前核对算法语义和来源。具备 MC64 的配置才完成 Phase 1 正式验收。内置结构匹配可覆盖开发测试和诊断。
- **参考依据**　最大乘积匹配依据 Duff–Koster，稀疏行消元与可达集依据 Gilbert–Peierls，MD 排序依据 Amestoy–Davis–Duff，消元树依据 Liu。现有子树与主干的分工为 Phase 2 提供代码参考。Phase 1 的只读依赖元数据用于后续调度。[参考文献索引](../REFERENCES.md)

## 2. 接口和内存布局

以下 **C++20 头文件草图**描述数据形状与归属，具体实现以构建和测试为准。索引可在构建时选择 32/64 位，位置和字节运算先做溢出检查。Phase 1 MVP 使用 `double` 实数；复数作为独立扩展项评估。

```cpp
using Index = std::uint32_t;
using Offset = std::size_t;

struct CsrView {
    Index n;
    std::span<const Offset> row_ptr;     // n + 1
    std::span<const Index> col;
    std::span<const double> value;
};

struct PartitionHints {
    std::span<const Index> part_of_vertex; // 原始列坐标，空表示自动
};

struct Permutation {
    std::span<const Index> row_from_step;
    std::span<const Index> col_from_step;
    std::span<const Index> step_from_col;
    std::span<const double> row_scale;     // 原始行坐标
    std::span<const double> col_scale;     // 原始列坐标
};

struct RowPattern {
    std::span<const Offset> ptr;
    std::span<const Index> col;            // 消元坐标，有序
};

struct SymbolicPlan {
    Permutation permutation;
    RowPattern lower;                     // 隐含单位对角
    RowPattern upper;                     // 仅严格上三角
    RowPattern egraph_users;              // j → 直接读取 U[j] 的行
    std::span<const Index> etree_parent;   // 根使用哨兵
    std::span<const Offset> input_slot;    // 按消元行组织的原 CSR 数值位置
    std::span<const Index> input_col;      // 与 input_slot 对齐的消元列
};

struct FactorStorage {
    std::span<double> lower_value;        // 对齐 lower.col
    std::span<double> upper_value;        // 对齐 upper.col
    std::span<double> diagonal;           // 对角独立连续存储
};

struct Arena {
    // Analyze 或显式 reserve 配置容量。所有长寿命引用用偏移记录。
    std::unique_ptr<std::byte[], AlignedDeleter> bytes;
    Offset capacity;
    Offset used;
};

enum class Status {
    ok, invalid_input, structurally_singular, numerically_singular,
    pivot_unsafe, arena_exhausted, inaccurate, non_finite
};

struct SolveReport {
    Status status;
    double backward_error;
    Index failing_step;
    unsigned refinement_steps;
    bool used_pivoted_fallback;
};
```

- **输入与生命周期**　CSR 要求方阵、行指针单调、列号合法、值有限。Analyze 合并重复项并保留显式零的结构位置，记录原条目到规范条目的映射。Factorize 和 Refactorize 接收同一输入顺序的 values，规范化累加使用预分配缓冲区。改变结构必须重新 Analyze。匹配以数值非零的合法边为候选，报告找不到完整匹配及结构和数值零的区别。
- **Arena**　按对齐偏移放置排列、CSR 结构、EGraph、因子值、行工作区、RHS 和精化向量。各数值数组独立连续，基址按 64 字节对齐。Analyze 后锁定存储。重分解用预留的第二组因子值作暂存，逐行填充。成功后交换缓冲区并发布对应数值版本。失败后不允许将旧版本用于新矩阵，旧因子只能通过其原版本显式访问。
- **热路径**　单线程工作区包含长度 n 的 dense scatter、访问标记和临时索引。每行只清理计划中会访问的槽，清空发生在写入当前输入之前。Factorize、Refactorize、Solve、Refine 的数值循环均不分配且不走虚函数。回退容量耗尽返回状态，由外层显式扩大预留后重试。
- **Phase 3 接缝**　行模式与数值数组分离，Tier 1 每个行段可作为宽度 1 的块视图。后续布局规划器在 Analyze 时为宽块直接分配连续面板并映射行槽，增加 `first_step`、`width`、`leading_dimension`、行列索引区间与数值偏移描述。同一数值拥有者可派生行与面板视图。既有标量 CSR 快照只有在布局兼容时才能零拷贝生成宽块视图，GEMM 直接读取由规划器生成的面板。

## 3. 算法

### 3.1 匹配、缩放与有界排序

设 `r[k]`、`c[k]` 为第 k 步对应的原始行和列，构造

```text
B[k,j] = dr[r[k]] * A[r[k],c[j]] * dc[c[j]]
g[k]   = dr[r[k]] * b[r[k]]
x[c[j]] = dc[c[j]] * z[j]
```

先做 MC64 最大乘积匹配，以对数权重实现最大权匹配。将匹配两端绑定为排序顶点，再做有限轮数的行列平衡。可用 MC64 对偶缩放作初值，随后默认执行最多三轮 max-norm Ruiz 平衡。缩放因子必须为正且有限，乘法与范数做范围检查。匹配不能治愈奇异或病态矩阵，后续仍要检查主元、元素增长和后向误差。

在匹配后的无向并集图上构造 MD 与 ND 候选。轻量 MD 先建立完整候选上界，ND 在结构适用时并行生成，确定性平局优先 MD。排序估计只用于控制预算。对两者做有向符号分析时，按消元行累计已确认的结构更新次数和因子非零元，使用与最终排序评分一致的整数工作量。后续项非负，当下界已无法胜过上界且平局规则也无法获胜时停止候选。并行场景只发布已完成候选的上界，超时或预算耗尽的候选不发布部分计划。外部划分提示按原始列映射到匹配顶点，先验证长度及标签，再用作 ND 分区种子。提示能改变次序，不能删边或绕过依赖检查。

### 3.2 固定主元的符号与数值分解

对第 k 行，已完成的第 j 行提供 `U[j,*]`。散布当前输入后，按 j 递增应用所有 `j<k` 的贡献，因此数值内核只读取早先的 U 行。符号分析以当前行的输入列为种子，沿先前 U 行求可达集。保留结构上可能产生的填充，即使某次实际数值抵消变成零。小矩阵上与布尔消元参考程序逐行比对。对称并集 ETree 作为 Phase 2/4 的保守结构信息。局部恢复范围仍需用精确有向读写依赖验证。

```text
SYMBOLIC(B_pattern)
  for k in 0..n-1
    S = 输入第 k 行的列集合
    按递增顺序访问 S 中所有 j < k，包括新加入的 j
      S |= previously_built_U[j].strict_columns
    L[k] = sorted(j in S where j < k)
    U[k] = sorted(j in S where j > k)
    for j in L[k]
      EGraph.add(j, k)

NUMERIC(plan, ax, staging)
  for k in 0..n-1
    清零工作区的 L[k]、k 和 U[k] 对应槽
    scatter_scaled_input(k, ax, work)
    row_input_max = max_abs(该行缩放后的输入)
    for j in L[k]
      l = work[j] / staging.diagonal[j]
      staging.L[k,j] = l
      for c in U[j]
        work[c] -= l * staging.U[j,c]
    pivot = work[k]
    trailing_max = max_abs(work[k] and work[U[k]])
    if pivot、更新值或乘数非有限
      return non_finite(k)
    if pivot == 0 or abs(pivot) < max(safe_min, tau * trailing_max)
      return pivot_unsafe(k)
    if abs(pivot) < max(safe_min, relative_floor * row_input_max)
       or 已观察到的元素增长超过配置阈值
      return pivot_unsafe(k)
    staging.diagonal[k] = pivot
    copy work[U[k]] to staging.U[k]
  publish staging for current numeric version
```

`tau=10⁻³`、`relative_floor=64ε` 是初始可配置阈值，`safe_min` 用于避免危险倒数。行内比较是便宜的拒绝条件，不代表列部分主元检验。监测更新过程中的最大元素增长与非有限值，默认增长上限 `1/ε`。位于前向依赖上的某条更新如果触发坏值，立即停止。Phase 1 的 Fast LU 每次重算所有行，复用 L/U 槽和索引，后续才编译紧凑的更新地址序列。

### 3.3 数值回退、求解和精化

1. **坏主元回退**　废弃暂存的固定排列因子，使用相同列顺序，从头执行带行部分主元的通用稀疏 LU。Phase 1 可复用经过接口及许可审核的现有动态主元实现，作为预留空间内执行的独立后端。列 k 从活动行中选最大绝对值主元。若需要交换行，因子路径同时维护已形成的 L 与行排列，重新生成受影响的动态结构。采用行追加存储与预留工作区。超出 Arena 返回 `arena_exhausted`，由外层显式扩容重试，计入总耗时。回退因子的结构由回退后端持有。下一次更新重新尝试已分析的固定计划。Tail Restart、增量重分解和可并行任务属于后续阶段。
2. **三角求解**　按固定或回退因子的实际行排列构造 g，前代 L，逆序回代 U，再按列排列及缩放恢复 x。求解支持独立输出。内部 RHS 与结果缓冲区预留，以支持后续原地调用和多 RHS。
3. **精化与成功判据**　用原始未缩放的 A 和 b，以更高精度累加残差 $r=b-Ax$，计算

   $$
   \eta=\frac{\lVert r\rVert_\infty}
   {\lVert A\rVert_\infty\lVert x\rVert_\infty+\lVert b\rVert_\infty}.
   $$

   范数计算要避免中间溢出。分母和残差均为零时取 0，分母为零而残差非零时判失败。若 `η ≥ 10⁻¹²`，用已有因子求修正，最多三轮。若修正后出现非有限值或连续两轮改善不足一半，停止精化。固定因子精化失败时可执行一次全量主元回退，再做同样误差检查。任一正常成功返回都要求有限的 `η < 10⁻¹²`。病态或不可解输入允许明确返回失败，并记录最终误差、回退原因与耗时。

## 4. MVP 验证与交付门槛

| 测试组 | 输入 | 检查 |
|---|---|---|
| 手算与参考 | 0 阶、1 阶、三对角、非对称 3×3、有填充的 5×5 | 排列与逆排列、精确 L/U 模式、已知解、置换缩放后因子重构 |
| 匹配与缩放 | `[[0,2],[3,4]]`、扰动幅度不同的对角缩放系统、缺匹配图 | 消除可匹配的零对角、有限缩放、结构奇异分类 |
| 部分主元 | 给 `[[1,1],[1,2]]` 分析后把首个对角改为接近零、完全消去的奇异例 | 固定计划报警、完整回退、陈旧因子保护、回退失败状态 |
| 稀疏 EDA | SuiteSparse `add20`、`add32`、`memplus`、`rajat12`、`scircuit` | 验证超稀疏路径、符号填充、重复重分解 |
| 非对称工程 | `sherman3`、`lung2` | 检查有向依赖、解回写和数值变化 |
| 稠密前沿 | `bcsstk18`、`crystm02`、`wathen100`、`nasasrb` | 检查填充增长、规划容量与内存峰值，记录 Phase 3 面板候选 |
| 重分解回归 | 固定种子系数扰动、显式主元失效序列 | 每次分别检查误差。复数扩展时加入 `mhd1280a` 第四次更新回归 |
| 资源和异常 | 重复项、显式零、非法索引、NaN、容量不足、内存故障注入 | 确定状态码，验证无部分发布、热调用零动态分配 |

- **单元与集成**　CMake/CTest 默认运行小矩阵，不依赖外部求解器库。固定随机种子生成小稀疏矩阵，与独立稠密部分主元实现比对。验证 EGraph 边均从较早行指向较晚行，每个精确结构读都有对应边。排序早停与完全搜索使用同一评分和优先顺序，结果逐项相同。用地址与未定义行为检查器运行小矩阵，使用分配计数覆盖 Fast LU、回退的已预留路径及求解、精化。
- **数值验收**　所有受支持的非奇异 MVP 例首次与逐次更新均达到 `η < 10⁻¹²`。对历史脚本继续输出 `‖Ax−b‖₂/‖b‖₂`，保留其 `1e-8` 覆盖统计。两种误差独立记录。奇异例、无法满足误差门槛或容量不足的例子必须返回可复现的失败状态。
- **CKTSO 同机评测**　沿用运行时加载方式，经 `CKTSO_LIB` 指定已有库。记录版本、库摘要、配置、CPU、配额、绑定和输入摘要。Phase 1 主榜使用各一线程数值与三角求解，另记录 Analyze 的排序线程数。同机首先用相同线程预算比较，内部实际使用线程数可查时一并记录。历史 CSV 可供参考，主榜使用当前同机运行。CKTSO 库缺失、接口不支持或超时按明确状态保留。PARDISO 与 KLU 的对照另外发布。[现有 CKTSO 驱动](../benchmarks/bench_cktso.c)
- **整体性能主指标**　实测首次调用链 `Initialize + Analyze + Factorize + Solve`，然后实测首次加 10 次、100 次更新的累计耗时。固定 RHS 和每步系数序列，文件读入在计时外。回退、临时计划、精化和为达到成功门槛所必需的残差计算计入。完整工作负载逐次验证原系统误差。另报告预处理、首次分解、重分解、单 RHS Solve、回退比例、因子非零元、Arena 峰值和进程峰值 RSS。分阶段计时用于诊断，主指标直接测整条调用链。
- **统计与覆盖**　冻结 dev、heldout、blind 原清单并保留任何不支持的数据类型。实数 Phase 1 以固定清单中的实数子集验收，另单列全部矩阵中的复数覆盖缺口。每对在独立进程中交替执行，至少三轮，逐矩阵取时间比中位数，逐组取几何平均。保留失败、超时、回退和有效配对数。Phase 1 首先交付正确定义、完整覆盖信息和真实基线，后续综合超越以各目标场景的端到端加速、准确性和覆盖率共同验收。[现有工作负载定义](../benchmarks/METRICS.md)

**实现顺序**　先交付 CSR、Arena 与小矩阵参考。再接入 MC64、缩放和候选排序，验证符号计划。随后接通固定主元 LU、回退与精化。最后固定 SuiteSparse 清单并执行 CKTSO 同机评测。每项变更按现有维护规范归档原始数据、算法引用、验证结果与采纳理由。[维护规范](CONTRIBUTING.md)
