# HyperLU 评测指标形式化定义（Metrics Specification）

本文件对 [`hyperlu/benchmarks/`](.) 中所有基准测试程序（`bench_hyperlu.c`、`bench_suitesparse.c`、`bench_cktso.c`）与汇总脚本（`eval_compare.py`）输出的指标、采样规则、精度判定与加速比公式作形式化定义。

---

## 1. 计时与采样协议

- **时钟源**：统一使用 POSIX `CLOCK_MONOTONIC` 单调墙钟（[`mm_loader.h`](mm_loader.h) 中的 `ss_now_sec()`），时间单位均为 **毫秒（`ms`）**。
- **统计量**：对每个阶段重复执行多次，取**最小耗时**（抑制操作系统调度抖动与缓存冷启动噪声）。
- **重复次数**（[`bench_hyperlu.c`](bench_hyperlu.c)）：
  - 分解/重分解重复次数 `reps`：若 `nnz > 1,000,000` 或 `flops > 1e10`，取 `2`；若 `flops > 1e8`，取 `3`；否则取 `5`。
  - 回代单轮批量次数 `sreps`：若 `nnz > 500,000`，取 `5`；否则取 `20`。外层重复 `rpt`：`flops > 1e10` 取 `1`，否则取 `3`，单次 `Sol` 取 `min_r (Δt_r / sreps)`。

---

## 2. 核心耗时与结构指标

| 指标 | CSV 列索引 | 符号 | 形式化定义 | 单位 |
| :--- | :---: | :---: | :--- | :---: |
| **`Ana`** | `9` | $T_{\text{ana}}$ | 预处理与符号分析耗时（`Analyze`：含 MC64 匹配/缩放、BTF、排序优选及符号 LU），**不含**矩阵文件 I/O | `ms` |
| **`F1`** | `10` | $T_{F1}$ | **1 线程**完整数值分解耗时（`Factorize(ax, 1)`，计算 $PAQ = LU$） | `ms` |
| **`R1`** | `11` | $T_{R1}$ | **1 线程**数值重分解耗时（`ReFactorize(ax, 1)`，复用已有符号/主元结构更新数值） | `ms` |
| **`F4`** | `12` | $T_{F4}$ | **4 线程**完整数值分解耗时（`Factorize(ax, 4)`） | `ms` |
| **`R4`** | `13` | $T_{R4}$ | **4 线程**数值重分解耗时（`ReFactorize(ax, 4)`） | `ms` |
| **`Sol`** | `14` | $T_{\text{sol}}$ | 单右端项前后代三角回代耗时（`Solve(b, x)`，求解 $Ly = Pb, UQ^T x = y$） | `ms` |
| **`nnz_lu`** | `15` | $\text{nnz}(L+U-I)$ | 分解因子 $L$ 与 $U$ 的非零元总数（不含重复对角元） | 个 |
| **`sn`** | `16` | $N_{\text{sn}}$ | 识别出的超节点（supernode）数量 | 个 |
| **`flops`** | `18` | $F_{\text{lu}}$ | 结构估算的数值分解浮点运算次数（`stat[3]`） | FLOP |

> 注：对单线程开源基线（**KLU**、**UMFPACK**），`F4` / `R4` 分别使用基线的 `F1` / `R1`。对并行基线（**CKTSO**），采用相同的请求线程数。求解器的自动线程控制可以选择更少的工作线程。

实时 CKTSO 测试使用 20261123 的 32 位索引 C API。它分别以 1 和 4 个线程创建分析实例，用 `Factorize(ax, true)` 计时快路径分解，并用 4 线程实例计时 `Ana` 和 `Sol`。在本目录运行 `CKTSO_LIB=/path/to/libcktso.so make eval-cktso SPLIT=dev`。同一命令支持 `heldout` 和 `blind`，动态库旁需放置作者提供的许可证文件。

运行 `CKTSO_LIB=/path/to/libcktso.so make workflow-cktso` 可对三个 split 交替运行 HyperLU 和 CKTSO，并用每个矩阵配对加速比的中位数计算各阶段几何平均。所有 HyperLU 样本须通过残差检查，六个阶段须分别达到 2×。报告列出各阶段的有效对数和 CKTSO 缺失矩阵。退出状态标识目标是否达成，原始记录和汇总保存在 `../build/benchmark-workflow/`。

日常迭代可通过 `CKTSO_BASELINE` 传入三个逗号分隔的历史 CSV 路径，通过 `HYPERLU_REFERENCE` 传入上版基准程序做配对。报告会标记历史 CKTSO 数据。可用 `WORKFLOW_REPEATS` 调整重复次数，默认每个矩阵运行两轮。

---

## 3. 数值精度与通过判定

### 3.1 确定性右端项构造
给定矩阵 $A \in \mathbb{R}^{n \times n}$ 或 $\mathbb{C}^{n \times n}$，构造确定性真解 $x_{\text{true}}$（[`mm_loader.h`](mm_loader.h)）：
- 实数：$(x_{\text{true}})_j = 1 + 0.1(j \bmod 11) - 0.05(j \bmod 7)$
- 复数：$(x_{\text{true}})_j = \big(1 + 0.1(j \bmod 11)\big) + i\big(-0.5 + 0.1(j \bmod 7)\big)$

右端项为 $b = A x_{\text{true}}$。

### 3.2 相对残差 `relres`（`Res(H)`）
$$\text{relres} = \begin{cases} \dfrac{\|A x - b\|_2}{\|b\|_2}, & \|b\|_2 > 0 \\[8pt] \|A x - b\|_2, & \|b\|_2 = 0 \end{cases}$$

### 3.3 单矩阵通过判定（`Pass`）
$$\text{Pass}(s, m) \iff \big(\text{status}(s, m) = \text{"OK"}\big) \land \big(\text{relres}(s, m) < 10^{-8}\big)$$

---

## 4. 聚合加速比公式

对于某一评测集 $M$（`dev` / `heldout` / `blind`）、对比基线 $B$ 及任一耗时指标 $k$，几何平均只纳入双方通过残差检查且耗时为正的矩阵。汇总在每个指标后报告实际纳入数量：
$$S_{B,k} = \{ m \in M \mid \text{Pass}(B,m) \land \text{Pass}(\text{HyperLU},m) \land T_B^{(k')}(m) > 0 \land T_{\text{HyperLU}}^{(k)}(m) > 0 \}$$

几何平均加速比定义为（[`eval_compare.py`](eval_compare.py)）：
$$\text{Speedup}(B, k) = \left( \prod_{m \in S_{B,k}} \frac{T_B^{(k')}(m)}{T_{\text{HyperLU}}^{(k)}(m)} \right)^{1 / |S_{B,k}|}$$

- $\text{Speedup}(B, k) > 1.0\times$ 表示 **HyperLU 更快**；
- $\text{Speedup}(B, k) < 1.0\times$ 表示 **基线 $B$ 更快**。
- 当 $S_{B,k} = \varnothing$ 时（如 `UMFPACK` 基线未记录重分解 `R4`），输出 `nanx`。

---

## 5. 标准 CSV Schema（20 列）

所有基准测试器输出以 `CSV,` 开头的 20 列逗号分隔记录：

```text
CSV,solver,name,cat,diff,is_c,n,nnz,ord,ana_ms,f1_ms,r1_ms,f4_ms,r4_ms,sol_ms,nnz_lu,sn,relres,flops,status
```

| 列 | 字段 | 类型 | 含义 |
| :---: | :--- | :---: | :--- |
| 0 | `CSV` | const | 记录前缀标识 |
| 1 | `solver` | string | 求解器标签（`HyperLU` / `KLU` / `UMFPACK` / `CKTSO`） |
| 2 | `name` | string | SuiteSparse 矩阵名 |
| 3 | `cat` | string | 领域类别（`Circuit` / `Power_Grid` / `PDE_FEM` / `CFD_Unsym` / `Complex_EM`） |
| 4 | `diff` | string | 难度分级（`Easy` / `Medium` / `Hard`） |
| 5 | `is_c` | int | `0`=实数，`1`=复数 |
| 6 | `n` | int | 矩阵阶数 |
| 7 | `nnz` | int | 原始矩阵非零元数 |
| 8 | `ord` | string | 最终选用的排序算法 |
| 9–14 | `ana_ms`..`sol_ms` | float | 见第 2 节（失败或超时记为 `-1`） |
| 15 | `nnz_lu` | float | $\text{nnz}(L+U-I)$ |
| 16 | `sn` | int | 超节点数量 |
| 17 | `relres` | float | 相对残差（失败记为 `1e9`） |
| 18 | `flops` | float | 估算分解 FLOPs |
| 19 | `status` | string | `OK` / `FAIL` / `TIMEOUT` / `LOADERR` / 错误码 |

## Intel oneMKL PARDISO

PARDISO 适配器使用 LP64 C 接口、零起始 CSR，以及非对称实数和复数矩阵类型 11 和 13。每个矩阵分别以请求 1 线程和 4 线程建立独立实例。计时阶段对应 phase 11（Analyze）、phase 22（F1/F4）、phase 33（Solve）。Analyze 和单右端项 Solve 取四线程配置结果。关闭动态线程调整，并将迭代改进步数设为零。两个配置都用与其他适配器相同的右端项检查相对残差。

重复 phase 22 测的是复用符号分析后的常规数值分解。适配器将 R1/R4 标记为缺失，因为这里没有测量独立的固定主元快速重分解操作。报告对这两项显示零个有效配对。参见 [Intel oneMKL PARDISO 接口说明](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/latest/pardiso.html)。

## 完整求解工作负载

`bench_workload.c` 测量首次求解和连续十次数值更新，单位为毫秒。首次耗时从创建实例开始，包含 Analyze、请求四线程时创建线程池、Factorize 和第一次 Solve。后续耗时累计十次 ReFactorize 与紧接的 Solve，每次都改变矩阵数值并保持非零模式。总耗时是两段之和。读文件、输入准备、修改系数和残差检查不计时。每次求解都检查相对残差 < 1e-8，任何一次失败都使该次工作负载失效。

`run_workload.py` 使用独立进程交替测量两个 HyperLU 构建。每个矩阵取配对时间比的中位数，再按组求几何平均。原始 CSV 保留失败和超时。命令中的两个可执行文件均从同一份驱动编译。

```sh
cc -O3 -Iinclude benchmarks/bench_workload.c build/libhyperlu.a -pthread -lm -o build/workload-current
python3 benchmarks/run_workload.py build/workload-base build/workload-current \
    benchmarks/data/dev.list benchmarks/data/heldout.list benchmarks/data/blind.list \
    --threads 1 --trials 3 --output build/workload.csv
```

## 标准工作负载评测

一次调用评测多个矩阵清单、多个线程数与一种更新策略。以下命令从仓库根目录运行。评测程序路径与报告目录可配置，矩阵清单采用现有的五列格式。

```sh
make -C benchmarks workflow-solve BENCH_ARGS='--lists data/dev.list data/heldout.list data/blind.list --cktso-lib /path/to/libcktso.so --threads 1 2 4 --trials 3 --updates 10 --out ../build/workflow'
```

- 可选参数为 `--cktso-cwd`（授权文件目录，默认为库所在目录）、`--timeout`（每个进程的秒数，默认 90）、`--residual`（相对 2 范数残差门槛，默认 1e-8）和 `--perturb`（系数微扰，默认 1e-6）。省略 CKTSO 库可只测 HyperLU。默认线程为 1、2、4，每组一轮，十次更新。清单内的相对路径优先以清单目录解析，也支持已有的相对工作目录路径。
- `first` 测量实例创建、线程准备、Analyze、Factorize 与 Solve。HyperLU 在 1 线程使用串行排序，其他线程设置先创建对应线程池，再 Analyze。CKTSO 将线程请求交给 Analyze。数值内核可能自动使用更少线程。多线程倍率反映完整配置变化，包含排序策略和线程开销。
- `updates` 累计后续 N 次求解，每次用原值乘以 `1 + perturb × step × (1 + entry_index % 7)`。CSR 结构与右端项保持固定。默认 `--update-mode refactor` 调用 ReFactorize 与 Solve。用 `--update-mode factor` 可单独比较保留分析但重做数值分解的路径，每步调用 Factorize 与 Solve。用 `--updates 0` 只测首次求解。
- `complete` 是首次加全部更新的累计计时。读取输入、生成微扰和残差计算不计入耗时。首次及每次更新都验证残差。一次更新失败即终止该进程的后续更新。首次结果会提前写出，即使该进程之后超时，已验证的首次求解仍进入首次成功率。
- 成功率按矩阵数计算，每个矩阵在指定模式、求解器和线程设置下必须通过所有重复轮次。分母始终为输入清单中的矩阵数。速度比只用双方全部轮次都通过的矩阵，逐矩阵取各轮时间比的中位数，再求组内几何平均。线程扩展性使用同一求解器的最低指定线程数作为基线，与各更高设置使用同一成功配对规则。
- 输出包含 `report.md`、`coverage.csv`、`comparisons.csv`、`runs.csv`、`steps.csv`、`config.json` 与 `stderr.log`。前两张 CSV 汇总每组成功率与速度比；运行和步骤表的耗时单位为毫秒。超时、残差失败和库 API 返回码均保留在原始记录。汇总表有有效配对数，便于发现较快结果是否伴随覆盖下降。

### 版本配对与只求解实验

`--reference-driver /path/to/old-worker` 用同一协议交替执行另一份 HyperLU 二进制，比较表中 reference 为分子，hyperlu 为分母。config.json 记录两个驱动的 SHA256。可同时指定 CKTSO。

`--update-mode correct` 是单独的只求解实验。候选用最近最多三个解预测下一步，以旧 LU 预条件，最多修正五次。内部验算、预测、修正和回退均计时。第一次修正失败时对当前数值完整 Factorize，此后各步走直接 ReFactorize。reference 和 CKTSO 默认按 refactor 对照。stderr.log 中 CORRECTION 的两列为更新步号和修正次数，−1 表示本步完整回退，−2 表示后续直接重分解。两种模式均在计时外对每个最终解复验相对残差。此模式不保证新因子可用，不能替代重分解成绩或证明矩阵非奇异。见[实验记录](../docs/experiments/H1-007/README.md)。

### 同一驱动比较两种更新算法

传入 `--update-mode correct --reference-driver PATH` 时，默认 reference 按直接 LU 运行。如需对比两个都支持预测修正的 HyperLU 版本，增加 `--compare-corrections`。此开关只影响 reference，CKTSO 仍走 refactor。详见[系统报告和脚本](../docs/experiments/C10-001/README.md)。全量主测用同一个二进制作为 driver 和 reference-driver，未加该开关，分别得到预测修正和直接 LU。两项独立实验加开关，直接比较预测修正版本。

### 大规模电路工作流

安装 SuiteSparse 的开发头文件与 KLU 库，准备 CKTSO 动态库和对应授权文件。在仓库根目录执行以下命令。首次运行会下载约 140 MB 压缩包，解压后的矩阵约 800 MiB。也可事先运行 `python3 benchmarks/download_suitesparse.py --split circuits`。原有 `--split all` 保持 51 题。

```sh
make -j4 build/libhyperlu.a
make -C benchmarks workflow-circuits CKTSO_LIB=/absolute/path/libcktso.so \
    WORKFLOW_OUT=../build/circuits BENCH_ARGS='--threads 1 --trials 3 --updates 10'
```

- 清单包含 hcircuit、twotone、scircuit、transient、ASIC_680k 和 circuit5M_dc。覆盖从十万阶到三百五十万阶的电路矩阵。每个求解器每题每轮独立启动，默认超时 300 秒，含读取文件的墙钟时间。首解与更新计时均不含文件解析和输入格式准备。
- CKTSO 和 HyperLU 使用相同的 CSR，KLU 预先转换为 CSC。KLU 按原始 CSR 位置计算每步扰动，再散射到 CSC，复数的实部和虚部同步变化。KLU 的原地求解需要复制右端项，复制计入求解。三方用同一份当前 CSR 验算。
- 使用 `BENCH_ARGS='--threads 1 2 4'` 可以测试不同线程数。KLU 每轮仅运行一次单线程，对比表显式记录 baseline_threads。已有清单可在 `workflow-solve` 中添加 `--klu-driver ../build/bench_klu_workflow`，先执行 `make -C benchmarks ../build/bench_klu_workflow`。非系统安装路径可传入 KLU_CPPFLAGS 和 KLU_LIBS。
- 直接分解模式另存 phases.csv。第 0 步 setup_ms 包含创建、线程准备和分析，numeric_ms 是首次分解，solve_ms 是求解。后续 numeric_ms 为重分解或重新分解，setup_ms 仅剩计时边界开销。按相同键关联 steps.csv 的状态和残差，只统计成功步骤。老版本驱动没有阶段记录。预测修正模式下 KLU 和 CKTSO 均使用直接重分解。
