# C10-016 · 大规模电路稀疏 LU

**单线程首解加十次全量变系数更新，HyperLU 相对 CKTSO 为 2.044×，相对 KLU 为 1.192×。** 共 6 题，每题 3 轮。HyperLU、CKTSO 均通过 6/6，KLU 通过 5/6。KLU 在 twotone 上三次首解相对残差均为 1.925×10⁻⁷，超过 10⁻⁸ 门槛。该题保留在成功率分母，不进入 KLU 倍率。

[逐题耗时、分阶段倍率、容量与失败明细](results.md) · [复算脚本](report.py) · [工作流](../../../benchmarks/METRICS.md#大规模电路工作流)

| 对照耗时 / HyperLU 耗时 | 首解 | 十次更新 | 全程 | 完整配对 |
|---|---:|---:|---:|---:|
| CKTSO | 2.081× | 1.681× | 2.044× | 6 |
| KLU | 0.352× | 2.888× | 1.192× | 5 |
| 上版 05b418d | 1.010× | 0.980× | 0.991× | 6 |

- **短任务先看 KLU。** 五个有效配对中，KLU 首解全部领先。在 hcircuit 和 scircuit 上，十次更新仍未抵消差距。HyperLU 的初始化加分析耗时几何平均约为 KLU 的 9.9 倍。下一步优先拆分匹配、块三角分解与排序。
- **长任务要看更新。** 在 circuit5M_dc 上 HyperLU 十次重分解加求解为 KLU 的 9.57×、CKTSO 的 1.20×。首解加更新相对两者分别为 3.62×、1.52×。HyperLU 全程中位数 24.09 秒，其中准备阶段中位数 15.19 秒。不同阶段分别取中位数。
- **内存收益可确定，速度提升未证实。** 新旧版在 198 次求解上记录的残差逐项一致。32 位索引构建中，circuit5M_dc 两张映射表合计从 113.41 MiB 降至 56.71 MiB。进程峰值为 2,442.13 MiB。twotone 走另一条路径，未建立这两张表。六题全程相对上版约慢 0.9%，此次采纳依据是明确减少存储量。首解和复用倍率不能归功于缩小映射表。
- **矩阵规模按实际非零数统计。** Matrix Market 文件中可能含显式零和重复项。circuit5M_dc 的文件头列出 19,194,193 个位置，加载、合并、去零后实际求解 3,523,317 阶、14,865,409 个非零项。

## 统一问题与计时

输入来自 [SuiteSparse Matrix Collection](https://sparse.tamu.edu/)，包含 Hamm/hcircuit、ATandT/twotone、Hamm/scircuit、Freescale/transient、Sandia/ASIC_680k 和 Freescale/circuit5M_dc。[原始文件 SHA-256](matrices.sha256)。前 3 题也在历史清单中，这组结果按回归测试解读。全部为实数电路矩阵，属于直流工作点或瞬态等应用。连续更新是对真实矩阵的人为扰动，未使用实际 SPICE 仿真轨迹。

固定单线程，CPU 0，AMD EPYC 9V74，容器两核配额、8 GiB 内存，每个工作进程的虚拟地址空间上限为 6 GiB。GCC 14.2，HyperLU 使用 AVX2/FMA，KLU 2.3.5 默认配置，CKTSO 使用与 C10-014 相同的授权库。每个进程限时 300 秒，包含读取文件。首解从创建实例开始，含排序分析、首次分解和一次求解。三方均预先准备原生矩阵格式。HyperLU 使用串行 BEST_SEQUENTIAL，未启用额外实验开关。KLU 采用单线程 CSC，CKTSO 与 HyperLU 用 CSR。每次求解恢复同一份右端项，KLU 的原地求解计入复制成本。

更新 t 从 1 到 10。CSR 的第 p 个存储项从 0 编号，每次都从原值乘以 1 + 10⁻⁶ t (1 + p mod 7)。例如 p=2 在第二步乘 1.000006，KLU 也按此 CSR 位置生成更新，再映射到 CSC。每步直接重分解和求解，未使用预测解。文件读取、格式准备、构造扰动和独立验算均在计时外。每次都要求 ‖Ax−b‖₂/‖b‖₂ < 10⁻⁸。

每题每求解器三轮。最初一批 [main](main/runs.csv) 轮换执行 05b418d、CKTSO 和 KLU，部分测量期间另一核心运行过编译和测试。随后 [current](current/runs.csv) 在同一机器单独运行缩小映射表的 HyperLU，复用第一批两套外部基线，未交替运行新旧代码。精确配对按矩阵和轮号，各题取时间比中位数，跨题取几何平均。小差异易受机器负载影响，不归因为索引宽度变化。首解成功与全程成功分别计算，任一轮不通过即剔除对应指标的该矩阵，保留失败记录。

## 为什么可以少用一半索引内存

行置换改变遍历顺序，但输入数值仍按 CSR 原位置存放。假设重排后第一个元素来自原 CSR 的第 17 个存储项，映射值就是 17，实数读 ax[17]，复数读 ax[34] 和 ax[35]。表内无需存储字节地址。所有位置均严格小于输入末行指针 ap[n]，用同类型的 _uint_t 即可表示。复数路径先提升到 size_t 再翻倍。块三角分解后，跨块条目的输入位置也满足这个约束。参考 Davis 与 Natarajan (2010) 的 [KLU 方法](../../../REFERENCES.md)以及 [HyperLU 的实现](../../../hyperlu_symbolic.c)。

在 64 位 Linux、32 位索引下，每个位置从 8 字节缩至 4 字节。64 位索引版本仍然使用 8 字节。没有改变消元序、浮点计算顺序或公共 API。[实测映射容量](current/maps.csv)按每轮现有分配槽数计算两种索引宽度所需字节数。使用其他消元路径而未建表的矩阵不计节省。RSS 记录当前工作进程从加载矩阵到完成计算的峰值，包含 Matrix Market 解析临时内存，不能当成求解器独占内存。

## 复现

从仓库根目录运行。重新计时需要 Linux、GCC、Python 3、SuiteSparse 开发包、可用的 CKTSO 授权库及包含 05b418d 的 Git 历史。官方库和许可证未打包。只比较当前版本时，直接使用第一组命令。第二组命令还会重建旧版，运行映射表诊断并生成汇总。

```sh
make -C benchmarks check-klu
make -C benchmarks workflow-circuits CKTSO_LIB="$CKTSO_LIB" WORKFLOW_OUT=../build/circuits

CPU=0 TRIALS=3 bash docs/experiments/C10-016/run.sh "$CKTSO_LIB" build/c16-repeat
python3 docs/experiments/C10-016/report.py
```
