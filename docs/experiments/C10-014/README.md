# C10-014 · 共享颗粒消元与电解液回代

**在合成的电化学扩散与交换子问题上，单线程变系数求解相对 CKTSO 为 11.73×。** 九种网格各测七轮，每轮首解加 50 步。去掉首解后，各网格的中位倍率为 7.08–20.11×。全程几何平均为 21.78×。双方各通过 3,213/3,213 次，最大相对残差分别为 HyperLU 3.08×10⁻¹⁵ 和 CKTSO 2.55×10⁻¹⁵。

[分网格耗时](results.md) · [原始计时和残差](steps.csv) · [求解器](../../../hyperlu_particle.c) · [模型与对照程序](../../../benchmarks/bench_particle.c)

## 什么情况下可以使用

同一电极内有 n 个轴向单元，每处有一个划分为 r 层的球形活性颗粒。颗粒内部只沿半径扩散，颗粒表面通过一个非负交换系数连接本地电解液，电解液只连接相邻单元。储量除以时间步长为正。颗粒共享内部储量和径向传输系数，界面交换、电解液储量、轴向传输允许逐单元不同。所有系数和右端项均可逐步变化。

这是一个无量纲、线性化的两相扩散模型。交换项采用对称 Butler–Volmer 关系的正切线斜率，并假定驱动力是两个标量状态的差。未包含完整 DFN 的固液电势、迁移、浓度依赖的交叉导数、隔膜和边界电流控制。没有使用测量数据或生产仿真轨迹。对不满足这些条件的非对称雅可比矩阵应继续使用通用 LU。该专用接口需要装配器提供结构化系数，不会自动从 CSR 提取。

## 为什么可以省去通用排序和逐颗粒分解

每条传输边在两个端点分别添加 k(u−v) 和 k(v−u)。记储量项为 m，矩阵二次型等于 Σ mᵢxᵢ² + Σ kᵢⱼ(xᵢ−xⱼ)²，严格正定。每个颗粒是一条只在表面连接主链的支路。从球心向外消元时，当前未知量 u 只剩下一个邻居 v，因此没有新填充。

设 h 为当前储量与上一步传来的有效系数之和，f 为已更新的右端项。当前行满足 (h+k)u−kv=f。定义 t=k/(h+k)，即可得到

- 邻居新增的有效系数为 k−k²/(h+k)=kh/(h+k)，新增右端项为 tf。
- 回代时 u=f/(h+k)+tv。实现用两个正量的比值求有效系数，避免两个接近的大数相减。
- 每层只计算一次倒数和 t，在连续的 n 个单元上批量更新右端项。到达表面后逐点处理不同的交换系数，随即消去相应电解液单元。最后逆序恢复电解液和各颗粒内部状态。

通用树消元也能做到线性复杂度。这里的收益来自把需要单独计算的主元从 n(r+1) 个降至 r−1+2n 个、消除索引遍历、按层批处理右端项。总工作量仍为 O(nr)，输出兼作中间向量，额外工作区为 2(n+r) 个 double。求解期间无堆分配。方法基于经典树消元和 Schur 补，本文的实现针对重复颗粒共享递推系数并融合界面与轴向消元。

## 调用示例

以下示例有两个轴向单元，每个颗粒有两层。右端项按球心层、表面层、电解液的顺序排列，每层连续存两个单元。

```c
#include "hyperlu_particle.h"

int main(void)
{
    double solid[] = {1, 7}, radial[] = {0.4};
    double liquid[] = {2, 2}, axial[] = {0.3}, exchange[] = {1, 1.2};
    HyperLUParticleSystem s = {2, 2, solid, radial, liquid, axial, exchange};
    double rhs[] = {1, 2, 3, 4, 5, 6}, x[6], work[8];
    return HyperLU_ParticleSolve(&s, rhs, x, work, 8);
}
```

执行 `make libs` 后用 `cc -Iinclude example.c build/libhyperlu.a -lm -o example` 编译。可原位求解。接口及错误码见[头文件](../../../include/hyperlu_particle.h)，按边构造已知解的独立检验见[单测](../../../tests/particle.c)。

## 评测边界与复现

模型采用均匀径向网格，壳层储量正比于半径立方差，径向传输正比于界面面积除以网格间距。第 t 步使用 Δt=0.02(1+0.3 sin(0.1t))，界面切线系数为 2 cosh(1.5 sin(4z+0.2t))，z 是归一化的轴向单元中心。右端项也随时间变化。轴向网格为 32、128、512，径向为 8、16、32，共 288–16,896 个未知量。

同一进程单线程绑核，每步交替两边的计时次序。CKTSO 读取独立装配的同序实数 CSR，首次 Create、Analyze、Factorize、Solve，后续只做 ReFactorize、Solve。HyperLU 读取紧凑结构化系数，首次计入工作区分配，逐步重算全部递推系数。两边都排除模型生成、CSR 装配、动态库加载、销毁及独立残差检查。每一步对同一原始 CSR 检查 ‖Ax−b‖₂/‖b‖₂ < 10⁻¹²。任一步失败则中止并报告。每种网格先对同轮累计耗时取 CKTSO/HyperLU，再取七轮中位数，最终对九种网格取几何平均。表内单步时间各自取中位数。小网格耗时接近微秒，首解受通用库启动开销显著影响，优先看复用倍率。

AMD EPYC 9V74，CPU 0，GCC 14.2，AVX2/FMA。CKTSO 仓库版本 98f4077，rocky8_x64_gcc850/libcktso.so 的 SHA-256 为 b63d93b6856ce61c8fc16f67fcf2c7d2744aaa3715f55ad605d0d5ba5d83e776。仓库不附带商业库或许可证。

```bash
# 从归档数据复算，无需 CKTSO
python3 docs/experiments/C10-014/report.py
# 从仓库根目录重新测量，需要可用的授权库
CPU=0 TRIALS=7 UPDATES=50 bash docs/experiments/C10-014/run.sh "$CKTSO_LIB"
make check check-int64 nofma
```

### 参考

- Doyle, Fuller & Newman (1993), [Modeling of Galvanostatic Charge and Discharge of the Lithium/Polymer/Insertion Cell](https://doi.org/10.1149/1.2221597)。多孔电极与球形颗粒建模背景。
- Hines (1984), [Efficient computation of branched nerve equations](https://doi.org/10.1016/0020-7101(84)90008-4)。树结构线性方程的无填充消元。
