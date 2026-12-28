# H1-007 自适应串行排序

计划以 f01f23c 为基线，在 dev 上比较首次求解加十次全量变系数更新的端到端时间，首个目标 2×。先测 AMO2 的预测填充和工作量，只允许低成本的实数整图跳过其余候选。保护复杂前沿、BTF、复数和 Schur 尾部。对照使用相同 workflow，记录退化和数值失败，再决定是否保留。

## 两条分开验证的路径

**直接 LU，保留为编译期开关。** [select_order](../../../hyperlu_analyze.c) 在 HYPERLU_TRY_AMO2 开启且 ORDERING_BEST_SEQUENTIAL、实数自动整图、按工作量评分时先做 AMO2。预测非零元不超过对称图弧数的 8 倍且预测工作量不超过预测非零元的 192 倍时提前返回，否则补齐原候选。原槽保留预计算结果，沿用平分顺序和树的释放逻辑。并行、BTF 子块、复数和 Schur 尾部不参与。这是基于 dev 探针的试验阈值，未完成 A03 按类别留出训练，不能假定任意输入都适合。参考 [CHOLMOD nmethods](https://raw.githubusercontent.com/DrTimothyAldenDavis/SuiteSparse/dev/CHOLMOD/Include/cholmod.h#L602-L608) 的两维筛选思想。这里的分数来自本项目的无向商图。

**只求解，保留为标准驱动的实验模式。** [X01](../../../benchmarks/correction.h) 叠加上述排序，以最近一次已分解的矩阵 M 为预条件器。仅适合调用者需要一个解、允许验算及失败恢复的场景。并未更改 ReFactorize、导出因子及行列式接口。实验实现使用评测器 CSR 数据类型，尚未开放为库 API。

1. 第一步以旧解为初值，第二步加一次差分，以后加一阶与二阶差分。若最近三个分量是 1、4、9，则下一步预测 9+5+(5−3)=16。预测过程只读取历史解。非光滑序列可能预测很差。
2. 在当前原始 CSR 上算 r=b−Ax。未通过验算就解 Mδ=r，令 x←x+δ。此为[预条件 Richardson 迭代](https://petsc.org/main/manualpages/KSP/KSPRICHARDSON/)，误差传播矩阵为 I−M⁻¹A。预测可减少修正次数，不能保证收敛。
3. 内部要求相对 2 范数残差 <1e-8，且分量最大残差除以保守分母 <5e-13。分母用最大实部绝对系数乘解的最大实/虚分量绝对值再加 RHS 最大分量绝对值，给出标准后向误差分母的下界。复数残差模至多为最大分量的 √2 倍。此判据用双精度，不能当作扩展精度证书。首次及回退的直接解按历史门槛验收，未对全序列独立测 η。
4. 若指标非有限、不下降或五次修正后仍不合格，则在本步完整 Factorize 并 Solve，此后恢复常规 ReFactorize 和 Solve。计入历史缓存分配、预测、内部验算、修正和失败恢复。两臂均在计时外逐步独立检查相对残差。即使残差很小，也不能据此证明新系统非奇异或前向误差很小。

## 数据与取舍

同机 AMD EPYC 9V74，CPU 配额 200000/100000，GCC 14.2.0，32 位索引，单线程。基线工作树 f01f23c，使用 H1-006 构建的同源未改动静态库，显式链接基线或候选的分析编译单元。直接法两臂同一旧 worker。只求解实验的基线仍为旧 worker，候选为新增实验模式。固定 RHS，每个 CSR 位置乘以 1+1e-6·step·(1+p%7)。每个矩阵、轮次交替首发，单进程 90 秒超时。首次含初始化、Analyze、Factorize 和 Solve。T10 含首次及其后十步。先逐例取各轮旧版/候选时间比中位数，再跨例取几何平均。各表独立配对，不能相乘。所有输入来自[原清单](../H1-003/inputs.sha256)。

| 试验 | 轮次 | 有效配对 | 首次 | 十次更新 | T10 |
|---|---:|---:|---:|---:|---:|
| [dev 直接法](direct/runs.csv) | 3 | 21/21 | 1.375× | 1.003× | 1.270× |
| [定向复测，直接法](retest/runs.csv) | 3 | 11/11 | 2.132× | 0.993× | 1.553× |
| [dev 一阶预测，最多两次修正](pilot/runs.csv) | 1 | 21/21 | 1.388× | 2.872× | 1.890× |
| [dev 二阶预测，最多五次修正](solution/runs.csv) | 3 | 21/21 | 1.450× | 4.850× | **2.248×** |
| [heldout 二阶预测，冻结版本](heldout/runs.csv) | 1 | 15/15 | 1.205× | 3.562× | 1.772× |
| [blind 二阶预测，冻结版本](blind/runs.csv) | 1 | 14/15 | 1.323× | 4.431× | 2.046× |

**只求解模式跨组 T10 为 2.039×，候选 51/51，旧版 50/51。** 对每个矩阵按本组现有轮次取配对中位数，再对 50 个有效比值取几何平均。dev 三轮，heldout 和 blind 各一轮，属于初筛。46/50 更快，26/50 达到 2×。blind 的首次有 15 对，完整工作负载有 14 对。mhd1280a 的旧版在第四次更新相对残差为 6.598e-8，候选十步完成，最大相对残差 1.749e-9。该矩阵只进入首次速度比较，保留双方完整成功率分母。

**经验。** dev 直接法 16/21 胜，3 例达到 2×。首次三轮中的 torso2 和 qc2534 分别只有 0.908× 和 0.935×。定向复测在 9 个触发预筛的例子和上述两个反例上进行，二者恢复到 1.045× 和 0.990×。这次复测只能检查波动，不作为全组加速成绩。测量期间同一宿主可能有其他活动，首次 dev 直接法计时期间也有短暂的开发编译和小样例检查。后续测量按批次顺序运行。

只求解模式首轮 9/21 在更新第一步回退。换成二阶预测和最多五次修正后，dev 三轮 630 个更新步中有 144 步预测直接通过、315 步经修正通过、21 步完整恢复、150 步沿用后续直接法。21 个矩阵中 20 个端到端更快，14 个达到 2×，最大相对残差 5.235e-12。heldout 的 rim 首步就回退，T10 只有 0.798×。尚未消融预测与迭代预算各自的贡献。固定 RHS 和线性变化的系数有利于外推，不能代表一般非线性轨迹。没有对 CKTSO 重新计时，没有测多线程、百次更新或峰值内存。两个开关均不默认启用。

## 复现

仓库根目录执行。复算用 Python 3.9+，重跑需要历史提交 f01f23c、本次源码、Linux、AVX2/FMA 和原始清单。脚本显式链接本次与旧版之间唯一改变的求解器编译单元。将来若有更多代码改动，须在本次提交的检出目录中运行。归档 config.json 中路径已缩短，原始计时、驱动哈希和失败状态保留。

```sh
E=docs/experiments/H1-007
python3 "$E/replay.py" --solution-all
for set in direct retest pilot solution heldout blind; do python3 "$E/replay.py" "$E/$set"; done
# 重新配对，各次使用独立输出目录
bash "$E/run.sh" benchmarks/data build/repeat-direct refactor dev 3
bash "$E/run.sh" benchmarks/data build/repeat-solution correct dev 3
bash "$E/run.sh" benchmarks/data build/repeat-test correct heldout 1
bash "$E/run.sh" benchmarks/data build/repeat-blind correct blind 1
# 在独立目录打开试验排序并跑回归
make -j4 BUILD=build/probe INC='-Iinclude -I. -DHYPERLU_TRY_AMO2' check check-int64
```

如需重跑早期的一阶预测，另建工作树，应用 [pilot/variant.patch](pilot/variant.patch)，再用 correct dev 1 运行。标准入口的参数见[指标说明](../../../benchmarks/METRICS.md)。下一轮优先对比固定步长与不规则变化、跳变、不同 RHS，并按真实轨迹评估回退损失。严格直接法继续 M01、M04。
