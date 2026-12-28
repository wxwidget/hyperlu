# 六种稀疏直接求解器对照

51 个 SuiteSparse 矩阵分为 dev 21、test（heldout）15 和 blind 15。源码状态为 HyperLU 622fc21 加本地五层架构修改。CPU 为 AMD EPYC 9V74，容器 CPU 配额两核。HyperLU 与 CKTSO 评测驱动以 GCC 14.2 构建。CKTSO 使用 20261123 Rocky 8 发行库。KLU 使用 2.3.5，UMFPACK 使用 Debian SuiteSparse 7.10.1，PARDISO 使用 Intel oneMKL 2025.3 与 GNU threading。

- 端到端主指标来自最近一次同机 HyperLU 与 CKTSO 直接运行。用同一 RHS 和十次确定性系数更新，逐次检查残差。两边均请求四个数值线程。首次与完整工作负载分别按各自的有效配对计算。[端到端协议和原始数据](../workload-cktso-001/README.md)
- 分阶段对照在独立进程运行每个求解器与矩阵。矩阵之间轮换求解器顺序，每进程 35 秒上限。Analyze、F1、R1、F4、R4 和 Solve 由原有驱动报告。Analyze 采用各自驱动的实际线程策略；KLU 和 UMFPACK 只提供单线程数值计时，F4/R4 有对应数据时复用 F1/R1，Solve 同样使用单线程。PARDISO 的 Solve 关闭迭代精化。NICSLU 使用后续同机配对批次，逐矩阵与同一 HyperLU 可执行文件交替运行，沿用相同阶段协议和 35 秒上限。[计时协议](../../../benchmarks/METRICS.md)
- 通过须同时满足状态成功和相对残差小于 1e-8。各阶段还要求双方耗时为有限正数。按矩阵计算对照耗时除以 HyperLU 耗时，再求几何平均。每列的样本数随可用阶段变化，不使用失败样本的时间。单轮结果可用于定位阶段，无法估计重复运行波动。
- 各求解器分阶段的实测采用已存在的接口。UMFPACK 和 PARDISO 这些驱动不输出固定模式重分解值。分阶段最佳时间不能直接代替完整求解的墙钟时间。

## 复算与复现

运行 `python3 docs/experiments/solver-comparison/replay.py`。输出 [按组三分的阶段结果](stages.csv)。[原始逐矩阵记录](runs.csv)和[输入摘要](../H1-003/inputs.sha256)随档保存。端到端另有独立复算命令，见上方报告。

复现同机阶段评测时，从仓库根目录编译工作区版 HyperLU 和 CKTSO 驱动。下列命令使用本次本地库路径，SuiteSparse 与 PARDISO 可执行路径见运行脚本。CPU 配额、库和编译选项发生变化时应重新记录。

```sh
mkdir -p build/system-bench
make -j4 libs
cc -O3 -Iinclude benchmarks/bench_hyperlu.c build/libhyperlu.a -pthread -lm -o build/system-bench/hyperlu
cc -O3 benchmarks/bench_cktso.c -ldl -lm -o build/system-bench/cktso
cp docs/experiments/solver-comparison/run.py build/system-bench/
python3 build/system-bench/run.py /workspace/nicslu/hyperlu/benchmarks/data /workspace/scratch/cktso/rocky8_x64_gcc850/libcktso.so
```

## 覆盖结果

本轮保存了 255 条同机阶段记录。HyperLU 51/51 达标。CKTSO 49/51，超时为 mplate 与 poisson3Db。KLU 42/51，另外 9 例超时。UMFPACK 50/51，poisson3Db 超时。PARDISO 50/51，rim 残差为 6.443e-4。[逐条排除记录](excluded.csv)

不同求解器的有效样本集合不同。CKTSO 的端到端评测使用 90 秒上限，覆盖数不能从本轮 35 秒阶段计时推导。

## NICSLU 官方授权与复现

本地旧授权返回 -102。改用官方公开仓库提交 `f783c2a131f9f606a4ebdf2b9a9aa670954cd9de` 中同一发行目录的授权和 Linux int32 FMA 库，NICSLU 202110 初始化通过。上游说明授权用于研究或试用。以该发行的 license 目录为运行目录。授权文件和库位于本地构建目录。仓库归档配对数据及可执行文件和库的摘要。[官方 NICSLU 仓库](https://github.com/chenxm1986/nicslu/tree/f783c2a131f9f606a4ebdf2b9a9aa670954cd9de) · [配对记录](nicslu-runs.csv) · [构建摘要](nicslu-builds.sha256)

```sh
mkdir -p build/nicslu-live
git clone https://github.com/chenxm1986/nicslu.git build/nicslu-live/upstream
git -C build/nicslu-live/upstream checkout f783c2a131f9f606a4ebdf2b9a9aa670954cd9de
make -C benchmarks bench_nicslu NICSLU_INCLUDE="$PWD/build/nicslu-live/upstream/nicslu202110/include"
cp docs/experiments/solver-comparison/run-nicslu.py build/nicslu-live/run.py
python3 build/nicslu-live/run.py /workspace/nicslu/hyperlu/benchmarks/data build/nicslu-live/upstream/nicslu202110
```

运行脚本使用前文构建的 build/system-bench/hyperlu。新测量覆盖六个阶段。端到端的系数变化工作负载仍使用 CKTSO 作为主基线。

### NICSLU 配对结果

| 数据组 | Analyze | F1 | R1 | F4 | R4 | Solve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 1.07× (21) | 2.19× (21) | 1.87× (21) | 3.29× (21) | 1.76× (21) | 1.87× (21) |
| heldout | 0.90× (13) | 2.47× (13) | 2.04× (13) | 3.83× (13) | 1.87× (13) | 1.89× (13) |
| blind | 0.97× (14) | 2.57× (14) | 2.25× (14) | 3.77× (14) | 2.17× (14) | 1.82× (14) |
| all | 0.99× (48) | 2.37× (48) | 2.02× (48) | 3.57× (48) | 1.90× (48) | 1.86× (48) |

HyperLU 51/51 达标。NICSLU 48/51 达标，rim、mplate、poisson3Db 达到进程时间上限。有效配对按数据组为 21、13、14。倍率均为 NICSLU 耗时除以同批 HyperLU 耗时的几何平均。
