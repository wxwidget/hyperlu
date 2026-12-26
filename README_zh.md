# HyperLU

[English](README.md) · [C API](include/hyperlu.h) · [评测指标](benchmarks/METRICS.md)

HyperLU 用直接 LU 分解求解稀疏线性方程 **Ax = b**，支持实数、复数和非对称矩阵，适用于电路仿真与科学计算。HyperLU 核心代码采用 MIT 许可开源，可独立构建。源码、评测驱动和归档数据均公开，便于核对算法与复现对比。SuiteSparse 和商业求解器仅用于评测。

## 核心优势

- **根据矩阵结构选择分解路径。** 通过重排序减少填充，通过块三角分解识别可独立处理的块。不规则区域使用稀疏更新，结构合适的区域用超节点和多波前算法把更新组织成稠密块。
- **减少连续求解的重复计算。** 非零位置不变时，可以复用符号分析进行重分解。只有右端项变化时，可以直接复用数值因子。
- **逐阶段衡量性能。** 分析、分解、重分解和单右端项回代各有不同的成本。根据自己的调用比例选择指标。

算法出处和对应实现见[源码方法索引](REFERENCES.md#methods-in-the-source)。

## 构建并运行第一个示例

Linux 上需要 C/C++ 编译器和 GNU Make。Debian 或 Ubuntu 可安装 `build-essential`。默认构建面向支持 AVX2 和 FMA 的 x86-64。

```sh
git clone https://github.com/wxwidget/hyperlu.git
cd hyperlu
make -j4
./build/demo_real
```

示例会打印一个六元方程组的解。可查看[实数示例](demo/demo_real.c)和[复数示例](demo/demo_complex.c)。静态库和共享库位于 `build/`。需要 64 位索引时运行 `make int64`，并用 `-D__HYPERLU_INT64` 编译调用方。`make nofma` 会构建省去默认 AVX2/FMA 编译选项的共享库。

## 在程序中调用

1. 调用 `HyperLU_Initialize` 创建求解器。
2. 调用 `HyperLU_Analyze` 分析矩阵。实数 CSR 输入使用 `MATRIX_ROW_REAL`。行指针长度为 `n + 1`，首项为 0，末项为存储条目数，列索引从 0 开始。
3. 调用 `HyperLU_FactorizeMatrix` 分解，再调用 `HyperLU_Solve` 求解。示例传入空的输出指针，因此解覆盖右端项。实际程序应检查每次调用的返回值。
4. 新的右端项可以直接回代。非零位置相同而数值变化时，再调用 `HyperLU_FactorizeMatrix`。非零位置变化时重新分析。结束后调用 `HyperLU_Free`。

用静态库链接示例：

```sh
cc -Iinclude demo/demo_real.c build/libhyperlu.a -pthread -lm -o build/first_solve
./build/first_solve
```

## 与四种求解器对比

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

如果运行库位于 `MKLROOT/lib` 之外，请设置 `MKL_LIB_DIR`。四线程对比需要使用多线程 oneMKL 运行库。每组会生成 `data/pardiso_<split>.csv` 并将 PARDISO 纳入汇总。下方表格是接入适配器前的成绩。[PARDISO 计时口径](benchmarks/METRICS.md#intel-onemkl-pardiso)

### 已记录的性能

迁移前的验证版在 **51/51** 个矩阵上通过相对残差 `< 1e-8` 的检查，最大相对残差为 `4.69e-12`。CKTSO 行使用**同机实测**数据，缺少 `mplate` 和 `poisson3Db` 两例。NICSLU、KLU、UMFPACK 行用**归档基线耗时**与同一次 HyperLU 运行对比。归档数据的机器与构建条件未核实一致，属于历史对照。

| Split | Baseline | Valid cases | Analyze | F1 | R1 | F4 | R4 | Solve |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | CKTSO | 21/21 | 1.28× (21) | 1.87× (21) | 1.54× (21) | 1.83× (21) | 1.58× (21) | 1.57× (21) |
| dev | NICSLU | 21/21 | 1.76× (21) | 4.53× (21) | 3.81× (21) | 4.74× (21) | 2.42× (21) | 3.07× (21) |
| dev | KLU | 17/21 | 0.45× (17) | 10.29× (17) | 5.35× (17) | 13.08× (17) | 6.78× (17) | 3.48× (17) |
| dev | UMFPACK | 21/21 | 0.61× (21) | 20.24× (21) | — (0) | 26.62× (21) | — (0) | 17.96× (21) |
| heldout | CKTSO | 14/15 | 1.10× (14) | 2.08× (14) | 1.99× (14) | 1.94× (14) | 1.88× (14) | 1.87× (14) |
| heldout | NICSLU | 12/15 | 1.52× (12) | 4.40× (12) | 3.66× (12) | 3.57× (12) | 1.60× (12) | 3.02× (12) |
| heldout | KLU | 11/15 | 0.37× (11) | 12.61× (11) | 6.72× (11) | 13.43× (11) | 6.88× (11) | 4.04× (11) |
| heldout | UMFPACK | 12/15 | 0.45× (12) | 16.38× (12) | — (0) | 17.37× (12) | — (0) | 22.21× (12) |
| blind | CKTSO | 14/15 | 1.05× (14) | 1.85× (14) | 1.53× (14) | 1.76× (14) | 1.58× (14) | 1.49× (14) |
| blind | NICSLU | 13/15 | 2.12× (13) | 4.73× (13) | 3.87× (13) | 5.47× (13) | 6.24× (13) | 3.09× (13) |
| blind | KLU | 11/15 | 0.35× (11) | 9.03× (11) | 4.72× (11) | 10.12× (11) | 5.48× (11) | 3.53× (11) |
| blind | UMFPACK | 13/15 | 0.57× (13) | 23.58× (13) | — (0) | 27.78× (13) | — (0) | 20.33× (13) |
| All | CKTSO | 49/51 | 1.16× (49) | 1.92× (49) | 1.65× (49) | 1.84× (49) | 1.66× (49) | 1.63× (49) |
| All | NICSLU | 46/51 | 1.78× (46) | 4.55× (46) | 3.79× (46) | 4.58× (46) | 2.84× (46) | 3.06× (46) |
| All | KLU | 39/51 | 0.39× (39) | 10.50× (39) | 5.51× (39) | 12.26× (39) | 6.41× (39) | 3.64× (39) |
| All | UMFPACK | 46/51 | 0.55× (46) | 20.00× (46) | — (0) | 24.10× (46) | — (0) | 19.66× (46) |

单元格先给出各矩阵“基线耗时 ÷ HyperLU 耗时”的几何平均，括号内是有效计时对数。双方须通过残差检查，且计时均为有限正值。F1/R1 和 F4/R4 分别为请求 1 线程和 4 线程时的首次分解与重分解。KLU 和 UMFPACK 的 F4/R4 用各自的单线程数据对照，有数据才计入。该批 UMFPACK 数据缺少重分解时间。

同机 CKTSO 对照中，收益最高的是**单线程分解 1.92×** 和**四线程分解 1.84×**。Analyze 收益最小，为 **1.16×**。几何平均体现整体分布，像 `qc2534` 这样的矩阵仍由 CKTSO 在分解阶段领先。六阶段各达 2× 仍是待完成目标。以 `twotone` 为例，HyperLU 和 CKTSO 的因子非零元分别为 348 万和 706 万，单线程分解分别耗时 41.57 ms 和 492.79 ms，因此原始记录同时保留填充量与耗时。[逐矩阵原始耗时与残差](benchmarks/results/validated-baseline-runs.csv) · [汇总](benchmarks/results/validated-baseline.json) · [归档基线](benchmarks/baselines/)

## 版本发布计划

- **0.1.0** 建立公开 API、构建说明和可复现的性能基线。
- **0.x 次版本**计划在改动通过评审时每 4–6 周发布。每次记录算法改动，逐评测集与上一个标签做对比。
- **补丁版本**按需发布，处理正确性、构建和文档问题。API 变更写入更新日志。**1.0.0** 用于公开 API 稳定、兼容规则明确后的版本。
- **发布候选**在 dev 调优，冻结后运行 heldout 和 blind。发布时随附提交号、编译选项、CPU、线程数、对照求解器版本、原始耗时、残差和缺失用例。打标签前排查覆盖率下降与可复现的性能回退。

## 引用与许可

引用 HyperLU 时请注明仓库地址和 Git 提交号。[参考文献](REFERENCES.md)包括稀疏 LU、排序、矩阵集和对照求解器。

HyperLU 自有贡献采用 [MIT 许可](LICENSE)。第三方材料保留原有声明和条款。
