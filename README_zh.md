# HyperLU

[English](README.md) · [C API](include/hyperlu.h) · [评测指标](benchmarks/METRICS.md)

HyperLU 用直接 LU 分解求解稀疏线性方程 **Ax = b**，支持实数、复数和非对称矩阵，适用于电路仿真与科学计算。核心库可独立构建，SuiteSparse 和商业求解器仅用于对比评测。

## 核心优势

- **根据矩阵结构选择分解路径。** 通过重排序减少填充，通过块三角分解识别可独立处理的块。不规则区域使用稀疏更新，结构合适的区域用超节点和多波前算法把更新组织成稠密块。
- **减少连续求解的重复计算。** 非零位置不变时，可以复用符号分析进行重分解。只有右端项变化时，可以直接复用数值因子。
- **逐阶段衡量性能。** 分析、分解、重分解和单右端项回代各有不同的成本。根据自己的调用比例选择指标。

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

迁移前有一次同机评测，HyperLU 通过全部 51 个矩阵，其中 49 个与 CKTSO 有效配对。各阶段加速比为 Analyze 1.16×、Factor1 1.92×、Refactor1 1.65×、Factor4 1.84×、Refactor4 1.66×、Solve 1.63×。[历史汇总](benchmarks/results/validated-baseline.json)

## 引用与许可

引用 HyperLU 时请注明仓库地址和 Git 提交号。[参考文献](REFERENCES.md)包括稀疏 LU、排序、矩阵集和对照求解器。

HyperLU 自有贡献采用 [MIT 许可](LICENSE)。第三方材料保留原有声明和条款。
