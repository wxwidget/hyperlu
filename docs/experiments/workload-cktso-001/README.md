# HyperLU 与 CKTSO 端到端单轮评测

按原有 dev、heldout、blind 清单运行。仓库用 heldout 命名 test 数据集。HyperLU 为当前工作区通过 Makefile 构建的 C 实现。CKTSO 为 20261123 Rocky 8 x64 发行库。两边各请求 4 个数值线程，求解器内部可自行选择并行度。HyperLU Analyze 沿用默认候选调度，CKTSO 在 Analyze 时接收线程数。运行机器为 AMD EPYC 9V74，容器 CPU 配额为两核。

每个矩阵执行一次配对，双方在独立进程中依次跑，随矩阵序号交替首发。首次耗时从创建实例开始，包含 Analyze、配置线程、Factorize 和 Solve。后续执行十次 ReFactorize 和 Solve，计入总耗时。每步给同一位置施加同一确定性微扰，保持矩阵结构及右端项一致。不计文件 I/O、微扰生成、验算和进程退出。残差使用相对 2 范数，小于 1e-8。完整工作负载要求首次及十次更新全通过，首次指标使用独立的首次残差和状态。90 秒超时以整个子进程计。一次配对用于现状检查，无法量化计时波动。

加速比为 CKTSO 时间除以 HyperLU 时间，报告两者均有效的几何平均、样本数、HyperLU 更快的矩阵数和这些样本的累计毫秒。原始 CSV 保留失败及超时。驱动在原有 [bench_workload.c](../../../benchmarks/bench_workload.c) 上增加首次验收结果，并使用 CKTSO 发行版头文件构建另一后端。直接参考 [源数据](runs.csv)、[结果汇总](summary.csv) 和 [输入哈希](../H1-003/inputs.sha256)。

## 复现

以下命令从仓库根目录运行。路径对应本次工作区，迁移时将 run.py 的清单和发行库路径改为本机位置。

```sh
mkdir -p build/cktso-workload
cp docs/experiments/workload-cktso-001/{generate,run,summary}.py build/cktso-workload/
python3 build/cktso-workload/generate.py
make -j4 libs
cc -O3 -Iinclude -Ibenchmarks build/cktso-workload/hyperlu.c build/libhyperlu.a -pthread -lm -o build/cktso-workload/hyperlu
cktso_root=/workspace/scratch/cktso
cktso_lib="$cktso_root/rocky8_x64_gcc850"
cc -O3 -Ibenchmarks -I"$cktso_root/include" build/cktso-workload/cktso.c -L"$cktso_lib" -Wl,-rpath,"$cktso_lib" -lcktso -pthread -lm -o build/cktso-workload/cktso
python3 build/cktso-workload/run.py
python3 build/cktso-workload/summary.py
```

## 本轮结果

| 数据集 | 首次求解配对 | 首次求解 | 十次更新 | 完整工作负载 | 完整配对 | HyperLU 更快 |
|---|---:|---:|---:|---:|---:|---:|
| dev | 21/21 | 1.727× | 1.991× | 1.913× | 21/21 | 19 |
| test（heldout） | 15/15 | 2.456× | 2.859× | 2.751× | 15/15 | 14 |
| blind | 14/15 | 1.828× | 1.776× | 1.952× | 13/15 | 12 |
| 合计 | 50/51 | 1.950× | 2.158× | 2.149× | 49/51 | 45 |

49 个完整配对累计时间为 HyperLU 40.895 秒和 CKTSO 200.386 秒，累计加速 4.900×。该统计按耗时自然加权，大矩阵影响更大。

- CKTSO 在 blind 的 `poisson3Db` 达到 90 秒进程上限。由于 CSV 在进程完成时输出，本轮没有它的 CKTSO 首次时间。HyperLU 完成首次及十次更新共耗时 30.975 秒。
- 双方均通过 `mhd1280a` 的首次验算，但在第四次数值更新超出门槛。HyperLU 相对残差为 5.657e-8，CKTSO 为 4.616e-8。该矩阵只进入首次求解统计。
