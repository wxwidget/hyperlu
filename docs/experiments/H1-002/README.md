# H1-002　压缩连续低度链

**保留实验，暂缓采纳。** 沿用 [H1-001 基线](../H1-001/README.md)，换成[连续链候选](candidate.patch)。设 A—u—v—B 两端的度大于二，先消去 u 连接 A 与 v，再消去 v 连接 A 与 B。两端相同则丢弃自环。链内消元恢复顺序写入排列前缀，核心图排序后重新计算整图代价。此推导针对无向排序图，数值 LU 填充仍需实测。

| 旧版耗时 / 候选耗时 | Analyze | F1 | R1 | F4 | R4 | Solve |
|---|---:|---:|---:|---:|---:|---:|
| dev 21 个矩阵，三轮交替 | 1.0737 | 1.0000 | 0.9978 | 0.9977 | 1.0491 | 0.9962 |

63 对全部通过，无超时，最大相对残差 7.37e-12。6 个改变填充量的案例都增加了填充。add32 的 Analyze 为 1.3993×，因子从 23794 增到 24570 个非零元。1138_bus 的 F1 为 0.8000×。部分未改变结构的样本计时波动也很大，R4 的变化还需独立复测。下一实验以保留邻接顺序为约束。

在仓库根目录复算[原始数据](runs.csv)。

```sh
python3 docs/experiments/H1-001/replay.py docs/experiments/H1-002/runs.csv
```

[输入摘要](inputs.sha256)。AMD EPYC 9V74，容器配额两核，GCC 14.2，-O3 -fPIC -std=gnu11 -mfma -mavx2。基点 622fc21 加 H1-001 的 baseline.patch，另编译候选 hyperlu_api.c 替换基线静态库中的同名实现，链接 benchmarks/bench_hyperlu.c、pthread 和 libm。使用 bench_workflow.py 的 --reference 配对，--repeats 3 --timeout 90。保存的 CKTSO 文件未匹配到记录，驱动返回 1，表格仅使用 Previous 与 HyperLU。没有测峰值内存。未进入独立验收。
