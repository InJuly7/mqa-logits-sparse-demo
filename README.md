# MQA logits sparse demo

[海光 gfx938 优化报告](docs/hcu/README.md) · [测试方法](docs/hcu/methods.md) · [硬件指标](docs/hcu/coverage.md) · [短序列对照](docs/hcu/short.md)

12 个 HIP 示例从单线程逐 token 点积开始，逐步引入 FP8 MMAC、跨行复用、访存预取和整页写回。在 5 个请求、每请求 1769 页的复测中，72 CU 的 BW1102 上 v12 比首个 MMAC 版本 v2 快 **5.22× / 5.33×**（全随机 K / 零前缀 K）。每个 CTA 只处理一页时，v11 的 scale 预取反而让两台设备都变慢。

## 示例与逐版报告

下表保留原始独立程序的计时。[复测数据](docs/hcu/screening.md)来自同一测试程序内的正逆序对照，单独统计。

| 文件 | 策略 | 全随机K | 零前缀加随机后缀 | 优化报告 |
|---|---|---:|---:|---|
| [v1.cpp](v1.cpp) | 一个线程处理一个 token，使用 FP32 点积 | 346.687 ms | 346.830 ms | [v1](docs/hcu/reports/v1.md) |
| [v2.cpp](v2.cpp) | Q/K 经 LDS，使用 FP8 MMAC | 700.384 μs | 691.384 μs | [v2](docs/hcu/reports/v2.md) |
| [v3.cpp](v3.cpp) | 两个 query 复用 K，Q/weight 保存在寄存器 | 197.272 μs | 182.320 μs | [v3](docs/hcu/reports/v3.md) |
| [v4.cpp](v4.cpp) | K 的 LDS XOR swizzle | 184.944 μs | 168.992 μs | [v4](docs/hcu/reports/v4.md) |
| [v5.cpp](v5.cpp) | 页内 K 预取与计算重叠 | 182.440 μs | 166.896 μs | [v5](docs/hcu/reports/v5.md) |
| [v6.cpp](v6.cpp) | 两个 query 的 FP32 配对累加 | 169.944 μs | 154.770 μs | [v6](docs/hcu/reports/v6.md) |
| [v7.cpp](v7.cpp) | 跨页预取页表和 K0 | 167.168 μs | 151.712 μs | [v7](docs/hcu/reports/v7.md) |
| [v8.cpp](v8.cpp) | head 归约由 __shfl_xor 改为 ds_bpermute | 164.440 μs | 149.480 μs | [v8](docs/hcu/reports/v8.md) |
| [v9.cpp](v9.cpp) | 结果暂存寄存器，由 64 个 lane 整页输出 | 144.960 μs | 140.232 μs | [v9](docs/hcu/reports/v9.md) |
| [v10.cpp](v10.cpp) | scale 读取与乘法移至整页输出处 | 137.352 μs | 132.720 μs | [v10](docs/hcu/reports/v10.md) |
| [v11.cpp](v11.cpp) | 提前读取 scale，并跨页预取 | 136.168 μs | 131.584 μs | [v11](docs/hcu/reports/v11.md) |
| [v12.cpp](v12.cpp) | 四次 16-bit mask 写入合并为一次 64-bit 写入 | 128.048 μs | 123.688 μs | [v12](docs/hcu/reports/v12.md) |
