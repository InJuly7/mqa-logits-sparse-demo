| 文件 | 策略 | 全随机K | 零前缀加随机后缀 |
|---|---|---:|---:|
| [v1.cpp](v1.cpp) | 一个线程处理一个 token，使用 FP32 点积 | 346.687 ms | 346.830 ms |
| [v2.cpp](v2.cpp) | Q/K 经 LDS，使用 FP8 MMAC | 700.384 μs | 691.384 μs |
| [v3.cpp](v3.cpp) | 两个 query 复用 K，Q/weight 保存在寄存器 | 197.272 μs | 182.320 μs |
| [v4.cpp](v4.cpp) | K 的 LDS XOR swizzle | 184.944 μs | 168.992 μs |
| [v5.cpp](v5.cpp) | 页内 K 预取与计算重叠 | 182.440 μs | 166.896 μs |
| [v6.cpp](v6.cpp) | 两个 query 的 FP32 配对累加 | 169.944 μs | 154.770 μs |
| [v7.cpp](v7.cpp) | 跨页预取页表和 K0 | 167.168 μs | 151.712 μs |
| [v8.cpp](v8.cpp) | head 归约由 __shfl_xor 改为 ds_bpermute | 164.440 μs | 149.480 μs |
| [v9.cpp](v9.cpp) | 结果暂存寄存器，由 64 个 lane 整页输出 | 144.960 μs | 140.232 μs |
| [v10.cpp](v10.cpp) | scale 读取与乘法移至整页输出处 | 137.352 μs | 132.720 μs |
| [v11.cpp](v11.cpp) | 提前读取 scale，并跨页预取 | 136.168 μs | 131.584 μs |
| [v12.cpp](v12.cpp) | 四次 16-bit mask 写入合并为一次 64-bit 写入 | 128.048 μs | 123.688 μs |
