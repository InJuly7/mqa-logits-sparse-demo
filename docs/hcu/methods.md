# 复测方法与 HCU 指标

[路线总表](README.md) · [长序列筛选](screening.md) · [单页对照](short.md) · [离线统计](tools/analyze.py)

## 先对齐对象

2026-12-29，在 DTK 26.04.1 环境下测试 **12 个独立 HIP kernel**。已逐字节核对[仓库根目录](../../)中的 v1.cpp 至 v12.cpp 与本次测试用的源文件。环境日志中的 demos/ 对应当时的构建目录。这是教学拆分，直接父版为前一个编号。老输出里的 v6a、v6b、v6c1…4、v6c 分别对应 v6、v7、v8…11、v12。用文件编号和符号对齐，忽略保留的旧打印名。

这里计时只覆盖计算 kernel（含写 mask），排除 mask 清零、分配、数据准备、TopK、Python 和服务开销。

| 本次机器 | 设备 3 | 计时进程期间的核心频率快照 | 证据 |
|---|---|---|---|
| S1 | BW1101，gfx938，64 CU | manual，主测 43/43 次为 1350 MHz | [环境与哈希](evidence/S1/raw/env.log) · [空闲检查](evidence/S1/raw/status.log) |
| S3 | BW1102，gfx938，72 CU | auto，主测 42/44 次为 1300 MHz，两个零前缀进程的最后一次为 600 MHz | [环境与哈希](evidence/S3/raw/env.log) · [空闲检查](evidence/S3/raw/status.log) |

两台都是 DTK 26.04.1、DCC 25.10.0-0、Clang 17、驱动 6.4.3-V2.1.2，环境采样 MCLK 875 MHz。未改频率策略。频率记录见各自 raw 下的 `*.clock`，约每秒一次，无法精确分配到某个 launch。S3 的旧 64 CU 记录只代表历史状态。两台的型号、频率和调度余量都不同，不能从两机差异分离 CU 数量的因果效应。

## 输入和数值

- 5 请求 × 6 行，Q 为 E4M3FN [30,32,128]，权重 FP32 [30,32]。K 的每页前 8192 B 为 64 × 128 个 FP8，后 256 B 为 64 个 FP32 scale。每请求独占物理页，逻辑页倒序映射，同请求六行共享。LCG 初值 1，使用 [v12 的输入构造](../../v12.cpp#L217)，所有版本直接读同一组缓冲区。
- 主测 1769 页，容量 113216，有效长度 113153…113158。R 为全随机，Z 把前 112640 个 token 的 K **和 scale** 清零，末 576 个位置保留随机值。有效区 3,394,665 个分数，R 和 Z 分别保留 3,394,665 和 15,465 个。两组都遍历全部页，未按零值跳过点积。另测 256 页，详见[边界实验](short.md)。
- 分数为 `scale[t] × Σ_h weight[h] × ReLU(dot(Q[h],K[t]))`，FP32 累加及输出。每 16 个 token 一个 int16 mask。按位判断非零，未置位的输出必须保留哨兵。先用 [CPU FP32](../../v12.cpp#L334) 校验首尾、每隔 4096 个 token 和前缀边界，再用 [v1 全量对照](tools/measure.inc#L1) 检查 mask、未写位置、全部置位分数和有限性。误差限为 `0.002 + 0.002 × |ref|`。
- 192 次校验全部通过（2 台 × 2 长度 × 2 输入 × 2 顺序 × 12 版）。主测 R/Z 每次 CPU 抽检 870/960 点，最大绝对误差均为 7.16e−7 以内，全量对 v1 最大误差分别为 1.91e−6、9.54e−7 以内。校验专用 launch 在计时前执行。未覆盖 FP8 NaN、非整页 mask 回退分支或真实服务的物理页分布。

## 计时与判定

同一二进制内用命名空间隔离原文件，保留设备函数。v1 每行每页一个 CTA，v2 每行 256 个，v3–v12 每两行 256 个。主测 grid.x 为 53070 / 7680 / 3840，block.x 为 64，y、z 均为 1。单 wave，默认流，固定 P=256（v1 忽略），每次运行独立进程。默认缓存状态，原地址重复访问，不主动刷新。

1. [计时循环](tools/measure.inc#L30) 对每版预热 5 次。HIP event 包围连续 32 次 eager launch，按调用次数归一化，31 轮。v1 单次已约 350 ms，改为每组 1 次、11 轮，之后其余版继续。v1 与 v2 的启动开销摊销不同。
2. 每轮按 v1→v12 走两遍，隔轮互换 A 和 A′ 标签。另起进程按 v12→v1 重复。A′ 与 A 是同一函数、同一输入，仅用来估计噪声。独立耗时和 P10–P90 来自两序 A 合并的 62 个样本（v1 为 22 个），分位数线性插值。吞吐用有效点积量 `有效 token 行数 × 32 × 128 × 2 / μs / 10⁶`，单位 TFLOP/s，不计 ReLU、权重、补齐与归约。
3. 每台每输入每序算 `1 − median(A子) / median(A父)`。两序节时等权平均，按未舍入值判定。噪声取父子两序四个 `|median(A′)/median(A) − 1|` 的最大值。两序均超过噪声才记稳定，平均须严格大于 +0.5% 才入选。主测要求两机两输入全部通过。±0.5% 含边界归实验，未用例外。A/A 是本批中位数重复性指标，不能当作置信区间。

## 计数器和覆盖

单独以 hipprof 的 `--pmc`、`--pmc-read`、`--pmc-write` 采三遍。每版先运行同源码的 warmNN 5 次，再运行 mqaNN 一次，按 `--kernel-name mqa` 过滤，每份 CSV 只保留目标 Index 0…11。按符号、设备、grid、block、wave、LDS 和关键指令总量交叉核验。24 份 CSV 共 **288/288 个目标 launch**，每个输入每版每类一次。外存与缓存数只作方向证据，跨遍不拼比率，计时不使用 profiler 时间。

| 表中口径 | 原名与计算 | 解释边界 |
|---|---|---|
| VALU、LDS、VMEM 读 / 写 | SQ_INSTS_VALU、SQ_INSTS_LDS、SQ_INSTS_VMEM_RD / WR | 每个目标 launch 的动态指令计数。VMEM 不是字节数 |
| LDS 冲突、等待 | SQ_LDS_BANK_CONFLICT、SQ_WAIT_INST_LDS | 原始事件值。等待没有换算为时间或百分比 |
| L2 命中 | ΣTCC_HIT / (ΣTCC_HIT + ΣTCC_MISS) | 同一常规采样，32 个实例求和，全核口径，分母为 0 时 N/A |
| 外部读 / 写请求 | 读专项 ΣTCC_EA_RDREQ，写专项 ΣTCC_EA_WRREQ | 各自 32 实例，EA1 单列保留在 CSV。请求量受缓存和写回影响，另按 DTK 的请求宽度公式列估算值 |
| VGPR、LDS、驻留上限 | hipFuncGetAttributes 的 numRegs、sharedSizeBytes 与 hipOccupancyMaxActiveBlocksPerMultiprocessor | 每线程寄存器、每 CTA 字节、资源允许 CTA/CU。PMC arch_vgpr 可向上取整。scr 为 0，未测动态驻留 |
| MMAC、packed FMA、置换、等待指令 | 同参数设备汇编中各目标函数的助记符出现次数 | 静态计数含分支，不能推算 stall。v2 每页 32 条 MMAC，v3 起双行 64 条，主测均合计 1,698,240 条，含尾页填充 |

本章使用 DTK 的 hipprof 与 rocprof。NCU 覆盖率、PC stall 样本、NVIDIA sector 与 Tensor Core 利用率均不适用。缺少逐 PC 等待分布和同步时钟轨迹，热点定位依据为源码、设备汇编与总量变化。

## 在空闲 gfx938 卡复现

在装好 DTK 的机器上从仓库根目录运行。脚本默认使用设备 3，请先确认该卡空闲。构建脚本保留了原 demo 的编译警告，包括 LDS 指针地址空间转换。每次换新目录，避免覆盖原日志。

```bash
work=$(mktemp -d)
mkdir "$work/demos"
cp v{1..12}.cpp "$work/demos/"
cp -R docs/hcu/tools "$work/"
cd "$work"
bash tools/run.sh build
bash tools/run.sh time
bash tools/run.sh pmc
source /opt/dtk/env.sh
hipcc -std=c++17 --offload-arch=gfx938 -O3 -gline-tables-only --cuda-device-only -S bench.cpp -o bench.s
gzip -c bench.s >bench.s.gz
mkdir short
(cd short && ln -s ../bench bench && sed 's/1769/256/g' ../tools/run.sh >control.sh &&
 bash control.sh time && bash control.sh pmc)
```

复测输出留在工作目录。若要重新生成报告数据，请在仓库副本中用各机的 `raw/`、`short/raw/` 和 `bench.s.gz` 替换对应的 [S1](evidence/S1/) 或 [S3](evidence/S3/) 数据。补采使用相同的 S1 可执行文件，离线脚本会核对哈希。原始样本在各 raw 下的 forward 与 reverse 日志，0 表示 R，1 表示 Z。每类 PMC 目录附 metrics.csv 和 run.log。仓库不分发可执行文件。

## 归档说明

S1、S3、S6、S7 是运行环境代号。公开副本隐去编译器版本中的内部仓库地址，整理了日志末尾的空白。汇编仅供指令分析。计时样本、计数器读数和生成的 CSV 保持原值。[复核记录](acceptance.md)描述采集时的独立复核，包含当时对本地可执行文件所做的检查。

## 增补诊断与复核

[逐类覆盖、归一模型、缺口与异常证据](coverage.md)列出 hipprof 和 rocprof 各自能回答的问题。S1/S3 为主测，S6/S7 为独立补采。每次仅在空闲的目标容器新目录内运行。将原 S1 的 bench 与脚本复制到目录中，核对 SHA256 后执行。S6 的首次试采只用于排错，复现正式数据无需重跑失败组合。

| 用途 | 入口与证据 |
|---|---|
| S6 枚举和格式探测 | [probe.sh](tools/probe.sh) 运行 hipprof 的三种文本导出，保存运行时查询。list-basic.log 和 list-derived.log 以 gzip 归档 |
| S7 五组正式采样 | [extra.sh](tools/extra.sh) 逐组调用 /opt/dtk/rocprofiler/bin/rocprof。每个目录的 input.txt、run.log、out.csv 分别记录请求、执行与结果 |
| 离线重算 | [analyze.py](tools/analyze.py) 生成主测统计，[diagnostics.py](tools/diagnostics.py) 区分常规和读写专项，[extended.py](tools/extended.py) 核验补采、去重并生成跨工具目录 |
| 报告校验 | [tables.py](tools/tables.py) 按相邻版本重建硬件表。带 --check 只校验，不改正文 |

从仓库根目录运行以下命令即可复核归档数据，只需 Python 3 标准库，无需 HCU。时间日志按实际出现顺序逐条匹配 31 轮、两遍、交替副本和 v1 的 11 轮边界。互换 forward 和 reverse 文件名、漏样、伪造标签或非有限时间均会失败。

```bash
cd docs/hcu
python3 -B -m unittest discover -s tools -p 'test_*.py' -v
python3 -B tools/analyze.py
python3 -B tools/tables.py --check
```

原三遍重复项在 passes.csv 逐遍保留，pmc.csv 用常规值和独有读写项，normalized.csv 另存按行页的统计与预测。S7 的 [counters.csv](evidence/S7/counters.csv) 按组分行，非本组字段留空。raw 文件名中的 0 是全随机，1 是零前缀。
