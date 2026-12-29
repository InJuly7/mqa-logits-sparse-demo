# gfx938 · 指标覆盖与计数模型

[路线](README.md) · [复现](methods.md) · [58 项逐项定义与工具归属](evidence/catalog.csv) · [S3 三遍](evidence/S3/passes.csv) · [S7 五组](evidence/S7/counters.csv)

**58 个不同的基础事件名**。S1/S3 hipprof 有 26 个，S7 rocprof 有 39 个，重合 7 个。S6 用于工具探测与独立核查。每个 S1/S3 CSV 的 206 列包括 16 个描述字段、4 个时间戳及 186 个硬件列。把 16 或 32 个实例归为同一类后每遍 17 项，三遍取并集。S7 的 TCP 后缀 `_sum` 按运行时公式还原到基础名。设备数、长度、输入、版本、比率、重复遍和 ISA 助记符不计为额外硬件事件。

## 从一版预测下一步

令 L 为每请求页数。R=30L 为行页总数，D=15L 为双行页总数。G=15×256=3840 为双行版 CTA 数。U 为至少有一个非零分数的行页数，本批全随机 U=R，零前缀 U=30×9=270。R 在本文和逐版页中作分母，筛选表里输入标签 R 另指 random。主测 R=53,070，短序列 R=7680。每行页固定覆盖 64 个 token 槽，能比较行分工、grid 和长度不同的版本。1 个行页只有 1–6 个有效 token 的尾页照样计 1。

| 预测对象 | 公式与代码依据 | 可反驳条件 |
|---|---|---|
| VMEM 读 | v1 为 8193R，v2 为 61R。v2 每行页中 Q 16、weight 32、K 8、scale 4、页号 1。v3–6 为 24G+13D，v7–9 为 23G+13D，v10–12 为 23G+10D | 首个页号变标量读才可扣 G。整页 scale 才可再扣 3D。若编译器改变读取宽度，须重验 |
| TA flat 读 | 从 VMEM 读扣除直接进入 LDS 的 K 搬运，v1 扣 0，v2 扣 8R，v3 起扣 8D | 核对 buffer_load_dwordx4 和 TA 差量，不能把所有 VMEM 读当作 flat 请求 |
| VMEM 写与 TA flat 写 | v1 和 v12 为 R+U。v2–8 为 4R+4U−90，末页仅首块有效，30 行各少 3 次。v9–11 为 4R+U | v8→9 应减 3U−90，即 159,120 / 720。v11→12 应减 3R。其他 mask 分布、非整页容量不能照搬 |
| LDS 指令 | v1 为 0。v2 为 48R，每行页 Q 写 16、读 16，K 读 8、置换 8。v3 起为 24D，K 读 8、置换 16 | 直接搬入 LDS 的 K 读按 VMEM 计，不能再算一遍 ds_write |
| FP8 MMOP | v1 预期 0，v2 每行页 32，v3 起每双行页 64，即 32R。长短各为 1,698,240、245,760 | S7 同遍核对 SQ_INSTS_MMOP_FP8 与总 MMOP，区别于普通 FP32 FMA 和静态函数计数 |

[模型校验](tools/diagnostics.py)覆盖两机、双输入、两长度、12 版共 96 行。每行逐项核对读、写、LDS 与 TA。对应 [S1](evidence/S1/normalized.csv)、[S3](evidence/S3/normalized.csv)、[S1 短](evidence/S1/short/normalized.csv)、[S3 短](evidence/S3/short/normalized.csv)。这些是由工作分配与 ISA 重建的可复查预测，未事先登记。独立耗时始终另测。

## 逐类覆盖

下表“可查”是 DTK 在 gfx938 上列出的同前缀基础名数，包含保留位、修饰符、限定模式与不相关事件。实际可用性看输出与数值核验，不把目录总量当作报告覆盖率。每个逐版页展开证据可见全部 58 个基础事件在该版的数值，重复项按所列遍归属。每个长序列输入在 S1、S3 各取三遍，S7 五组各一遍，S7 不提供独立性能排名。

| 类别 | 原始可查 / 去重实采 | 展示和原始字段 | 缺口、边界与原因 |
|---|---:|---|---|
| GRBM 窗口 | 54 / 2 | COUNT、GUI_ACTIVE，全量在 S3 常规表，S7 lanes 同组保留 ACTIVE | 窗口活跃不能推出 CU 使用率，未报告此比值 |
| SQ 计算、调度、指令和等待 | 208 / 30 | S3 的 8 项 SQ 加 S7 新增 22 项。包括 MMOP、FP8、SALU、SMEM、分支、VALU lane、WAVES、READY、BUSY_CU、VM/LGKM、各 pipe 等待和重放 | LEVEL_WAVES 要按顺序配 ACCUM_PREV，现有导出没有验证配对与缩放。未给出动态 occupancy、逐 CU 尾部或逐 PC stall |
| TA 请求与活动 | 119 / 3 | flat 读写 wave、TA_TA_BUSY，16 个实例求和，逐行页列出 | 常规 busy 非零实例数 S1 为 8、S3 为 9。未证明实例对应具体 CU。运行时注明不支持窗口限定 |
| TCP 访问、延迟、反压 | 85 / 7 | S3 TCP_TCP_TA_DATA_STALL_CYCLES。S7 访问、读写请求、读请求延迟、wave 延迟与状态读，六个 sum 都只计一次 | 读延迟、wave 延迟和停顿有非窗口计数，受其他活动影响。无 K 独占命中率 |
| TCC 与外部读写 | 275 / 12 | S3 常规 HIT、MISS、两路 WRREQ_STALL，读写专项各 4 项。命中、未命中同时给绝对量和每行页量 | 没有独立显存总线流量校准，给 DTK 事务模型。无实测峰值带宽百分比 |
| SQC 指令与标量缓存 | 118 / 4 | S7 front 同遍 ICACHE、DCACHE 的命中和请求原数与比率 | 标量数据命中率不能代替 TCP 或 TCC。缺失逐地址来源 |
| ISA 和资源 | 独立证据 | S1/S3 的 [ISA](evidence/S3/isa.csv)、VGPR、SGPR、scratch、LDS、CTA 上限、grid 与分工 | 汇编含静态分支和展开，静态次数无法给出动态等待时长 |
| 计时和统计 | 独立证据 | [两机双序分布](screening.md)、P10–P90、A/A、有效点积吞吐。采样时钟在 raw 的 .clock | 没有逐 launch 同步频率和多次独立 PMC 置信区间。profiling 时间戳未用于节时 |

**零值检查**　全部正式样本中 10 项始终为零。SQ_INSTS_FLAT_LDS_ONLY、SQ_INSTS_VMEM_REPLAY、SQ_WAIT_BARRIER、TCC_EA_RDREQ_32B、TCC_EA_WRREQ_STALL，以及 EA1 的两种读、两种写和写停顿。保留为 0。FLAT_LDS_ONLY 有 EARLY_TA_DONE 适用条件，EA1 路由也未单独验证，不能从零推导硬件能力。SQ_INSTS_VALU_FMA_F32 在 packed 版本可为 0，此时要看 v_pk_fma_f32。

## 分母与交叉验证

- **等待**　SQ_WAIT_CNT_VM、LGKM 和 ANY 观测计数器依赖。SQ_WAIT_INST_* 观测发射等待。运行时描述给出 4 周期单位，逐页保留原计数除以 R，不乘 4 后除以墙钟。以 S7 v12 全随机为例，4×WAIT_CNT_ANY 大约 6870 万，4×WAIT_INST_ANY 大约 1.45 亿，两者不可相加，后者已超过 WAVE_CYCLES 6959 万。ready 仅用同组 WAVE_READY / WAVE_CYCLES。SQ_BUSY_CU_CYCLES 保留原始 quad-cycle。
- **访存**　S3 每次 launch 对所有实例求和。TCC 命中率为 HIT/(HIT+MISS)。外部读模型 B 为两路各 64×RDREQ−32×RDREQ_32B 之和，写模型 B 为两路各 32×(WRREQ+WRREQ_64B) 之和，分别来自同一个读或写专项。逻辑输出字节、缓存事务估计与物理 HBM 字节分开。读写模型不相加算带宽。
- **S7 同遍派生**　waits 组 TCP 命中模型为 1−(TCC_READ_REQ+TCC_WRITE_REQ)/TOTAL_CACHE_ACCESSES，读延迟为 TCP_TCC_READ_REQ_LATENCY/TCP_TCC_READ_REQ。pipes 组 wave 延迟为 TCP_TCP_LATENCY/TCP_TA_TCP_STATE_READ。front 组按 SQC 各自 HITS/REQ。lanes 组 VALU 活跃 lane 为 SQ_THREAD_CYCLES_VALU/(64×SQ_ACTIVE_INST_VALU)。依据 [DTK 派生公式](evidence/S6/probe/list-derived.log.gz)，分母为 0 显示 N/A。
- **反证**　S3 v11→12 随机的 VMEM 写少 159,210，TCP→TA 停顿/R 从 47.79 降至 24.02，但外部写模型约 14.114 → 14.124 MB。TCC 命中率 65.10% → 63.68%，同时未命中数 853,802 → 829,292。比率下降不能证明取数压力增加。v12 同输入三遍的 LDS 发射等待为 480,032、464,967、489,558，小变化不宜单次定论。

## 探测与异常留证

1. **S6 · 工具目录**　[环境](evidence/S6/probe/environment.log)中的 XML 未显式列出 gfx938。实际 [rocprof 基础清单](evidence/S6/probe/list-basic.log.gz)和[派生清单](evidence/S6/probe/list-derived.log.gz)每个 agent 各列 1645 与 297 个名称，含保留名。列表命令末尾显示 0 contexts、exit=1，清单仅用于发现和释义。另存 [hipprof 帮助](evidence/S6/probe/hipprof.log)、[rocprof 使用提示](evidence/S6/probe/rocprof.log)、[v2 选项](evidence/S6/probe/rocprofv2.log)。
2. **S6 · 输出格式**　同一 S1 二进制另跑两种输入的 hipprof type [0](evidence/S6/probe/type0-0/metrics.txt)、[1](evidence/S6/probe/type1-0/metrics.txt)、[2](evidence/S6/probe/type2-0/metrics.txt)，前两项是派生标签，第三项是基础事件文本。未当成新增实测事件，也未用工具 Gflops 代替有效点积吞吐。
3. **S6 · 隔离试采**　[首次混组](evidence/S6/extra/issue-1769-0/run.log)及[减组](evidence/S6/extra/dispatch-1769-0/run.log)创建上下文失败。[lanes](evidence/S6/extra/lanes-1769-0/out.csv) v1 为 76,228 waves、1,217,724 次写，预期 53,070 与 106,140。[空闲检查](evidence/S6/extra/idle.log)后续发现显存占用。整个 extra 目录排除。重新检查空闲后仅[单独 math 组](evidence/S6/math-check.csv)完成 12 条核验，再次发现占用即停。这组只作独立核查，未与别批合并。
4. **S7 · 正式补采**　[原组合超硬件上限](evidence/S7/overflow/run.log)，根据工具提示把 SQC 拆到 front。[环境与二进制摘要](evidence/S7/verified/environment.log)匹配 [S1 构建](evidence/S1/raw/env.log)。[每遍前检查空闲](evidence/S7/verified/idle.log)。五组 × 两长度 × 双输入 × 12 版 = 240 条。每组核对符号、输入、资源、grid、wave 和确定性指令。设备 3 对应拓扑 Node 5，rocprof 表中 gpu-id 为 5。每版过滤前先发五次暖机，目标 Index 为 6v−1。与 hipprof 过滤后的 Index=v−1 不混用。失败组保留，不补接 S6 数据。
