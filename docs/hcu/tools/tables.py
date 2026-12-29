"""Render only the evidence section in each page. Preserve the authored analysis."""

import argparse
import csv
from pathlib import Path

BASE = Path("evidence")


def records(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))


def indexed(name):
    return {(int(r["v"]), int(r.get("mode", 0))): r for r in records(name)}


def pair(source, v, key, scale=1, digits=0):
    values = []
    for mode in range(2):
        r = source[v, mode]
        value = r[key]
        if value == "":
            values.append("N/A")
        else:
            number = float(value) / scale
            s = f"{number:,.{digits}f}"
            if number and float(s.replace(",", "")) == 0:
                s = f"{number:.3g}"
            values.append(s)
    return values[0] if values[0] == values[1] else " / ".join(values)


def render(v, p, n, t, a, e):
    versions = range(max(1, v - 1), min(12, v + 1) + 1)
    lines = [
        "## HCU 指标分解",
        "",
        "双值按全随机 / 零前缀排列，单值为显示精度下相同。主表用 1769 页，R = 53,070 行页。每 R 指总量除以 R。等待保留原始计数单位。[口径、覆盖与缺项](../coverage.md) · [原始事件定义](../evidence/catalog.csv)",
    ]

    def table(title):
        lines.extend(
            [
                "",
                title,
                "",
                "| 指标 | "
                + " | ".join(
                    f"**v{i}**" if i == v else f"[v{i}](v{i}.md)" for i in versions
                )
                + " |",
                "|---|" + "---:|" * len(versions),
            ]
        )

    def row(name, source, key, scale=1, places=0):
        cells = []
        for i in versions:
            val = pair(source, i, key, scale, places)
            cells.append(f"**{val}**" if i == v else val)
        lines.append("| " + name + " | " + " | ".join(cells) + " |")

    def fold(title):
        lines.extend(["", "<details>", f"<summary>{title}</summary>"])

    def end():
        lines.extend(["", "</details>"])

    table("### S3 · 每行页工作量与发射")
    for name, key in [
        ("VALU 指令", "SQ_INSTS_VALU"),
        ("VMEM 读", "SQ_INSTS_VMEM_RD"),
        ("VMEM 写", "SQ_INSTS_VMEM_WR"),
        ("TA flat 读 wave", "TA_FLAT_READ_WAVEFRONTS"),
        ("TA flat 写 wave", "TA_FLAT_WRITE_WAVEFRONTS"),
        ("LDS 指令", "SQ_INSTS_LDS"),
        ("LDS 冲突", "SQ_LDS_BANK_CONFLICT"),
        ("LDS 发射等待", "SQ_WAIT_INST_LDS"),
        ("TA busy 实例和", "TA_TA_BUSY"),
        ("TCP→TA 数据停顿实例和", "TCP_TCP_TA_DATA_STALL_CYCLES"),
        ("TCC 命中", "TCC_HIT"),
        ("TCC 未命中", "TCC_MISS"),
    ]:
        row(name + " / R", n, key + "_per_R", 1, 3)
    row("L2 命中率 %", p, "hit_pct", 1, 2)
    row("外部读模型 B / R", n, "read_bytes_per_R", 1, 2)
    row("外部写模型 B / R", n, "write_bytes_per_R", 1, 2)
    row("独立耗时 (P90−P10) / 中位数 %", n, "p90_p10_pct", 1, 3)
    fold("S3 · 常规、读专项、写专项的实采计数")
    for label, keys in [
        (
            "常规",
            "GRBM_COUNT GRBM_GUI_ACTIVE SQ_ACTIVE_INST_VALU SQ_INSTS_VALU SQ_INSTS_LDS SQ_INSTS_FLAT_LDS_ONLY SQ_LDS_BANK_CONFLICT SQ_WAIT_INST_LDS SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR TA_FLAT_READ_WAVEFRONTS TA_TA_BUSY TCP_TCP_TA_DATA_STALL_CYCLES TCC_HIT TCC_MISS TCC_EA_WRREQ_STALL TCC_EA1_WRREQ_STALL",
        ),
        ("读专项", "TCC_EA_RDREQ TCC_EA_RDREQ_32B TCC_EA1_RDREQ TCC_EA1_RDREQ_32B"),
        (
            "写专项",
            "TA_FLAT_WRITE_WAVEFRONTS TCC_EA_WRREQ TCC_EA_WRREQ_64B TCC_EA1_WRREQ TCC_EA1_WRREQ_64B",
        ),
    ]:
        table("**" + label + " · 每次 launch，数组求和**")
        for key in keys.split():
            row(key, p, key)
    lines += [
        "",
        "[三遍逐条数据](../evidence/S3/passes.csv) · [归一与模型](../evidence/S3/normalized.csv)。TA、TCP 实例和不是整核周期，GRBM 不代表 CU 利用率。",
    ]
    end()
    fold("S3 · 静态 ISA 与资源上限")
    table("**函数体内的指令条数，包含未走分支**")
    for key in "global_load_sbyte global_load_dword global_load_dwordx4 buffer_load_dwordx4 ds_write_b128 ds_read_b128 v_mmac_f32_16x16x32_fp8_fp8 v_fmac_f32_e32 v_fma_f32 v_pk_fma_f32 v_pk_add_f32 v_mbcnt_lo_u32_b32 v_mbcnt_hi_u32_b32 ds_bpermute_b32 v_mul_f32_e32 global_store_dword global_store_dwordx2 global_store_short global_store_short_d16_hi s_waitcnt".split():
        if any(int(a[j, 0][key]) for j in versions):
            row(key, a, key)
    table("**启动和资源**")
    for name, key in [
        ("CTA 数", "grid"),
        ("VGPR / 线程", "vgpr"),
        ("LDS B / CTA", "lds"),
        ("CTA/CU 资源上限", "limit"),
    ]:
        row(name, t, key)
    row("arch_vgpr", p, "arch_vgpr")
    row("SGPR", p, "sgpr")
    row("scratch", p, "scr")
    row("CTA / CU 均分", n, "cta_per_cu", 1, 2)
    row("工作页 / CTA", n, "iterations_per_cta", 1, 2)
    row("CTA 数 / 全卡驻留上限", n, "capacity_batches", 1, 2)
    lines += [
        "",
        "[汇编计数](../evidence/S3/isa.csv) · [含行号的设备汇编](../evidence/S3/bench.s.gz)。工作页指单行页或双行页。资源上限不能替代实测驻留。",
    ]
    end()
    table("### S7 · 独立补采的计算、调度和等待")
    for key in ["SQ_WAVES", "SQ_INSTS_MMOP_FP8"]:
        row(key, e, key)
    for key in "SQ_INSTS_SALU SQ_INSTS_SMEM SQ_INSTS_BRANCH SQ_WAIT_CNT_VM SQ_WAIT_CNT_LGKM SQ_WAIT_INST_VMEM SQ_WAIT_INST_VALU SQ_WAIT_INST_LDS SQ_WAIT_INST_SCA".split():
        row(key + " / R", e, key, 53070, 2)
    for name, key in [
        ("ready wave-cycle %", "ready_pct"),
        ("VALU 活跃 lane %", "valu_lane_pct"),
        ("TCP 命中模型 %", "tcp_hit_pct"),
        ("TCP→TCC 每读请求延迟计数", "tcp_to_tcc_read"),
    ]:
        row(name, e, key, 1, 2)
    fold("S7 · 五组原始计数及同组派生值")
    for label, keys in [
        (
            "math",
            "SQ_WAVES SQ_INSTS_MMOP SQ_INSTS_MMOP_FP8 SQ_ACTIVE_INST_MMOP SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_SMEM SQ_INSTS_BRANCH",
        ),
        (
            "waits",
            "SQ_WAVE_CYCLES SQ_WAVE_READY SQ_WAIT_CNT_VM SQ_WAIT_CNT_LGKM SQ_WAIT_CNT_ANY SQ_WAIT_BARRIER TCP_TOTAL_CACHE_ACCESSES_sum TCP_TCC_READ_REQ_sum TCP_TCC_WRITE_REQ_sum TCP_TCC_READ_REQ_LATENCY_sum",
        ),
        (
            "pipes",
            "SQ_WAIT_INST_VMEM SQ_WAIT_INST_VALU SQ_WAIT_INST_LDS SQ_WAIT_INST_SCA SQ_WAIT_INST_ANY SQ_VALU_DEP_STALL TCP_TCP_LATENCY_sum TCP_TA_TCP_STATE_READ_sum",
        ),
        (
            "front",
            "SQ_INSTS_VMEM_REPLAY SQC_ICACHE_HITS SQC_ICACHE_REQ SQC_DCACHE_HITS SQC_DCACHE_REQ",
        ),
        (
            "lanes",
            "GRBM_GUI_ACTIVE SQ_ACTIVE_INST_VALU SQ_THREAD_CYCLES_VALU SQ_INSTS_VALU_FMA_F32 SQ_BUSY_CU_CYCLES SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR SQ_INSTS_LDS",
        ),
    ]:
        table(f"**{label} · 每次 launch**")
        for key in keys.split():
            row(key, e, key)
        if label == "pipes":
            row("TCP 每 wave 延迟计数", e, "tcp_wave_latency", 1, 2)
        if label == "front":
            row("SQC 指令命中 %", e, "ICACHE_hit_pct", 1, 3)
            row("SQC 数据命中 %", e, "DCACHE_hit_pct", 1, 3)
    lines += [
        "",
        "[五组 CSV 与同遍派生](../evidence/S7/counters.csv) · [原始目录](../evidence/S7/verified/)。每组单独启动，禁止将各等待相加或按墙钟百分比解释。",
    ]
    end()
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    p, n, t = (indexed("S3/" + x + ".csv") for x in ("pmc", "normalized", "times"))
    a = {(int(r["v"]), m): r for r in records("S3/isa.csv") for m in (0, 1)}
    e = {}
    for r in records("S7/counters.csv"):
        if r["pages"] == "1769":
            d = e.setdefault((int(r["v"]), int(r["mode"])), {})
            for key, value in r.items():
                if value and key != "group":
                    assert d.setdefault(key, value) == value
    for v in range(1, 13):
        path = Path(f"reports/v{v}.md")
        src = path.read_text()
        prefix = src.split("## HCU 指标分解")[0]
        assert prefix.split("\n## ")[1].startswith("建议的优化方向\n")
        suffix = (
            "<details>\n<summary>复现与覆盖"
            + src.split("<details>\n<summary>复现与覆盖")[1]
        )
        page = prefix + render(v, p, n, t, a, e) + "\n\n" + suffix
        if args.check:
            assert page == src, path
        else:
            path.write_text(page)
    print("Verified 12 tables" if args.check else "Rendered 12 tables")


if __name__ == "__main__":
    main()
