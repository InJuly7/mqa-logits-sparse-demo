"""HCU event families. A vector of instances is one event, not N metrics."""

from collections import Counter
import csv

SCALARS = """GRBM_COUNT GRBM_GUI_ACTIVE SQ_ACTIVE_INST_VALU SQ_INSTS_FLAT_LDS_ONLY
SQ_INSTS_LDS SQ_INSTS_VALU SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR SQ_LDS_BANK_CONFLICT
SQ_WAIT_INST_LDS""".split()
TA = "TA_TA_BUSY TCP_TCP_TA_DATA_STALL_CYCLES".split()
TCC = {
    "pmc": "TCC_EA_WRREQ_STALL TCC_EA1_WRREQ_STALL TCC_HIT TCC_MISS",
    "pmc-read": "TCC_EA_RDREQ TCC_EA_RDREQ_32B TCC_EA1_RDREQ TCC_EA1_RDREQ_32B",
    "pmc-write": "TCC_EA_WRREQ TCC_EA_WRREQ_64B TCC_EA1_WRREQ TCC_EA1_WRREQ_64B",
}


def schema(kind):
    waves = (
        "TA_FLAT_WRITE_WAVEFRONTS" if kind == "pmc-write" else "TA_FLAT_READ_WAVEFRONTS"
    )
    return {
        **dict.fromkeys(SCALARS, 1),
        **dict.fromkeys(TA + [waves], 16),
        **dict.fromkeys(TCC[kind].split(), 32),
    }


def counters(rec, kind):
    actual = Counter(key.split("[")[0] for key in list(rec)[16:-4])
    assert actual == schema(kind), (actual, kind)
    result = {}
    for key, n in schema(kind).items():
        if n == 1:
            result[key] = int(rec[key])
        else:
            values = [int(rec[f"{key}[{i}]"]) for i in range(n)]
            result[key] = sum(values)
            if key in TA:
                result[key + "_max"] = max(values)
                result[key + "_nonzero"] = sum(x > 0 for x in values)
    if kind == "pmc":
        result["hit_pct"] = ratio(
            100 * result["TCC_HIT"], result["TCC_HIT"] + result["TCC_MISS"]
        )
    else:
        rd = kind == "pmc-read"
        size = 0
        for port in ("TCC_EA", "TCC_EA1"):
            # DTK FETCH_SIZE / WRITE_SIZE expressions, without the KiB conversion.
            if rd:
                size += 64 * result[port + "_RDREQ"] - 32 * result[port + "_RDREQ_32B"]
            else:
                size += 32 * (result[port + "_WRREQ"] + result[port + "_WRREQ_64B"])
        result["read_bytes_model" if rd else "write_bytes_model"] = size
    return result


def ratio(a, b):
    return a / b if b else None


def validate_pmc(path, times, kind, mode):
    text = (path / "run.log").read_text()
    pages = 256 if "short" in path.parts else 1769
    host = times[1]["host"]
    assert f" {pages} 3 {mode} pmc" in text and "HIP_PROF:finish" in text
    assert ("BW1102" if host == "S3" else "BW1101") in text
    assert f"prefix_tokens={pages * 64 - 576 if mode else 0} " in text
    with (path / "metrics.csv").open() as f:
        reader = csv.DictReader(f)
        assert len(set(reader.fieldnames)) == len(reader.fieldnames) == 206
        data = list(reader)
    assert len(data) == 12
    for v, rec in enumerate(data, 1):
        assert rec["KernelName"] == f"_ZN5mqa{v:02}6kernelEPKhS1_mPKfmmPKiPfS5_Psi"
        assert int(rec["Index"]) == v - 1 and rec["gpu-id"] == "3"
        assert int(rec["grd"]) == 64 * int(times[v]["grid"])
        assert rec["wave_size"] == rec["wgr"] == times[v]["block"] == "64"
        assert rec["lds"] == times[v]["lds"] and rec["scr"] == "0"
        assert int(rec["BeginNs"]) <= int(rec["EndNs"])
        yield v, rec, counters(rec, kind)


def hipprof(raw, mode, times):
    summary, passes = {}, []
    for kind in TCC:
        for v, rec, d in validate_pmc(raw / f"{kind}-{mode}", times, kind, mode):
            row = summary.setdefault(v, dict(v=v, mode=mode))
            passes.append(dict(v=v, mode=mode, kind=kind, **d))
            for k in ("sgpr", "arch_vgpr", "grd", "wgr", "scr", "lds"):
                assert row.setdefault(k, int(rec[k])) == int(rec[k])
            for k in (
                "SQ_INSTS_VALU",
                "SQ_INSTS_VMEM_RD",
                "SQ_INSTS_VMEM_WR",
                "SQ_INSTS_LDS",
            ):
                assert row.setdefault(k, d[k]) == d[k], (raw, v, k)
            # The first pass owns repeated events. No averaging across replays.
            for k, value in d.items():
                row.setdefault(k, value)
    return summary, passes


def predict(v, pages, mode):
    R, D, G = 30 * pages, 15 * pages, 3840
    U = 270 if mode else R
    rd = (
        8193 * R
        if v == 1
        else 61 * R
        if v == 2
        else (24 - int(v >= 7)) * G + (13 - 3 * int(v >= 10)) * D
    )
    wr = R + U if v in (1, 12) else 4 * R + (4 * U - 90 if v <= 8 else U)
    lds = 0 if v == 1 else 48 * R if v == 2 else 24 * D
    return dict(
        SQ_INSTS_VMEM_RD=rd,
        SQ_INSTS_VMEM_WR=wr,
        SQ_INSTS_LDS=lds,
        TA_FLAT_READ_WAVEFRONTS=rd - (0 if v == 1 else 8 * R if v == 2 else 8 * D),
        TA_FLAT_WRITE_WAVEFRONTS=wr,
    )


def normalize(t, p, pages, asm):
    v = int(t["v"])
    R = pages * 30
    cu = 64 if t["host"] == "S1" else 72
    grid = int(t["grid"])
    row = dict(
        host=t["host"],
        mode=t["mode"],
        pages=pages,
        v=v,
        row_pages=R,
        cta_per_cu=grid / cu,
        iterations_per_cta=(R if v <= 2 else R / 2) / grid,
        capacity_batches=grid / (cu * int(t["limit"])),
        p90_p10_pct=100 * (t["p90"] - t["p10"]) / t["us"],
        valid_dot_tflops=(64 * R - 1815) * 8192 / t["us"] / 1e6,
    )
    for k, value in predict(v, pages, t["mode"]).items():
        row[k + "_predicted"] = value
        assert value == p[k], (t["host"], pages, t["mode"], v, k, value, p[k])
    for key in sorted(set().union(*(schema(kind) for kind in TCC))):
        row[key + "_per_R"] = p[key] / R
    row["wait_per_lds"] = ratio(p["SQ_WAIT_INST_LDS"], p["SQ_INSTS_LDS"])
    row["conflict_per_lds"] = ratio(p["SQ_LDS_BANK_CONFLICT"], p["SQ_INSTS_LDS"])
    row["read_bytes_per_R"] = p["read_bytes_model"] / R
    row["write_bytes_per_R"] = p["write_bytes_model"] / R
    row["static_v_ops"] = sum(n for name, n in asm.items() if name.startswith("v_"))
    return row
