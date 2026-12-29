"""Audit the separate rocprof capture. Never fill gaps from the S6 pilot."""

import csv
import gzip
import re
from pathlib import Path

if __package__:
    from .diagnostics import schema, TCC, predict, ratio
else:
    from diagnostics import schema, TCC, predict, ratio

ROOT = Path("evidence")
GROUPS = ("math", "waits", "pipes", "front", "lanes")


def catalog():
    catalogs = {}
    for variant in ("basic", "derived"):
        with gzip.open(ROOT / f"S6/probe/list-{variant}.log.gz", "rt") as stream:
            text = stream.read()
        # Runtime output repeats its catalog for all eight agents.
        rows = re.findall(
            r"^  gpu-agent5 : (\w+)(?:\[.*?\])? : (.*)\n +(.+)", text, re.M
        )
        catalogs[variant] = {k: (desc, formula) for k, desc, formula in rows}
    return catalogs


def validate(r, v, pages, mode, reference):
    assert int(r["Index"]) == 6 * v - 1
    assert r["KernelName"].startswith(f"mqa{v:02}::kernel(")
    assert int(r["gpu-id"]) == 5 and r["wgr"] == r["wave_size"] == "64"
    grid = 30 * pages if v == 1 else 7680 if v == 2 else 3840
    assert int(r["grd"]) == 64 * grid
    assert all(r[k] == reference[k] for k in ("lds", "scr", "sgpr", "arch_vgpr"))
    mmop = 0 if v == 1 else 32 * 30 * pages
    expected = dict(
        SQ_WAVES=grid,
        SQ_INSTS_MMOP=mmop,
        SQ_INSTS_MMOP_FP8=mmop,
        SQ_ACTIVE_INST_MMOP=2 * mmop,
        SQ_INSTS_VALU=int(reference["SQ_INSTS_VALU"]),
        SQ_ACTIVE_INST_VALU=int(reference["SQ_ACTIVE_INST_VALU"]),
        **predict(v, pages, mode),
    )
    assert "SQ_WAVES" in r and ("SQ_INSTS_VMEM_WR" in r or "SQ_INSTS_MMOP_FP8" in r)
    for k, val in expected.items():
        if k in r and int(r[k]) != val:
            raise ValueError(f"v{v} {k}: expected {val}, got {r[k]}")


def derive(group, x):
    if group == "waits":
        return dict(
            ready_pct=ratio(100 * x["SQ_WAVE_READY"], x["SQ_WAVE_CYCLES"]),
            tcp_hit_pct=ratio(
                100
                * (
                    x["TCP_TOTAL_CACHE_ACCESSES_sum"]
                    - x["TCP_TCC_READ_REQ_sum"]
                    - x["TCP_TCC_WRITE_REQ_sum"]
                ),
                x["TCP_TOTAL_CACHE_ACCESSES_sum"],
            ),
            tcp_to_tcc_read=ratio(
                x["TCP_TCC_READ_REQ_LATENCY_sum"], x["TCP_TCC_READ_REQ_sum"]
            ),
        )
    if group == "pipes":
        return dict(
            tcp_wave_latency=ratio(
                x["TCP_TCP_LATENCY_sum"], x["TCP_TA_TCP_STATE_READ_sum"]
            )
        )
    if group == "front":
        return {
            k + "_hit_pct": ratio(100 * x[f"SQC_{k}_HITS"], x[f"SQC_{k}_REQ"])
            for k in ["ICACHE", "DCACHE"]
        }
    if group == "lanes":
        return dict(
            valu_lane_pct=ratio(
                100 * x["SQ_THREAD_CYCLES_VALU"], 64 * x["SQ_ACTIVE_INST_VALU"]
            )
        )
    return {}


def audit_group(path, group, pages, mode, refs):
    log = (path / "run.log").read_text()
    assert f'"{pages}" "3" "{mode}" "pmc"' in log and "12 contexts collected" in log
    assert "BW1101" in log and "CU=64" in log and "gfx938" in log
    keys = (path / "input.txt").read_text().splitlines()[0].split()[1:]
    with (path / "out.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12 and set(list(rows[0])[17:]) == set(keys)
    table = []
    for v, r in enumerate(rows, 1):
        validate(r, v, pages, mode, refs[mode, v])
        x = {k: int(float(r[k])) for k in keys}
        table.append(
            dict(
                host=path.parents[1].name,
                pages=pages,
                mode=mode,
                v=v,
                group=group,
                **x,
                **derive(group, x),
            )
        )
    return table


def extended(write_csv):
    families = set().union(*(schema(k) for k in TCC))
    cat = catalog()
    assert len(families) == 26 and families <= set(cat["basic"])
    s1_hash = (ROOT / "S1/raw/env.log").read_text().splitlines()[-1].split()[0]
    for env in ("S6/probe/environment.log", "S7/verified/environment.log"):
        assert s1_hash in (ROOT / env).read_text()
    evidence = []
    extra = set()
    for pages in [1769, 256]:
        folder = ROOT / "S1" if pages == 1769 else ROOT / "S1/short"
        with (folder / "pmc.csv").open() as f:
            refs = {(int(r["mode"]), int(r["v"])): r for r in csv.DictReader(f)}
        if pages == 1769:
            # This second S6 run has guards but was stopped after one pass.
            data = audit_group(ROOT / "S6/verified/math-1769-0", "math", pages, 0, refs)
            write_csv(ROOT / "S6/math-check.csv", data)
        for mode in [0, 1]:
            for g in GROUPS:
                path = ROOT / f"S7/verified/{g}-{pages}-{mode}"
                evidence.extend(audit_group(path, g, pages, mode, refs))
                for key in (path / "input.txt").read_text().splitlines()[0].split()[1:]:
                    base = key.removesuffix("_sum")
                    if key != base:
                        assert f"sum({base},16)" in cat["derived"][key][1]
                    assert base in cat["basic"]
                    extra.add(base)
    write_csv(ROOT / "S7/counters.csv", evidence)
    print(
        "S7",
        len(evidence),
        "accepted. Hardware families: hipprof",
        len(families),
        "rocprof",
        len(extra),
        "overlap",
        len(extra & families),
    )
    values = {key: [] for key in families | extra}
    for file in ROOT.glob("S[13]/**/passes.csv"):
        with file.open() as f:
            for row in csv.DictReader(f):
                for key in families:
                    if row.get(key):
                        values[key].append(int(row[key]))
    for row in evidence:
        for k, val in row.items():
            base = k.removesuffix("_sum")
            if base in values:
                values[base].append(val)
    assert all(values.values()) and len(values) == 58
    print("All-zero events:", sum(not any(xs) for xs in values.values()))
    write_csv(
        ROOT / "catalog.csv",
        [
            dict(
                name=k,
                hipprof=k in families,
                rocprof=k in extra,
                all_zero=not any(values[k]),
                description=cat["basic"][k][0],
                limit=cat["basic"][k][1],
            )
            for k in sorted(families | extra)
        ],
    )
