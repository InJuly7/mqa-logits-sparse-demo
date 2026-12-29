"""Recompute local HCU tables. Run with python3 tools/analyze.py from docs/hcu/."""

import csv
import gzip
import hashlib
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

if __package__:
    from . import diagnostics, extended
else:
    import diagnostics
    import extended

VERSIONS = range(1, 13)
ORDERS = ("forward", "reverse")


def schedule(order):
    """Mirror measure.inc including A/A' phase alternation and early v1 exit."""
    versions = VERSIONS if order == "forward" else VERSIONS[::-1]
    for rnd in range(31):
        for sweep in (0, 1):
            for v in versions:
                if rnd < 11 or v != 1:
                    yield rnd, sweep ^ (rnd & 1), v, 1 if v == 1 else 32


def timing(raw, mode, host, pages):
    samples = defaultdict(list)
    checks = {}
    for order in ORDERS:
        log = (raw / f"{order}-{mode}.log").read_text()
        assert ("CU=64 " if host == "S1" else "CU=72 ") in log
        suffix = 576 if mode else pages * 64
        assert (
            f"prefix_tokens={pages * 64 - suffix} random_suffix_tokens={suffix}" in log
        )
        assert len(re.findall("^CHECK ", log, re.M)) == 12
        expected = schedule(order)
        for lineno, line in enumerate(log.splitlines(), 1):
            if line.startswith("CHECK "):
                info = dict(x.split("=") for x in line.split()[1:])
                v = int(info["v"])
                assert int(info["errors"]) == 0
                assert info == checks.setdefault(v, info)
            if line.startswith("TIME "):
                _, rnd, tag, v, calls, us = line.split()
                measured = tuple(map(int, (rnd, tag, v, calls)))
                want = next(expected, None)
                if measured != want or not 0 < float(us) < math.inf:
                    raise ValueError(
                        f"{order}-{mode}.log:{lineno} TIME expected {want}, got {line}"
                    )
                samples[order, int(tag), int(v)].append(float(us))
        if next(expected, None) is not None:
            raise ValueError(f"{order}-{mode}.log TIME series truncated")
    rows = {}
    for v in VERSIONS:
        row = rows[v] = dict(host=host, mode=mode, **checks[v])
        combined = []
        for order in ORDERS:
            a, b = (samples[order, tag, v] for tag in (0, 1))
            assert len(a) == len(b) == (11 if v == 1 else 31)
            combined.extend(a)
            row[order] = median(a)
            row[order + "_copy"] = median(b)
            row[order + "_aa_pct"] = abs(median(b) / median(a) - 1) * 100
            row[order + "_gain_pct"] = (
                (1 - median(a) / rows[v - 1][order]) * 100 if v > 1 else None
            )
        deciles = quantiles(combined, n=10, method="inclusive")
        row.update(us=median(combined), p10=deciles[0], p90=deciles[-1])
        if v > 1:
            row["mean_pct"] = mean(row[o + "_gain_pct"] for o in ORDERS)
            row["noise_pct"] = max(
                rows[j][o + "_aa_pct"] for j in [v - 1, v] for o in ORDERS
            )
            row["stable"] = all(row[o + "_gain_pct"] > row["noise_pct"] for o in ORDERS)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        out.writeheader()
        out.writerows(rows)


def benchmark_source():
    # Recreate the original include layout without duplicating the demo sources.
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "demos").symlink_to(Path("../..").resolve())
        (work / "tools").symlink_to(Path("tools").resolve())
        return subprocess.check_output([sys.executable, "tools/build.py"], cwd=work)


def verify(raw):
    verified = set()
    for line in (raw / "env.log").read_text().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  (demos/v\d+.cpp|tools/\S+|bench.cpp)", line)
        if m:
            name = m[2]
            verified.add(name)
            data = (
                benchmark_source()
                if name == "bench.cpp"
                else Path(name.replace("demos/", "../../")).read_bytes()
            )
            assert hashlib.sha256(data).hexdigest() == m[1], name

    assert len(verified) == 16


def isa(path):
    with gzip.open(path, "rt") as f:
        text = f.read()
    result = {}
    for v in VERSIONS:
        kernel = text.split(f"_ZN5mqa{v:02}6kernelEPKhS1_mPKfmmPKiPfS5_Psi:")[1].split(
            ".Lfunc_end"
        )[0]
        result[v] = Counter(re.findall(r"^\t([a-z]\w+)", kernel, re.M))
    return result


def main():
    if not __debug__:
        raise RuntimeError("Verification needs assertions enabled")
    for host in ("S1", "S3"):
        root = Path("evidence", host)
        verify(root / "raw")
        asm = isa(root / "bench.s.gz")
        write_csv(
            root / "isa.csv",
            [
                {"v": v, **{k: asm[v][k] for k in sorted(set().union(*asm.values()))}}
                for v in VERSIONS
            ],
        )
        for pages in (1769, 256):
            dest = root if pages == 1769 else root / "short"
            times, counts, passes, norms = [], [], [], []
            for mode in (0, 1):
                raw = dest / "raw"
                t = timing(raw, mode, host, pages)
                p, detail = diagnostics.hipprof(raw, mode, t)
                passes.extend(detail)
                for v in VERSIONS:
                    norms.append(diagnostics.normalize(t[v], p[v], pages, asm[v]))
                    assert int(t[v]["grid"]) == (
                        30 * pages if v == 1 else 7680 if v == 2 else 3840
                    )
                    assert int(t[v]["kept"]) == (
                        pages * 64 * 30 - 1815 if not mode else 15465
                    )
                times.extend(t.values())
                counts.extend(p.values())
            write_csv(dest / "passes.csv", passes)
            write_csv(dest / "normalized.csv", norms)
            write_csv(dest / "times.csv", times)
            write_csv(dest / "pmc.csv", counts)
            print(
                host,
                pages,
                "passed",
                sum(bool(r.get("stable") and r["mean_pct"] > 0.5) for r in times),
                "/ 22 comparisons",
            )

    extended.extended(write_csv)


if __name__ == "__main__":
    main()
