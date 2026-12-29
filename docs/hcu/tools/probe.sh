#!/usr/bin/env bash
# Run from a fresh directory containing the archived bench and this script.
set -eo pipefail
source /opt/dtk/env.sh
mkdir -p probe
cd probe
idle() {
    hy-smi | tee -a idle.log | awk '$1~/^[0-7]$/ && $6=="0%" && $7+0==0{ok++} END{exit ok!=8}'
}
idle
base=/opt/dtk/rocprofiler
export PATH="$base/bin:$PATH"
{
    cat /opt/dtk/.info/version-dev; echo
    hipcc --version
    hy-smi --showdriverversion
    hy-smi --showclocks -d 3
    sha256sum ../bench "$(command -v hipprof)" "$base"/lib/rocprofiler/*xml
    ls /opt/dtk/bin | grep -iE 'prof|trace|pmc|counter|analy|perf'
    grep -HE '^<gfx[0-9]+[a-z]?([> ]|_expr)' "$base"/lib/rocprofiler/*xml
} >environment.log
capture() {
    name=$1; shift
    echo "$*" >"$name.log"
    timeout 30 "$@" >>"$name.log" 2>&1 && rc=0 || rc=$?
    echo "exit=$rc" >>"$name.log"
}
capture hipprof hipprof --help
capture rocprof rocprof --help
capture rocprofv2 rocprofv2 --help
for what in basic derived; do
    idle
    capture "list-$what" rocprof "--list-$what"
done
for mode in 0 1; do
    for type in 0 1 2; do
        idle
        dest="$PWD/type$type-$mode"
        mkdir "$dest"
        capture "type$type-$mode/run" hipprof --pmc --pmc-type "$type" --kernel-name mqa -d "$dest" -o "$dest/metrics" "$PWD/../bench" 1769 3 "$mode" pmc
    done
done
