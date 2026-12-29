#!/usr/bin/env bash
set -eo pipefail
source /opt/dtk/env.sh
device=${DEVICE:-3}
mkdir -p raw
idle() {
    hy-smi -d "$device" | tee -a raw/status.log | awk -v d="$device" '$1==d && $6=="0%" && $7+0==0{ok=1} END{exit !ok}'
}
if [[ $1 == build ]]; then
    { hipcc --version; cat /opt/dtk/.info/version-dev; hy-smi --showdriverversion
      hy-smi -d "$device" --showclocks; sha256sum "$(command -v hipprof)" demos/v*.cpp tools/{run.sh,build.py,measure.inc}
    } >raw/env.log
    python3 tools/build.py >bench.cpp
    hipcc -std=c++17 --offload-arch=gfx938 -O3 -gline-tables-only bench.cpp -o bench
    sha256sum bench.cpp bench >>raw/env.log
elif [[ $1 == time ]]; then
    for order in forward reverse; do
        for mode in 0 1; do
            idle
            echo "$order $mode"
            ./bench 1769 "$device" "$mode" "$order" >"raw/$order-$mode.log" &
            pid=$!
            while kill -0 "$pid" 2>/dev/null; do
                hy-smi -d "$device" --showclocks | grep 'sclk clock' >>"raw/$order-$mode.clock"
                sleep 1
            done
            wait "$pid"
        done
    done
elif [[ $1 == pmc ]]; then
    for kind in pmc pmc-read pmc-write; do
        for mode in 0 1; do
            idle
            dest=$PWD/raw/$kind-$mode
            mkdir "$dest"
            echo "$kind $mode"
            hipprof --"$kind" --pmc-type 3 --kernel-name mqa -d "$dest" -o "$dest/metrics" \
                "$PWD/bench" 1769 "$device" "$mode" pmc >"$dest/run.log" 2>&1
            test -s "$dest/metrics.csv"
        done
    done
else
    echo 'usage: bash tools/run.sh build|time|pmc' >&2
    exit 1
fi
