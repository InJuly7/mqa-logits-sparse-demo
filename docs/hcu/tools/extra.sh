#!/usr/bin/env bash
# DTK 26.04.1 on idle 64 CU gfx938. Archive one input file and CSV per pass.
set -eo pipefail
source /opt/dtk/env.sh
ulimit -c 0
export PATH=/opt/dtk/rocprofiler/bin:$PATH
mkdir -p verified
bench="$PWD/bench"
cd verified
{ cat /opt/dtk/.info/version-dev; echo; hipcc --version; hy-smi --showdriverversion; hy-smi -d 3 --showclocks; sha256sum "$bench" "$(command -v rocprof)" "$(command -v hipprof)"; rocminfo | grep -E "^Agent |^  (Name|Marketing Name|Node|BDFID|Compute Unit):"; } >environment.log
run_pass() {
    local dest="$PWD/$1-$2-$3" events="$4"
    [[ ! -e "$dest/out.csv" ]] || return 0
    hy-smi | tee -a idle.log | awk '$1~/^[0-7]$/ && $6=="0%" && $7+0==0{ok++} END{exit ok!=8}'
    mkdir "$dest"
    printf 'pmc: %s\nkernel: mqa\n' "$events" >"$dest/input.txt"
    echo "$dest"
    (cd "$dest" && timeout 45 rocprof -i input.txt -d "$dest/tmp" -o "$dest/out.csv" "$bench" "$2" 3 "$3" pmc >run.log 2>&1)
    test "$(wc -l <"$dest/out.csv")" = 13
}
for pages in 1769 256; do
    for mode in 0 1; do
        run_pass math "$pages" "$mode" 'SQ_WAVES SQ_INSTS_MMOP SQ_INSTS_MMOP_FP8 SQ_ACTIVE_INST_MMOP SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_SMEM SQ_INSTS_BRANCH'
        run_pass waits "$pages" "$mode" 'SQ_WAVES SQ_WAVE_CYCLES SQ_WAVE_READY SQ_WAIT_CNT_VM SQ_WAIT_CNT_LGKM SQ_WAIT_CNT_ANY SQ_WAIT_BARRIER SQ_INSTS_VMEM_WR TCP_TOTAL_CACHE_ACCESSES_sum TCP_TCC_READ_REQ_sum TCP_TCC_WRITE_REQ_sum TCP_TCC_READ_REQ_LATENCY_sum'
        run_pass pipes "$pages" "$mode" 'SQ_WAVES SQ_WAIT_INST_VMEM SQ_WAIT_INST_VALU SQ_WAIT_INST_LDS SQ_WAIT_INST_SCA SQ_WAIT_INST_ANY SQ_VALU_DEP_STALL SQ_INSTS_VMEM_WR TCP_TCP_LATENCY_sum TCP_TA_TCP_STATE_READ_sum'
        run_pass front "$pages" "$mode" 'SQ_WAVES SQ_INSTS_VMEM_WR SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_REPLAY SQC_ICACHE_HITS SQC_ICACHE_REQ SQC_DCACHE_HITS SQC_DCACHE_REQ'
        run_pass lanes "$pages" "$mode" 'GRBM_GUI_ACTIVE SQ_WAVES SQ_ACTIVE_INST_VALU SQ_THREAD_CYCLES_VALU SQ_INSTS_VALU_FMA_F32 SQ_BUSY_CU_CYCLES SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR SQ_INSTS_LDS'
    done
done
