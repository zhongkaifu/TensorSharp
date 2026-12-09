#!/usr/bin/env bash
# Stage hand-off A/B: StageHandOffProbe built in two trees (BASE_TREE, NEW_TREE under RT_ROOT, each with
# eng/StageHandOffProbe built in Release), direct CUDA, --layer-split 2.
#   bench.sh <out-dir> [rounds]
# Per config, rounds of base / new (STAGED_ARM=1 adds new with TENSORSHARP_TP_DISABLE_P2P=1), each a probe process (warm-up +
# 3 timed repeats), then one TS_CUDA_PROFILE=1 run per arm for the host<->device sync counts. Every arm first waits (up to 3 h)
# for a quiet box: no process on a GPU and the container's CPUs idle. CONFIGS picks configs; summarize.py tabulates.
set -uo pipefail
R=${RT_ROOT:-/workspace/rt}; O=$1; ROUNDS=${2:-2}; M=${MODELS:-$R/models}; BASE=${BASE_TREE:-basep}; NEW=${NEW_TREE:-pp}
mkdir -p $O
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
DOTNET=${DOTNET:-$(command -v dotnet || echo $R/dotnet/dotnet)}
probe() { # tree out args...
  local t=$1 out=$2; shift 2
  ( cd $R/$t/eng/StageHandOffProbe/bin/Release/net11.0 && timeout 1800 $DOTNET StageHandOffProbe.dll "$@" ) > $out 2>&1
  echo "  $(basename $out) rc=$? $(grep -h '^RESULT ttft_ms\|^RESULT itl_median_ms' $out | tr '\n' ' ')"
}
quiet() { # wait (up to 3 h) until no process holds a GPU and this container's CPUs are idle, then print the state
  # (the container's own cgroup usage: /proc/loadavg counts the host's other tenants)
  local waited=0
  while true; do
    local apps; apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | grep -v '^$' | wc -l)
    local u0 u1; u0=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 5; u1=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat)
    local cpus; cpus=$(awk -v a=$u0 -v b=$u1 'BEGIN{printf "%.2f", (b - a) / 5e6}')
    if [[ $apps -eq 0 ]] && awk -v c=$cpus 'BEGIN{exit !(c < 0.5)}'; then break; fi
    if [[ $waited -ge 10800 ]]; then echo "  NOT QUIET after 3 h: apps=$apps cpus=$cpus"; break; fi
    sleep 25; waited=$((waited + 30))
  done
  echo "  quiet after ${waited}s: gpu apps $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ') container cpus $cpus host load $(cut -d' ' -f1-3 /proc/loadavg)"
}
declare -A CFG
CFG[decode-ministral3b]="$M/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --prompt 32 --decode 128 --repeats 3"
CFG[decode-qwen35-08b]="$M/Qwen3.5-0.8B-Q8_0.gguf --prompt 32 --decode 128 --repeats 3"
CFG[carry-gemma4-e2b]="$M/gemma-4-E2B-it-Q8_0.gguf --prompt 1024 --decode 128 --repeats 3"
CFG[prompt4k-qwen35-9b]="$M/Qwen3.5-9B-Q8_0.gguf --prompt 4096 --decode 16 --repeats 3 --warm-prompt 1024"
CFG[prompt4k-ministral3b]="$M/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --prompt 4096 --decode 16 --repeats 3 --warm-prompt 1024"
ORDER="${CONFIGS:-decode-ministral3b decode-qwen35-08b carry-gemma4-e2b prompt4k-qwen35-9b prompt4k-ministral3b}"
echo "== bench start $(date -u) rounds $ROUNDS"
for c in $ORDER; do
  echo "== $c: ${CFG[$c]}"
  for r in $(seq 1 $ROUNDS); do
    quiet; probe $BASE $O/$c.base.r$r.txt ${CFG[$c]} --stages 2
    quiet; probe $NEW $O/$c.new.r$r.txt ${CFG[$c]} --stages 2
    if [[ "${STAGED_ARM:-0}" == 1 ]]; then quiet; TENSORSHARP_TP_DISABLE_P2P=1 probe $NEW $O/$c.new-staged.r$r.txt ${CFG[$c]} --stages 2; fi
  done
  quiet; TS_CUDA_PROFILE=1 probe $BASE $O/$c.base.syncs.txt ${CFG[$c]} --stages 2
  quiet; TS_CUDA_PROFILE=1 probe $NEW $O/$c.new.syncs.txt ${CFG[$c]} --stages 2
done
echo "== bench end $(date -u)"
