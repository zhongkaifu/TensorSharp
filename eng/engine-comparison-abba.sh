#!/usr/bin/env bash
# ABBA of two TensorSharp server builds on the engine-comparison harness (benchmarks/engine_comparison/run_matrix.py): passes
# A, B, B, A per round, each pass a fresh server with the model's page cache dropped first. Summarize the run directory with
# eng/engine-comparison-abba.py.
#
#   eng/engine-comparison-abba.sh --out DIR --a-server DLL --b-server DLL --backend B --model M --scenarios S
#       [--concurrency 1,4] [--rounds 1] [--a-name base] [--b-name branch] [--a-env "K=V ..."] [--b-env "K=V ..."]
#       [--a-args "--n-cpu-moe 30"] [--b-args "..."] [--profile-seed DIR] [--evict PATH ...] [--config JSON]
#       [--python PY] [--mtp off] [--tp 1] [--bench-dir DIR]
#
# Routing profiles: an MoE build that ranks its experts from a routing profile (TENSORSHARP_MOE_PROFILE_DIR) also writes it
# back when it exits, an explicit --n-cpu-moe run included. Two arms sharing one directory then load what the other arm
# wrote: on ggml_vulkan, Flash Next's first branch pass after a base pass ran at 15-18 s to the first token and 7 tok/s, the
# branch pass after a branch pass at 4.3 s and 17-18 tok/s. With --profile-seed each arm gets its own directory
# (DIR/profile-<arm>), copied from the seed the first time the arm runs; later rounds keep each arm's own.
# Every pass records the cgroup's CPU quota (cpu.max), the load average, the cgroup's CPU time and throttling, its block reads
# and its major page faults (page-cache misses), sampled every 5 s while it runs (pNN-<arm>/load.tsv), beside the GPUs'
# processes at its start.
# Rounds append: a second call with the same --out continues the pass numbering.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=""; A_SERVER=""; B_SERVER=""; BACKEND=""; MODEL=""; SCENARIOS=""; CONC=1; ROUNDS=1; A_NAME=base; B_NAME=branch
A_ENV=""; B_ENV=""; A_ARGS=""; B_ARGS=""; SEED=""; EVICT=(); CONFIG=${BENCH_CONFIG:-}; PY=${PYTHON:-python3}; MTP=off; TP=1
BENCH_DIR=$ROOT/benchmarks/engine_comparison
die() { echo "engine-comparison-abba: $*" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --a-server) A_SERVER=$2; shift 2 ;;
    --b-server) B_SERVER=$2; shift 2 ;;
    --backend) BACKEND=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --scenarios) SCENARIOS=$2; shift 2 ;;
    --concurrency) CONC=$2; shift 2 ;;
    --rounds) ROUNDS=$2; shift 2 ;;
    --a-name) A_NAME=$2; shift 2 ;;
    --b-name) B_NAME=$2; shift 2 ;;
    --a-env) A_ENV=$2; shift 2 ;;
    --b-env) B_ENV=$2; shift 2 ;;
    --a-args) A_ARGS=$2; shift 2 ;;
    --b-args) B_ARGS=$2; shift 2 ;;
    --profile-seed) SEED=$2; shift 2 ;;
    --evict) EVICT+=("$2"); shift 2 ;;
    --config) CONFIG=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --mtp) MTP=$2; shift 2 ;;
    --tp) TP=$2; shift 2 ;;
    --bench-dir) BENCH_DIR=$2; shift 2 ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) die "unknown option $1" ;;
  esac
done
[[ -n $OUT && -n $A_SERVER && -n $B_SERVER && -n $BACKEND && -n $MODEL && -n $SCENARIOS ]] || die "missing a required option (--help)"
[[ $A_NAME != "$B_NAME" ]] || die "the arms need different names"
[[ -z $SEED || -d $SEED ]] || die "no profile seed directory $SEED"
mkdir -p "$OUT"

# The model's page cache: the paths given, or the harness config's model directory as the caller exports it (EVICT_PATHS).
evict() {
  "$PY" - "$@" <<'PY'
import os, sys, time
t = time.time(); n = 0
for root in sys.argv[1:]:
    for d, _, files in os.walk(root, followlinks=True):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); n += os.fstat(fd).st_size
                finally:
                    os.close(fd)
            except OSError:
                pass
print(f"page cache dropped for {n / 2**30:.1f} GiB of files in {time.time() - t:.1f} s", flush=True)
PY
}

cgroup_cpu() {   # usage_usec nr_throttled throttled_usec, or blanks off cgroup v2
  awk '/^usage_usec|^nr_throttled|^throttled_usec/ {printf "%s ", $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null || true
}

cgroup_io() {   # bytes the cgroup read from block devices (summed over io.stat's lines), its major page faults; or blanks
  local rbytes pgmaj
  rbytes=$(awk '{for (i = 2; i <= NF; i++) if ($i ~ /^rbytes=/) {split($i, a, "="); s += a[2]}} END {printf "%d", s}' /sys/fs/cgroup/io.stat 2>/dev/null || true)
  pgmaj=$(awk '$1 == "pgmajfault" {print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null || true)
  printf '%s %s' "$rbytes" "$pgmaj"
}

pass() {   # NUMBER NAME SERVER ENV ARGS
  local n=$1 name=$2 server=$3 env_kv=$4 args=$5
  local dir; dir=$(printf '%s/p%02d-%s' "$OUT" "$n" "$name")
  mkdir -p "$dir"
  # Another process may still be leaving the GPU: wait up to 3 min for every GPU to hold under 1.5 GB.
  if command -v nvidia-smi >/dev/null; then
    for _ in $(seq 1 90); do
      [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1500' | wc -l) == 0 ]] && break
      sleep 2
    done
  fi
  local profile=""
  if [[ -n $SEED ]]; then
    profile=$OUT/profile-$name
    [[ -d $profile ]] || cp -a "$SEED" "$profile"
  fi
  {
    echo "== $(date +%T) pass $n arm=$name server=$server backend=$BACKEND model=$MODEL scenarios=$SCENARIOS conc=$CONC"
    echo "env: $env_kv${profile:+ TENSORSHARP_MOE_PROFILE_DIR=$profile}"
    echo "args: $args"
    echo "cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo n/a); nproc $(nproc); load $(cat /proc/loadavg)"
    echo "cgroup cpu (usage_usec nr_throttled throttled_usec): $(cgroup_cpu)"
    if command -v nvidia-smi >/dev/null; then nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; fi
    if [[ ${#EVICT[@]} -gt 0 ]]; then evict "${EVICT[@]}"; fi
  } >> "$dir/arm.log" 2>&1
  # Load and CPU while the pass runs.
  ( echo -e "time\tload1\tload5\tusage_usec\tnr_throttled\tthrottled_usec\tread_bytes\tpgmajfault" > "$dir/load.tsv"
    while :; do
      echo -e "$(date +%T)\t$(cut -d' ' -f1,2 /proc/loadavg | tr ' ' '\t')\t$(cgroup_cpu | sed 's/ $//' | tr ' ' '\t')\t$(cgroup_io | tr ' ' '\t')" >> "$dir/load.tsv"
      sleep 5
    done ) &
  local sampler=$!
  local rc=0
  ( cd "$BENCH_DIR"
    # shellcheck disable=SC2086
    env $env_kv ${profile:+TENSORSHARP_MOE_PROFILE_DIR=$profile} BENCH_TS_SERVER_DLL="$server" ${CONFIG:+BENCH_CONFIG=$CONFIG} \
      "$PY" run_matrix.py --engines tensorsharp --backends "$BACKEND" --models "$MODEL" --scenarios "$SCENARIOS" \
        --mtp "$MTP" --tp "$TP" --concurrency "$CONC" $args --download never --results "$dir" ) >> "$dir/run.log" 2>&1 || rc=$?
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  echo "== $(date +%T) rc=$rc load $(cat /proc/loadavg); cgroup cpu $(cgroup_cpu)" >> "$dir/arm.log"
  echo "== $(date +%T) pass $n $name rc=$rc"
}

n=$(find "$OUT" -maxdepth 1 -type d -name 'p[0-9]*-*' | wc -l)
for _ in $(seq 1 "$ROUNDS"); do
  for arm in A B B A; do
    n=$((n + 1))
    if [[ $arm == A ]]; then pass "$n" "$A_NAME" "$A_SERVER" "$A_ENV" "$A_ARGS"
    else pass "$n" "$B_NAME" "$B_SERVER" "$B_ENV" "$B_ARGS"; fi
  done
done
echo "== $(date +%T) done: $PY $ROOT/eng/engine-comparison-abba.py $OUT"
