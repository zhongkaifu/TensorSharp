#!/usr/bin/env bash
# Runs GreedyRowsBench over models x traffic x configurations, in two rounds of opposite order (drift shows as a round
# difference, not as a configuration's), and keeps every log under OUT (an ignored artifacts/ directory).
#
#   eng/GreedyRowsBench/matrix.sh OUT BACKEND BASE_BENCH_DLL NEW_BENCH_DLL MODEL...
#
# Configurations: base (BASE_BENCH_DLL, a build of the base commit: production settings); new (NEW_BENCH_DLL, production
# settings); new-heads-rows0 and new-heads-rows1 (--greedy-heads where the executor does not declare greedy ids, with
# TS_UNIFIED_GREEDY_ROWS=0 / 1). On an executor that declares them (ggml_cuda, cuda) pass --declared as the first MODEL
# argument: the configurations are then base, new-rows0 and new-rows1 (no --greedy-heads).
# Env: REPS (2 a process), NEW (128), PROMPT (64), PAUSE seconds between processes (5).
set -euo pipefail
out=$1 backend=$2 base=$3 new=$4
shift 4
declared=0
if [ "${1:-}" = "--declared" ]; then declared=1; shift; fi
reps=${REPS:-2} newtok=${NEW:-128} prompt=${PROMPT:-64} pause=${PAUSE:-5}
mkdir -p "$out"
if [ $declared = 1 ]; then configs=(base new-rows0 new-rows1); else configs=(base new new-heads-rows0 new-heads-rows1); fi
run() {   # model traffic config round
  local model=$1 traffic=$2 config=$3 round=$4 dll=$new rows=1 extra=()
  case $config in
    base) dll=$base ;;
    new) ;;
    new-rows0) rows=0 ;;
    new-rows1) rows=1 ;;
    new-heads-rows0) rows=0; extra=(--greedy-heads) ;;
    new-heads-rows1) rows=1; extra=(--greedy-heads) ;;
  esac
  local log="$out/$(basename "$model" .gguf).$traffic.$config.r$round.log"
  TS_UNIFIED_GREEDY_ROWS=$rows dotnet "$dll" "$model" "$backend" "$traffic" --reps "$reps" --new "$newtok" --prompt "$prompt" \
    ${extra[@]+"${extra[@]}"} > "$log" 2>&1 || echo "FAILED $log"
  grep -h "RESULT" "$log" | sed "s|^|$(basename "$model" .gguf) $config r$round |"
  sleep "$pause"
}
for model in "$@"; do
  for traffic in all-greedy all-random seven-plus-one; do
    for config in "${configs[@]}"; do run "$model" "$traffic" "$config" 1; done
    for (( i=${#configs[@]}-1; i>=0; i-- )); do run "$model" "$traffic" "${configs[$i]}" 2; done
  done
done
