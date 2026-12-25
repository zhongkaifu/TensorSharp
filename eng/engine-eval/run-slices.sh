#!/usr/bin/env bash
# Runs a whole profile for several engines as bounded slices, each under the machine's job queue.
#
#   eng/engine-eval/run-slices.sh --machine nvidia --model gemma-4-e4b --out results/nvidia-gemma4.jsonl \
#       --engines "tensorsharp llamacpp" [--profile full] [--variant plain] [--slices "1 2 3 4 5 6 7"] \
#       [--timing-wrapper "<queue command for timings>"] [--wrapper "<queue command>"] \
#       [--slice-seconds 2100] [--extra "--set repeats=5"]
#
# A shared machine gives out turns (a GPU FIFO ticket, a lock), and a turn must be short. So the profile is cut into
# slices, each one run.py invocation (one engine launch) of at most --slice-seconds:
#
#   1  speed: ready, prefill             timing      5  multimodal            timing
#   2  speed: decode, concurrency        timing      6  structured            timing
#   3  longctx                           timing      7  quality               (accuracy: the plain wrapper)
#   4  agent                             timing      8  parallel              timing; its own launch; not in the default
#
# Slice 8 is the parallel suite (concurrent requests: scaling curve, mix, overload, quality under load). It launches
# the engine with its own slots and KV pool, so it is named explicitly: --slices 8, or --slices "1 2 3 4 5 6 7 8".
# Speculation under concurrency: --variant spec --slices 8 --extra "--scenarios scaling".
#
# Timing slices run under --timing-wrapper (a quiet ticket), slice 7 under --wrapper. Within a slice the engines run one
# after the other, and the order is reversed from slice to slice, so no engine always goes first. A slice that hits the
# time limit is stopped (run.py keeps every finished cell) and run again in a new turn, which continues with the cells
# that are left; after 8 turns without finishing it is reported and the next slice starts. An engine whose launch fails
# (exit 3: not ready, weights not local) is left out of the remaining slices.
#
# Exit code: 0 all slices finished for all engines; 1 otherwise. Progress goes to stdout, one line per turn.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MACHINE=""; MODEL=""; OUT=""; ENGINES=""; PROFILE=full; VARIANT=plain; SLICES="1 2 3 4 5 6 7"
TIMING_WRAPPER=""; WRAPPER=""; SECONDS_PER_SLICE=2100; EXTRA=""; PY=${PYTHON:-python3}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --machine) MACHINE=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --engines) ENGINES=$2; shift 2 ;;
    --profile) PROFILE=$2; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --slices) SLICES=$2; shift 2 ;;
    --timing-wrapper) TIMING_WRAPPER=$2; shift 2 ;;
    --wrapper) WRAPPER=$2; shift 2 ;;
    --slice-seconds) SECONDS_PER_SLICE=$2; shift 2 ;;
    --extra) EXTRA=$2; shift 2 ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "run-slices: unknown option $1" >&2; exit 2 ;;
  esac
done
[[ -n $MACHINE && -n $MODEL && -n $OUT && -n $ENGINES ]] || { echo "run-slices: --machine, --model, --out and --engines are required" >&2; exit 2; }

slice_args() {
  case "$1" in
    1) echo "--suites speed --scenarios ready,prefill" ;;
    2) echo "--suites speed --scenarios decode,concurrency" ;;
    3) echo "--suites longctx" ;;
    4) echo "--suites agent" ;;
    5) echo "--suites multimodal" ;;
    6) echo "--suites structured" ;;
    7) echo "--suites quality" ;;
    8) echo "--suites parallel" ;;
    *) echo "run-slices: unknown slice $1" >&2; return 1 ;;
  esac
}

declare -a order=($ENGINES)
dropped=" "; unfinished=0; round=0
for slice in $SLICES; do
  args=$(slice_args "$slice") || exit 2
  wrapper=$TIMING_WRAPPER; [[ $slice == 7 ]] && wrapper=$WRAPPER
  # reverse the engine order every slice
  declare -a engines=()
  if (( round % 2 == 0 )); then engines=("${order[@]}"); else for (( i=${#order[@]}-1; i>=0; i-- )); do engines+=("${order[i]}"); done; fi
  round=$((round + 1))
  for engine in "${engines[@]}"; do
    [[ $dropped == *" $engine "* ]] && continue
    turn=0
    while :; do
      turn=$((turn + 1))
      started=$(date +%s)
      # The time limit is run.py's own (--time-limit): it counts from the start of the turn, not from the wait for it.
      # shellcheck disable=SC2086
      $wrapper "$PY" "$HERE/run.py" --machine "$MACHINE" --engine "$engine" --variant "$VARIANT" --model "$MODEL" \
          --profile "$PROFILE" --out "$OUT" --time-limit "$SECONDS_PER_SLICE" $args $EXTRA >> "${OUT%.jsonl}.slices.log" 2>&1
      rc=$?
      echo "$(date -u +%FT%TZ) slice $slice ($args) $engine/$VARIANT turn $turn: rc=$rc after $(( $(date +%s) - started )) s"
      case $rc in
        0|1) [[ $rc == 1 ]] && unfinished=1; break ;;           # 1 = some cell failed: recorded in the results, move on
        3) dropped="$dropped$engine "; unfinished=1; echo "  $engine did not start: left out of the remaining slices"; break ;;
        124) if (( turn >= 8 )); then unfinished=1; echo "  slice $slice not finished after $turn turns"; break; fi ;;
        *) unfinished=1; echo "  unexpected exit code $rc: see ${OUT%.jsonl}.slices.log"; break ;;
      esac
    done
  done
done
exit $unfinished
