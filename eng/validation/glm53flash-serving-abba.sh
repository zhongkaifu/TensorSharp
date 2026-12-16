#!/usr/bin/env bash
# Runs glm53flash-serving-bench.py for every arm (a label and a TensorSharp tree) on every placement, ROUNDS times, in ABBA
# order (odd rounds A..Z, even rounds Z..A), each arm's plain session after evicting the model's pages (a cold load), then
# summarizes. With one arm it is the repeated baseline of stage S0-VM (docs/design/glm53flash-unified.md); later stages pass
# the legacy tree and the runtime tree as two arms. Before every arm it records the load average and the GPU's other
# processes (a decode number taken beside another GPU job is not a measurement).
#
# Usage: MODEL=shard1.gguf CORPUS=text.txt [LOCK=gpu.lock | RUNNER=fifo-wrapper] [FIRST_ROUND=1] [PORT=5180] [DOTNET=dotnet] [SESSIONS=plain,spec,reuse] \
#        eng/validation/glm53flash-serving-abba.sh OUT ROUNDS "base=/path/tree [cand=/path/tree@Host.dll^sessions]" placement...
# Placements: ggml_cuda-ls4 ggml_cuda-tp4 cuda-ls4 (glm53flash-serving-bench.py PLACEMENTS). An arm is LABEL=TREE, optionally
# @DLL (the host in TREE/TensorSharp.Server.Host/bin; Glm5NextRuntimeHost.dll serves the runtime family on every lane, the
# lanes the stage S10 switch holds on the legacy included) and ^SESSIONS (that arm's sessions, e.g. plain,spec,reuse,nextn; default $SESSIONS or the bench's).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$1"; ROUNDS="$2"; read -r -a ARMS <<< "$3"; shift 3; PLACEMENTS=("$@")
: "${MODEL:?set MODEL}" "${CORPUS:?set CORPUS}"
PORT="${PORT:-5180}"; DOTNET="${DOTNET:-dotnet}"
mkdir -p "${OUT}"

run_arm() { # label tree[@dll][^sessions] placement round
    local spec="$2" sessions="${SESSIONS:-}" dll=""
    if [[ "$spec" == *^* ]]; then sessions="${spec#*^}"; spec="${spec%%^*}"; fi
    if [[ "$spec" == *@* ]]; then dll="${spec#*@}"; spec="${spec%%@*}"; fi
    local cmd=(python3 "${HERE}/glm53flash-serving-bench.py" --tree "$spec" --model "${MODEL}" --corpus "${CORPUS}"
               --placement "$3" --out "${OUT}" --label "$1" --round "$4" --evict --port "${PORT}" --dotnet "${DOTNET}")
    [[ -n "$dll" ]] && cmd+=(--server-dll "$dll")
    [[ -n "$sessions" ]] && cmd+=(--sessions "$sessions")
    [[ -n "${BENCH_ARGS:-}" ]] && read -r -a extra <<< "${BENCH_ARGS}" && cmd+=("${extra[@]}")
    # The load average and the GPU's other processes recorded once the arm holds the GPU (beside its measurement).
    local held=(bash -c '{ echo "== $(date -u +%FT%TZ) $0 load: $(cut -d" " -f1-3 /proc/loadavg)"
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed "s/^/   gpu app: /"
        } >> "$QUIET"; exec "$@"' "$1 $3 r$4" "${cmd[@]}")
    export QUIET="${OUT}/quiet.log"
    # RUNNER: a command prefix that serializes the GPU among a box's users (e.g. a FIFO ticket wrapper); else LOCK (flock).
    if [[ -n "${RUNNER:-}" ]]; then ${RUNNER} "${held[@]}"
    elif [[ -n "${LOCK:-}" ]]; then flock "${LOCK}" "${held[@]}"
    else "${held[@]}"; fi
}

# FIRST_ROUND: start at that round (a box's GPU turns taken a round at a time); an arm whose result is already in OUT is not run
# again (a re-launched job resumes).
for ((r = ${FIRST_ROUND:-1}; r <= ROUNDS; r++)); do
    order=("${ARMS[@]}")
    if (( r % 2 == 0 )); then order=(); for ((i = ${#ARMS[@]} - 1; i >= 0; i--)); do order+=("${ARMS[i]}"); done; fi
    for p in "${PLACEMENTS[@]}"; do
        for arm in "${order[@]}"; do
            if [[ -f "${OUT}/${arm%%=*}.${p}.r${r}/result.json" ]]; then echo "== round ${r} ${arm%%=*} ${p}: done already"; continue; fi
            echo "== $(date -u +%T) round ${r} ${arm%%=*} ${p}"
            run_arm "${arm%%=*}" "${arm#*=}" "${p}" "${r}" || echo "   (failed: see ${OUT}/${arm%%=*}.${p}.r${r})"
        done
    done
done
python3 "${HERE}/glm53flash-serving-summary.py" "${OUT}" --json "${OUT}/summary.json" --md "${OUT}/summary.md" > /dev/null
echo "== $(date -u +%T) done: ${OUT}/summary.md"
