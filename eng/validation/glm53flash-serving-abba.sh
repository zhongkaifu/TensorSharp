#!/usr/bin/env bash
# Runs glm53flash-serving-bench.py for every arm (a label and a TensorSharp tree) on every placement, ROUNDS times, in ABBA
# order (odd rounds A..Z, even rounds Z..A), each arm's plain session after evicting the model's pages (a cold load), then
# summarizes. With one arm it is the repeated baseline of stage S0-VM (docs/design/glm53flash-unified.md); later stages pass
# the legacy tree and the runtime tree as two arms. Before every arm it records the load average and the GPU's other
# processes (a decode number taken beside another GPU job is not a measurement).
#
# Usage: MODEL=shard1.gguf CORPUS=text.txt [LOCK=gpu.lock] [PORT=5180] [DOTNET=dotnet] \
#        eng/validation/glm53flash-serving-abba.sh OUT ROUNDS "base=/path/tree [cand=/path/tree]" placement...
# Placements: ggml_cuda-ls4 ggml_cuda-tp4 cuda-ls4 (glm53flash-serving-bench.py PLACEMENTS).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$1"; ROUNDS="$2"; read -r -a ARMS <<< "$3"; shift 3; PLACEMENTS=("$@")
: "${MODEL:?set MODEL}" "${CORPUS:?set CORPUS}"
PORT="${PORT:-5180}"; DOTNET="${DOTNET:-dotnet}"
mkdir -p "${OUT}"

run_arm() { # label tree placement round
    {
        echo "== $(date -u +%FT%TZ) $1 $3 r$4 load: $(cut -d' ' -f1-3 /proc/loadavg)"
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/   gpu app: /'
    } >> "${OUT}/quiet.log"
    local cmd=(python3 "${HERE}/glm53flash-serving-bench.py" --tree "$2" --model "${MODEL}" --corpus "${CORPUS}"
               --placement "$3" --out "${OUT}" --label "$1" --round "$4" --evict --port "${PORT}" --dotnet "${DOTNET}")
    if [[ -n "${LOCK:-}" ]]; then flock "${LOCK}" "${cmd[@]}"; else "${cmd[@]}"; fi
}

for ((r = 1; r <= ROUNDS; r++)); do
    order=("${ARMS[@]}")
    if (( r % 2 == 0 )); then order=(); for ((i = ${#ARMS[@]} - 1; i >= 0; i--)); do order+=("${ARMS[i]}"); done; fi
    for p in "${PLACEMENTS[@]}"; do
        for arm in "${order[@]}"; do
            echo "== $(date -u +%T) round ${r} ${arm%%=*} ${p}"
            run_arm "${arm%%=*}" "${arm#*=}" "${p}" "${r}" || echo "   (failed: see ${OUT}/${arm%%=*}.${p}.r${r})"
        done
    done
done
python3 "${HERE}/glm53flash-serving-summary.py" "${OUT}" --json "${OUT}/summary.json" --md "${OUT}/summary.md" > /dev/null
echo "== $(date -u +%T) done: ${OUT}/summary.md"
