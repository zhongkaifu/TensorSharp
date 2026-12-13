#!/usr/bin/env bash
# Freezes the legacy GLM-5.3-Flash (glm5next) image path's outputs on the synthetic fixtures into
# InferenceWeb.Tests/Fixtures/Glm5Next/LegacyVisionGoldens (stage S7 of docs/design/glm53flash-unified.md), one file per lane, by
# running the Bench writer Glm5NextVisionGoldenWriterTests once per lane (each case twice in the writer's process; the two runs
# must repeat byte for byte): the legacy encoder's tower rows (GlmNextVisionEncoder: its managed path on cpu, its one-graph
# blocks on the GGML lanes) and the legacy model's image answers (GGML lanes and direct CUDA; its managed text path drops images).
# The legacy's defaults are frozen: the writer refuses to run with any TS_GLM_* variable, MAX_CONTEXT, TS_PREFILL_CHUNK or
# TS_CPU_MOE_THREADS set, so the script unsets them. Then, after a rebuild (the files are embedded resources), the legacy
# self-checks run in fresh processes against the files (a second process must reproduce them byte for byte) and the file checks
# print the lanes' spread.
#
# Usage: eng/validation/freeze-glm5next-vision-goldens.sh [lanes...]   (default on macOS: cpu ggml_cpu ggml_metal; elsewhere:
#        cpu ggml_cpu, plus ggml_cuda / ggml_vulkan / cuda when named). Build first:
#        TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
# Logs go to artifacts/glm5next-vision-goldens/ (ignored). TS_TEST_FREEZE_PROVENANCE is recorded in every file (default: the
# commit and the ggml revision). Goes with the legacy code (the files are the record after the deletion stage).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${ROOT}/InferenceWeb.Tests/Fixtures/Glm5Next/LegacyVisionGoldens"
LOGS="${ROOT}/artifacts/glm5next-vision-goldens"
mkdir -p "${OUT}" "${LOGS}"
PROVENANCE="${TS_TEST_FREEZE_PROVENANCE:-$(git -C "${ROOT}" rev-parse --short HEAD) (ggml $(git -C "${ROOT}/ExternalProjects/ggml" rev-parse --short HEAD 2>/dev/null || echo unknown))}"

if [[ $# -gt 0 ]]; then LANES=("$@"); elif [[ "$(uname)" == Darwin ]]; then LANES=(cpu ggml_cpu ggml_metal); else LANES=(cpu ggml_cpu); fi

UNSET=()
for v in $(env | sed -n 's/^\(TS_GLM_[A-Z0-9_]*\)=.*/\1/p') MAX_CONTEXT TS_PREFILL_CHUNK TS_CPU_MOE_THREADS; do UNSET+=(-u "${v}"); done

run() { # name, then env assignments; runs the writer filter with them
    local name="$1"; shift
    echo "== ${name}"
    env "${UNSET[@]}" "$@" \
        TS_TEST_FREEZE_GLM5NEXT_VISION_GOLDENS="${OUT}" TS_TEST_FREEZE_PROVENANCE="${PROVENANCE}" \
        dotnet test "${ROOT}/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
        --filter "FullyQualifiedName~Glm5NextVisionGoldenWriterTests" --logger "console;verbosity=detailed" > "${LOGS}/${name}.log" 2>&1 \
        || { echo "failed: see ${LOGS}/${name}.log"; exit 1; }
    grep -E "^ +wrote|^ wrote" "${LOGS}/${name}.log" || true
}

pin_of() { case "$1" in ggml_cuda) echo cuda ;; ggml_vulkan) echo vulkan ;; ggml_metal) echo metal ;; *) echo cpu ;; esac; }

for lane in "${LANES[@]}"; do
    case "${lane}" in
        cpu|cuda) run "${lane}" TS_TEST_FREEZE_GLM5NEXT_BACKENDS="${lane}" TS_TEST_GGML_BACKEND=cpu ;;
        ggml_*) run "${lane}" TS_TEST_FREEZE_GLM5NEXT_BACKENDS="${lane}" TS_TEST_GGML_BACKEND="$(pin_of "${lane}")" ;;
        *) echo "unknown lane ${lane}"; exit 2 ;;
    esac
done

echo "== rebuild (the files are embedded resources)"
(cd "${ROOT}" && TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false > "${LOGS}/rebuild.log" 2>&1) \
    || { echo "rebuild failed: see ${LOGS}/rebuild.log"; exit 1; }

check() { # name, filter, then env assignments
    local name="$1" filter="$2"; shift 2
    echo "== ${name}"
    env "${UNSET[@]}" "$@" \
        dotnet test "${ROOT}/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
        --filter "${filter}" --logger "console;verbosity=detailed" > "${LOGS}/${name}.log" 2>&1 || true
    grep -E "^\s+(Passed|Failed|Skipped)( |:)|Total tests|Passed!|Failed!" "${LOGS}/${name}.log" | tr -s ' ' | tail -3 | paste -sd' ' -
}

check files "FullyQualifiedName~Glm5NextVisionFrozenGoldensTests&(FullyQualifiedName~EveryFrozenLane|FullyQualifiedName~TheFrozenTokens|FullyQualifiedName~TheFrozenLanesSpread|FullyQualifiedName~LegacyManagedTextPathDropsImages)" TS_TEST_GGML_BACKEND=cpu
for lane in "${LANES[@]}"; do
    case "${lane}" in
        cpu) check self-cpu "FullyQualifiedName~Glm5NextVisionFrozenGoldensTests.LegacyOnTheManagedBackendReproduces" TS_TEST_GGML_BACKEND=cpu ;;
        ggml_cpu) check self-ggml_cpu "FullyQualifiedName~Glm5NextVisionFrozenGoldensTests.LegacyOnGgmlCpuReproduces" TS_TEST_GGML_BACKEND=cpu ;;
        ggml_metal) check self-ggml_metal "FullyQualifiedName~Glm5NextVisionFrozenGoldensTests.LegacyOnGgmlMetalReproduces" TS_TEST_GGML_BACKEND=metal ;;
        *) echo "(no self-check written for ${lane} yet: the writer's two in-process runs are its repeatability record)" ;;
    esac
done
