#!/usr/bin/env bash
# Freezes the legacy DeepSeek V4 / V4.1 models' outputs on the synthetic fixtures into
# InferenceWeb.Tests/Fixtures/DeepSeek/LegacyGoldens (stage S0 of docs/design/deepseek-unified.md), one file per lane,
# by running the Bench writer DeepSeekGoldenWriterTests once per (lane, variant):
#   * V4.1 on a GGML lane twice: exact (TS_DSV41_YOCO_KEEP=0) and as served by default (YOCO bounded replay, unset);
#   * the managed lane (cpu) once, exact (it has no YOCO);
#   * ggml_metal from a process pinned to ggml_cpu (legacy DeepSeek keeps its managed side on a ggml_cpu context) with
#     TS_DSV41_ALLOW_NON_CUDA_GPU=1 (legacy V4.1 refuses Metal without it).
# Each case runs twice in the writer's process and must repeat byte for byte. Then the legacy self-checks run in fresh
# processes against the files (a second process must reproduce them byte for byte), and the frozen-file checks print the
# lane, chunking and YOCO spreads.
#
# Usage: eng/validation/freeze-deepseek-goldens.sh [lanes...]   (default on macOS: cpu ggml_cpu ggml_metal;
#        elsewhere: cpu ggml_cpu, plus ggml_cuda / ggml_vulkan / cuda when named). Build first:
#        TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
# Logs go to artifacts/deepseek-goldens/ (ignored). TS_TEST_FREEZE_PROVENANCE is recorded in every file; set it to the
# commit and the ggml revision. TS_TEST_FREEZE_DEEPSEEK_CASES (a comma list of case-name prefixes, e.g. v41v/ for stage
# S7's vision cases) freezes only those cases, merged into the lanes' files beside the cases already frozen there.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${ROOT}/InferenceWeb.Tests/Fixtures/DeepSeek/LegacyGoldens"
LOGS="${ROOT}/artifacts/deepseek-goldens"
mkdir -p "${OUT}" "${LOGS}"
PROVENANCE="${TS_TEST_FREEZE_PROVENANCE:-$(git -C "${ROOT}" rev-parse --short HEAD) (ggml $(git -C "${ROOT}/ExternalProjects/ggml" rev-parse --short HEAD 2>/dev/null || echo unknown))}"

if [[ $# -gt 0 ]]; then LANES=("$@"); elif [[ "$(uname)" == Darwin ]]; then LANES=(cpu ggml_cpu ggml_metal); else LANES=(cpu ggml_cpu); fi

run() { # name, then env assignments; runs the writer filter with them
    local name="$1"; shift
    echo "== ${name}"
    env -u TS_DSV41_YOCO_KEEP -u TS_DSV41_ALLOW_NON_CUDA_GPU "$@" \
        TS_TEST_FREEZE_DEEPSEEK_GOLDENS="${OUT}" TS_TEST_FREEZE_PROVENANCE="${PROVENANCE}" \
        dotnet test "${ROOT}/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
        --filter "FullyQualifiedName~DeepSeekGoldenWriterTests" --logger "console;verbosity=detailed" > "${LOGS}/${name}.log" 2>&1 \
        || { echo "failed: see ${LOGS}/${name}.log"; exit 1; }
    grep -E "^ wrote" "${LOGS}/${name}.log" || true
}

pin_of() { case "$1" in ggml_cuda) echo cuda ;; ggml_vulkan) echo vulkan ;; *) echo cpu ;; esac; }

for lane in "${LANES[@]}"; do
    case "${lane}" in
        cpu) run cpu TS_TEST_FREEZE_DEEPSEEK_BACKENDS=cpu TS_DSV41_YOCO_KEEP=0 TS_TEST_GGML_BACKEND=cpu ;;
        cuda) run cuda TS_TEST_FREEZE_DEEPSEEK_BACKENDS=cuda TS_DSV41_YOCO_KEEP=0 TS_TEST_GGML_BACKEND=cpu ;;
        ggml_metal)
            run ggml_metal-exact TS_TEST_FREEZE_DEEPSEEK_BACKENDS=ggml_metal TS_DSV41_YOCO_KEEP=0 TS_DSV41_ALLOW_NON_CUDA_GPU=1 TS_TEST_GGML_BACKEND=cpu
            run ggml_metal-yoco TS_TEST_FREEZE_DEEPSEEK_BACKENDS=ggml_metal TS_DSV41_ALLOW_NON_CUDA_GPU=1 TS_TEST_GGML_BACKEND=cpu ;;
        ggml_vulkan)
            # Legacy V4.1 refuses Vulkan as it refuses Metal, unless TS_DSV41_ALLOW_NON_CUDA_GPU=1 (without it set -e stopped the
            # script here, before a later lane).
            run ggml_vulkan-exact TS_TEST_FREEZE_DEEPSEEK_BACKENDS=ggml_vulkan TS_DSV41_YOCO_KEEP=0 TS_DSV41_ALLOW_NON_CUDA_GPU=1 TS_TEST_GGML_BACKEND=vulkan
            run ggml_vulkan-yoco TS_TEST_FREEZE_DEEPSEEK_BACKENDS=ggml_vulkan TS_DSV41_ALLOW_NON_CUDA_GPU=1 TS_TEST_GGML_BACKEND=vulkan ;;
        ggml_*)
            run "${lane}-exact" TS_TEST_FREEZE_DEEPSEEK_BACKENDS="${lane}" TS_DSV41_YOCO_KEEP=0 TS_TEST_GGML_BACKEND="$(pin_of "${lane}")"
            run "${lane}-yoco" TS_TEST_FREEZE_DEEPSEEK_BACKENDS="${lane}" TS_TEST_GGML_BACKEND="$(pin_of "${lane}")" ;;
        *) echo "unknown lane ${lane}"; exit 2 ;;
    esac
done

echo "== rebuild (the files are embedded resources)"
(cd "${ROOT}" && TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false > "${LOGS}/rebuild.log" 2>&1) \
    || { echo "rebuild failed: see ${LOGS}/rebuild.log"; exit 1; }

check() { # name, filter, then env assignments
    local name="$1" filter="$2"; shift 2
    echo "== ${name}"
    env -u TS_DSV41_YOCO_KEEP -u TS_DSV41_ALLOW_NON_CUDA_GPU "$@" \
        dotnet test "${ROOT}/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
        --filter "${filter}" --logger "console;verbosity=detailed" > "${LOGS}/${name}.log" 2>&1 || true
    grep -E "^\s+(Passed|Failed|Skipped):|Total tests" "${LOGS}/${name}.log" | tr -s ' ' | paste -sd' ' -
}

check files "FullyQualifiedName~DeepSeekFrozenGoldensTests&(FullyQualifiedName~EveryFrozenLane|FullyQualifiedName~TheFrozenLanesSpread|FullyQualifiedName~TheChunking)" TS_TEST_GGML_BACKEND=cpu
for lane in "${LANES[@]}"; do
    case "${lane}" in
        cpu) check self-cpu "FullyQualifiedName~LegacyOnTheManagedBackendReproduces" TS_TEST_GGML_BACKEND=cpu ;;
        ggml_cpu)
            check self-ggml_cpu-yoco "FullyQualifiedName~LegacyOnGgmlCpuReproduces" TS_TEST_GGML_BACKEND=cpu
            check self-ggml_cpu-exact "FullyQualifiedName~LegacyOnGgmlCpuReproduces" TS_TEST_GGML_BACKEND=cpu TS_DSV41_YOCO_KEEP=0 ;;
        ggml_metal)
            check self-ggml_metal-v4 "FullyQualifiedName~LegacyV4OnGgmlMetalReproduces" TS_TEST_GGML_BACKEND=cpu
            check self-ggml_metal-v41-yoco "FullyQualifiedName~LegacyV41OnGgmlMetalReproduces" TS_TEST_GGML_BACKEND=cpu TS_DSV41_ALLOW_NON_CUDA_GPU=1
            check self-ggml_metal-v41-exact "FullyQualifiedName~LegacyV41OnGgmlMetalReproduces" TS_TEST_GGML_BACKEND=cpu TS_DSV41_ALLOW_NON_CUDA_GPU=1 TS_DSV41_YOCO_KEEP=0 ;;
        *) echo "(no self-check written for ${lane} yet)" ;;
    esac
done
echo "logs: ${LOGS}"
