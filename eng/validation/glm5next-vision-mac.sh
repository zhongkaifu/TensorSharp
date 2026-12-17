#!/usr/bin/env bash
# The Mac part of stage S7 (vision) of the GLM-5.3 Flash migration (docs/design/glm53flash-unified.md §7.4): the image path's
# gates on the synthetic fixtures (Glm5NextRuntimeVisionTests and Glm5NextVisionFrozenGoldensTests on the cpu pin, which runs
# the managed and ggml_cpu lanes and MLX, and on the metal pin), each its own log under --out. The legacy's goldens were frozen
# in stage S7 (Fixtures/Glm5Next/LegacyVisionGoldens, the record); its encoder, the writer and the encode-time benches against
# it were deleted with the legacy at stage S11.
#
# Usage: eng/validation/glm5next-vision-mac.sh [--out artifacts/glm53/s7]
# Build first: TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=$ROOT/artifacts/glm53/s7
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$OUT"
echo "head $(git -C "$ROOT" rev-parse --short HEAD) ggml $(git -C "$ROOT/ExternalProjects/ggml" rev-parse --short HEAD 2>/dev/null || echo unknown); $(sysctl -n machdep.cpu.brand_string 2>/dev/null)" \
  | tee "$OUT/provenance.txt"

tests() { # name, pin, filter
  local name="$1" pin="$2" filter="$3"
  echo "== $name ($pin pin)"
  TS_TEST_GGML_BACKEND="$pin" dotnet test "$ROOT/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
    --filter "$filter" --logger "console;verbosity=detailed" > "$OUT/$name.log" 2>&1 || true
  grep -E "^\s+(Passed|Failed|Skipped) |Total tests|Passed!|Failed!" "$OUT/$name.log" | tail -80
}

tests gates-cpu cpu "FullyQualifiedName~Glm5NextRuntimeVisionTests|FullyQualifiedName~Glm5NextVisionFrozenGoldensTests"
tests gates-metal metal "FullyQualifiedName~Glm5NextRuntimeVisionTests|FullyQualifiedName~Glm5NextVisionFrozenGoldensTests"
