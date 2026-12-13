#!/usr/bin/env bash
# The Mac part of stage S7 (vision) of the GLM-5.3 Flash migration (docs/design/glm53flash-unified.md §7.4): the image path's
# gates on the synthetic fixtures (Glm5NextRuntimeVisionTests and Glm5NextVisionFrozenGoldensTests on the cpu pin, which runs
# the managed and ggml_cpu lanes and MLX, and on the metal pin) and the encode-time benches against the legacy encoder
# (Glm5NextVisionSpeedTests: ggml_cpu on the cpu pin; ggml_metal and MLX against the legacy Metal encoder on the metal pin), each
# its own log under --out. The legacy's goldens are frozen once by eng/validation/freeze-glm5next-vision-goldens.sh.
#
# Usage: eng/validation/glm5next-vision-mac.sh [--out artifacts/glm53/s7] [--skip-gates] [--skip-speed] [--speed-filter EXPR]
# Build first: TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=$ROOT/artifacts/glm53/s7; GATES=1; SPEED=1; SPEEDFILTER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --skip-gates) GATES=0; shift ;;
    --skip-speed) SPEED=0; shift ;;
    --speed-filter) SPEEDFILTER=$2; shift 2 ;;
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
  TS_TEST_GLM53_VISION_BENCH=1 TS_TEST_GGML_BACKEND="$pin" dotnet test "$ROOT/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
    --filter "$filter" --logger "console;verbosity=detailed" > "$OUT/$name.log" 2>&1 || true
  grep -E "^\s+(Passed|Failed|Skipped) |Total tests|Passed!|Failed!" "$OUT/$name.log" | tail -80
}

if (( GATES )); then
  tests gates-cpu cpu "FullyQualifiedName~Glm5NextRuntimeVisionTests|FullyQualifiedName~Glm5NextVisionFrozenGoldensTests"
  tests gates-metal metal "FullyQualifiedName~Glm5NextRuntimeVisionTests|FullyQualifiedName~Glm5NextVisionFrozenGoldensTests"
fi
if (( SPEED )); then
  tests speed-cpu cpu "FullyQualifiedName~Glm5NextVisionSpeedTests.EncodeTimeOnGgmlCpu${SPEEDFILTER:+&$SPEEDFILTER}"
  tests speed-metal metal "(FullyQualifiedName~Glm5NextVisionSpeedTests.EncodeTimeOnGgmlMetal|FullyQualifiedName~Glm5NextVisionSpeedTests.MlxEncodeTime)${SPEEDFILTER:+&$SPEEDFILTER}"
  grep -hE "^\s+[0-9]+x[0-9]+ \(|policy '" "$OUT"/speed-*.log || true
fi
