#!/usr/bin/env bash
# The VM part of stage S7 (vision) of the GLM-5.3 Flash migration (docs/design/glm53flash-unified.md §7.4), on the campaign's
# 4x A40 box, in two parts (each its own log under --out; the Mac part is eng/validation/glm5next-vision-mac.sh):
#
#   1. synthetic: Glm5NextRuntimeVisionTests and Glm5NextVisionFrozenGoldensTests on the cuda pin (the tower rows and the image
#      answers of the ggml_cuda and direct-CUDA lanes against their frozen legacy; the managed rows run too);
#   2. through the real server (unless --skip-server): the legacy's server (--legacy-dll: a build before the stage S10 switch,
#      main 94e7ffdc) and this tree's TensorSharp.Server.Host (the runtime family since the switch), --backend ggml_cuda
#      --layer-split N --mmproj, each driven by eng/validation/image-answers.py (greedy, thinking off), then --compare.
#
# The legacy's freeze, its encode-time benches and the in-process real-weight comparisons against the legacy encoder and model
# were deleted with the legacy at stage S11 (their results are section 7.5 / 7.6's record).
#
# Usage: eng/validation/glm5next-vision-vm.sh --model PATH --mmproj PATH [--images DIR] [--layer-split 4] [--ctx 16384]
#            [--port 5121] [--max-tokens 128] [--out artifacts/glm53/s7-vm] [--skip-synthetic] [--skip-server]
#            [--legacy-dll PATH (required for the server part)]
# --model is the first shard of the GGUF (D6: UD-Q3_K_XL), --mmproj the published mmproj-BF16.gguf; --images defaults to
# InferenceWeb.Tests/Fixtures/DeepSeek41Vision. Build first (the hosts' output directory holds the native libraries):
#   TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
#   TENSORSHARP_GGML_NO_UPDATE=1 dotnet build TensorSharp.Server.Host -c Release
# Logs and reports stay in the ignored --out directory. Record the ggml revision (bb877c0c), the driver and the files' sha256.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODEL=""; MMPROJ=""; IMAGES=$ROOT/InferenceWeb.Tests/Fixtures/DeepSeek41Vision; SPLIT=4; CTX=16384; PORT=5121; MAXTOK=128; LEGACY_DLL=""
OUT=$ROOT/artifacts/glm53/s7-vm
SYNTH=1; SERVER=1
die() { echo "glm5next-vision-vm: $*" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --mmproj) MMPROJ=$2; shift 2 ;;
    --images) IMAGES=$2; shift 2 ;;
    --layer-split) SPLIT=$2; shift 2 ;;
    --ctx) CTX=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --legacy-dll) LEGACY_DLL=$2; shift 2 ;;
    --skip-synthetic) SYNTH=0; shift ;;
    --skip-server) SERVER=0; shift ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) die "unknown option $1" ;;
  esac
done
[[ -n "$MMPROJ" && -f "$MMPROJ" ]] || (( ! SERVER )) || die "--mmproj must name GLM-5.3 Flash's mmproj"
[[ -n "$MODEL" && -f "$MODEL" ]] || (( ! SERVER )) || die "--model must name the GGUF's first shard"
mkdir -p "$OUT"
export TENSORSHARP_GGML_NO_UPDATE=1
GPUS=$(seq 0 $((SPLIT - 1)) | paste -sd, -)
{
  echo "head $(git -C "$ROOT" rev-parse --short HEAD) ggml $(git -C "$ROOT/ExternalProjects/ggml" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  [[ -n "$MODEL" ]] && echo "model $MODEL"
  [[ -n "$MMPROJ" ]] && echo "mmproj $MMPROJ $(sha256sum "$MMPROJ" 2>/dev/null | cut -c1-64)"
} | tee "$OUT/provenance.txt"

tests() { # name, filter, extra env
  local name="$1" filter="$2"; shift 2
  echo "== $name"
  env "$@" TS_TEST_GGML_BACKEND=cuda CUDA_VISIBLE_DEVICES="$GPUS" dotnet test "$ROOT/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
    --filter "$filter" --logger "console;verbosity=detailed" > "$OUT/$name.log" 2>&1 || true
  grep -E "^\s+(Passed|Failed|Skipped) |Total tests|Passed!|Failed!" "$OUT/$name.log" | tail -60
}

(( SYNTH )) && tests synthetic-cuda "FullyQualifiedName~Glm5NextRuntimeVisionTests|FullyQualifiedName~Glm5NextVisionFrozenGoldensTests"
if (( SERVER )); then
  HOSTDIR=$ROOT/TensorSharp.Server.Host/bin
  [[ -f "$HOSTDIR/TensorSharp.Server.Host.dll" ]] || die "build the server first (see the header)"
  [[ -f "$LEGACY_DLL" ]] || die "--legacy-dll must name the legacy's TensorSharp.Server.Host.dll (a build before the switch)"
  for arm in legacy runtime; do
    dll=$HOSTDIR/TensorSharp.Server.Host.dll; [[ $arm == legacy ]] && dll=$LEGACY_DLL
    log=$OUT/server-$arm.log
    echo "== server $arm ($dll)"
    env MAX_CONTEXT="$CTX" CUDA_VISIBLE_DEVICES="$GPUS" TENSORSHARP_LOG_DIR="$OUT/server-$arm-logs" \
      dotnet "$dll" --model "$MODEL" --mmproj "$MMPROJ" --backend ggml_cuda --layer-split "$SPLIT" --host 127.0.0.1 --port "$PORT" \
      --no-webui --no-skills --no-multi-agent --sampling-precedence request > "$log" 2>&1 &
    pid=$!
    start=$(date +%s)
    until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; do
      kill -0 "$pid" 2>/dev/null || { tail -20 "$log"; die "the $arm server exited during startup"; }
      sleep 5
    done
    echo "ready after $(( $(date +%s) - start ))s"
    python3 "$ROOT/eng/validation/image-answers.py" --url "http://127.0.0.1:$PORT" --images "$IMAGES" --max-tokens "$MAXTOK" \
      --out "$OUT/$arm-images.json" | tee "$OUT/$arm-images.txt"
    kill "$pid"; wait "$pid" 2>/dev/null || true
  done
  python3 "$ROOT/eng/validation/image-answers.py" --compare "$OUT/legacy-images.json" "$OUT/runtime-images.json" | tee "$OUT/compare-images.txt" || true
fi
