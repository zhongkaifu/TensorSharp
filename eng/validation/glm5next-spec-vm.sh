#!/usr/bin/env bash
# The VM part of stage S5 (speculation: n-gram and the NextN / MTP head) of the GLM-5.3 Flash migration
# (docs/design/glm53flash-unified.md §7.4), on the campaign's 4x A40 box, in parts (each its own log under --out; the Mac part is
# InferenceWeb.Tests' Glm5NextRuntimeSpeculationTests on cpu, ggml_cpu, ggml_metal and MLX):
#
#   1. synthetic: the speculation suite, the conformance suite and the frozen goldens' speculative script on the ggml_cuda pin
#      (Glm5NextRuntimeSpeculationTests, Glm5NextRuntimeConformanceTests, Glm5NextRuntimeGoldensTests' spec-rollback cases;
#      their "ggml" rows run ggml_cuda, the managed rows run too): lossless n-gram and NextN, single and C = 4, the saved-input
#      KDA commit against snapshots, the NextN step against its float64 reference - minutes, no weights;
#   2. in process on real weights, ggml_cuda (whole-layer stages over every visible GPU):
#      Glm5NextRuntimeRealWeightSpeculationTests - plain vs n-gram vs NextN greedy, ABBA x 3 on one load (decode tok/s,
#      acceptance, tokens a verify step, streams lossless up to a 0.05-nat near-tie), the engine at C = 1 and C = 4 (the legacy's
#      own in-process arm was deleted with the legacy at stage S11; its numbers are section 7.6's record);
#   3. the same on the CUDA graph executor (--backend cuda; TS_TEST_GLM53_SPEC_BACKEND=cuda), unless --skip-cuda;
#   4. through the real server (unless --skip-server): this tree's TensorSharp.Server.Host (the runtime family: the glm5next
#      descriptor builds it since stage S10) with --spec --spec-type ngram and --spec --spec-type draft-head, and the legacy's
#      server (--legacy-dll: a build before the switch, main 94e7ffdc) with --spec --spec-type ngram, each driven by
#      eng/concurrent-spec-bench.py at C = 1, 2, 4 (decode tok/s summed, wave tok/s, the server's speculative stats).
#
# Magnitude's MTP on the same GGUF (decision D13's context, not a gate): Magnitude reads GGUF too; the Magnitude A/B harness of
# the magnitude-port campaign (its eng/queue.sh on the VM, /workspace/mag) runs its MTP arm on this file with the same four
# prompts - downloading or running Magnitude needs the user's OK, so this script does not.
#
# Usage: eng/validation/glm5next-spec-vm.sh --model PATH [--layer-split 4] [--ctx 16384] [--port 5121] [--max-tokens 256]
#            [--out artifacts/glm53/s5-vm] [--skip-synthetic] [--skip-inproc] [--skip-cuda] [--skip-server] [--skip-legacy]
#            [--legacy-dll PATH (the legacy server arm; without it the arm is skipped)]
# --model is the first shard of the GGUF (D6: UD-Q3_K_XL). Build first (the hosts' output directory holds the native libraries):
#   TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
#   TENSORSHARP_GGML_NO_UPDATE=1 dotnet build TensorSharp.Server.Host -c Release
# Logs and reports stay in the ignored --out directory. Record the ggml revision (bb877c0c), the driver and the file's sha256.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODEL=""; SPLIT=4; CTX=16384; PORT=5121; MAXTOK=256; OUT=$ROOT/artifacts/glm53/s5-vm
SYNTH=1; INPROC=1; CUDA=1; SERVER=1; LEGACY=1; LEGACYDLL=""
die() { echo "glm5next-spec-vm: $*" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --layer-split) SPLIT=$2; shift 2 ;;
    --ctx) CTX=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --skip-synthetic) SYNTH=0; shift ;;
    --skip-inproc) INPROC=0; shift ;;
    --skip-cuda) CUDA=0; shift ;;
    --skip-server) SERVER=0; shift ;;
    --skip-legacy) LEGACY=0; shift ;;
    --legacy-dll) LEGACYDLL=$2; shift 2 ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) die "unknown option $1" ;;
  esac
done
[[ -n "$MODEL" && -f "$MODEL" ]] || (( ! INPROC && ! CUDA && ! SERVER )) || die "--model must name the GGUF's first shard"
mkdir -p "$OUT"
export TENSORSHARP_GGML_NO_UPDATE=1
GPUS=$(seq 0 $((SPLIT - 1)) | paste -sd, -)
{
  echo "head $(git -C "$ROOT" rev-parse --short HEAD) ggml $(git -C "$ROOT/ExternalProjects/ggml" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  [[ -n "$MODEL" ]] && { echo "model $MODEL"; sha256sum "$MODEL" 2>/dev/null || true; }
} | tee "$OUT/provenance.txt"

tests() { # name, filter, extra env
  local name="$1" filter="$2"; shift 2
  echo "== $name"
  env "$@" TS_TEST_GGML_BACKEND=cuda CUDA_VISIBLE_DEVICES="$GPUS" dotnet test "$ROOT/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
    --filter "$filter" --logger "console;verbosity=detailed" > "$OUT/$name.log" 2>&1 || true
  grep -E "^\s+(Passed|Failed|Skipped) |Total tests|Passed!|Failed!" "$OUT/$name.log" | tail -60
}

(( SYNTH )) && tests synthetic-cuda \
  "FullyQualifiedName~Glm5NextRuntimeSpeculationTests|FullyQualifiedName~Glm5NextRuntimeConformanceTests|FullyQualifiedName~Glm5NextRuntimeGoldensTests"
(( INPROC )) && tests realweights-ggml-cuda "FullyQualifiedName~Glm5NextRuntimeRealWeightSpeculationTests" \
  TS_TEST_GLM53_GGUF="$MODEL" MAX_CONTEXT="$CTX"
(( CUDA )) && tests realweights-cuda "FullyQualifiedName~Glm5NextRuntimeRealWeightSpeculationTests" \
  TS_TEST_GLM53_GGUF="$MODEL" MAX_CONTEXT="$CTX" TS_TEST_GLM53_SPEC_BACKEND=cuda

if (( SERVER )); then
  HOSTDIR=$ROOT/TensorSharp.Server.Host/bin
  [[ -f "$HOSTDIR/TensorSharp.Server.Host.dll" ]] || die "build the server first (see the header)"
  arms=("runtime ngram" "runtime draft-head")
  if (( LEGACY )) && [[ -n "$LEGACYDLL" ]]; then
    [[ -f "$LEGACYDLL" ]] || die "--legacy-dll names no file: $LEGACYDLL"
    arms=("legacy ngram" "${arms[@]}")
  fi
  for entry in "${arms[@]}"; do
    read -r arm kind <<< "$entry"
    dll=$HOSTDIR/TensorSharp.Server.Host.dll; [[ $arm == legacy ]] && dll=$LEGACYDLL
    log=$OUT/server-$arm-$kind.log
    echo "== server $arm --spec-type $kind ($dll)"
    env MAX_CONTEXT="$CTX" TS_SCHED_MAX_RUNNING_SEQS=4 CUDA_VISIBLE_DEVICES="$GPUS" TENSORSHARP_LOG_DIR="$OUT/server-$arm-$kind-logs" \
      dotnet "$dll" --model "$MODEL" --backend ggml_cuda --layer-split "$SPLIT" --host 127.0.0.1 --port "$PORT" \
      --spec --spec-type "$kind" --no-webui --no-skills --no-multi-agent --sampling-precedence request > "$log" 2>&1 &
    pid=$!
    start=$(date +%s)
    until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; do
      kill -0 "$pid" 2>/dev/null || { tail -20 "$log"; die "the $arm server exited during startup"; }
      sleep 5
    done
    echo "ready after $(( $(date +%s) - start ))s"
    python3 "$ROOT/eng/concurrent-spec-bench.py" --url "http://127.0.0.1:$PORT" --concurrency 1,2,4 --repeats 2 --max-tokens "$MAXTOK" \
      --server-log "$log" --label "$arm-$kind" --out "$OUT/spec-bench.jsonl" | tee "$OUT/$arm-$kind-bench.txt"
    kill "$pid"; wait "$pid" 2>/dev/null || true
  done
  [[ -f "$ROOT/eng/concurrent-spec-report.py" ]] && python3 "$ROOT/eng/concurrent-spec-report.py" "$OUT/spec-bench.jsonl" | tee "$OUT/spec-bench-report.txt" || true
fi
