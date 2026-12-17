#!/usr/bin/env bash
# The VM part of stage S4 (serving) of the GLM-5.3 Flash migration (docs/design/glm53flash-unified.md §7.2), on the campaign's
# 4x A40 box, in three parts (each its own log under --out; the Mac part is InferenceWeb.Tests' Glm5NextRuntimeServingTests):
#
#   1. synthetic: the serving suites on the ggml_cuda pin (Glm5NextRuntimeServingTests, Glm5NextRuntimeConformanceTests; their
#      "ggml" rows run ggml_cuda, the managed rows run too) - minutes, no weights;
#   2. in process on real weights: Glm5NextRuntimeRealWeightServingTests (ggml_cuda, whole-layer stages over every visible GPU):
#      C = 4 concurrent requests == each alone (partings classified by teacher forcing, near-tie <= 0.05 nat), the legacy's own
#      arm as context, and the multi-turn conversation (plain and with the reasoning dropped, then an identical resend) with the
#      runtime's reuse per turn >= the legacy's and every reused turn's reply a cold run's up to a near-tie;
#   3. through the real server (unless --skip-server): the legacy's server (--legacy-dll: a build before the stage S10 switch,
#      main 94e7ffdc) and this tree's TensorSharp.Server.Host (the runtime family on ggml_cuda since the switch) with --backend ggml_cuda --layer-split N, each driven by
#      eng/concurrent-parity.py (--n 4) and eng/validation/multiturn-reuse.py (--surface openai, thinking on and off, the same
#      nonces on both arms), then one summary table (reuse and waste per turn, runtime vs legacy; C = 4 identical counts).
#
# Usage: eng/validation/glm5next-serving-vm.sh --model PATH [--layer-split 4] [--ctx 16384] [--port 5120] [--turns 5]
#            [--max-tokens 256] [--out artifacts/glm53/s4-vm] [--skip-synthetic] [--skip-inproc] [--skip-server] [--skip-legacy]
#            [--legacy-dll PATH (required for the legacy server arm)]
# --model is the first shard of the GGUF (D6: UD-Q3_K_XL). Build first (the hosts' output directory holds the native libraries):
#   TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
#   TENSORSHARP_GGML_NO_UPDATE=1 dotnet build TensorSharp.Server.Host -c Release
# Logs and reports stay in the ignored --out directory. Record the ggml revision (bb877c0c), the driver and the file's sha256.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODEL=""; SPLIT=4; CTX=16384; PORT=5120; TURNS=5; MAXTOK=256; OUT=$ROOT/artifacts/glm53/s4-vm; LEGACY_DLL=""
SYNTH=1; INPROC=1; SERVER=1; LEGACY=1
die() { echo "glm5next-serving-vm: $*" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --layer-split) SPLIT=$2; shift 2 ;;
    --ctx) CTX=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --turns) TURNS=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --legacy-dll) LEGACY_DLL=$2; shift 2 ;;
    --skip-synthetic) SYNTH=0; shift ;;
    --skip-inproc) INPROC=0; shift ;;
    --skip-server) SERVER=0; shift ;;
    --skip-legacy) LEGACY=0; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) die "unknown option $1" ;;
  esac
done
[[ -n "$MODEL" && -f "$MODEL" ]] || (( ! INPROC && ! SERVER )) || die "--model must name the GGUF's first shard"
mkdir -p "$OUT"
export TENSORSHARP_GGML_NO_UPDATE=1
GPUS=$(seq 0 $((SPLIT - 1)) | paste -sd, -)
{
  echo "head $(git -C "$ROOT" rev-parse --short HEAD) ggml $(git -C "$ROOT/ExternalProjects/ggml" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  [[ -n "$MODEL" ]] && echo "model $MODEL"
} | tee "$OUT/provenance.txt"

tests() { # name, filter, extra env
  local name="$1" filter="$2"; shift 2
  echo "== $name"
  env "$@" TS_TEST_GGML_BACKEND=cuda CUDA_VISIBLE_DEVICES="$GPUS" dotnet test "$ROOT/InferenceWeb.Tests/InferenceWeb.Tests.csproj" -c Release --no-build \
    --filter "$filter" --logger "console;verbosity=detailed" > "$OUT/$name.log" 2>&1 || true
  grep -E "^\s+(Passed|Failed|Skipped) |Total tests|Passed!|Failed!" "$OUT/$name.log" | tail -40
}

(( SYNTH )) && tests synthetic-cuda "FullyQualifiedName~Glm5NextRuntimeServingTests|FullyQualifiedName~Glm5NextRuntimeConformanceTests"
(( INPROC )) && tests realweights-inproc "FullyQualifiedName~Glm5NextRuntimeRealWeightServingTests" TS_TEST_GLM53_GGUF="$MODEL" MAX_CONTEXT="$CTX"

if (( SERVER )); then
  HOSTDIR=$ROOT/TensorSharp.Server.Host/bin
  [[ -f "$HOSTDIR/TensorSharp.Server.Host.dll" ]] || die "build the server first (see the header)"
  arms=(runtime); (( LEGACY )) && arms=(legacy runtime)
  (( ! LEGACY )) || [[ -f "$LEGACY_DLL" ]] || die "--legacy-dll must name the legacy's TensorSharp.Server.Host.dll (a build before the switch), or pass --skip-legacy"
  for arm in "${arms[@]}"; do
    dll=$HOSTDIR/TensorSharp.Server.Host.dll; [[ $arm == legacy ]] && dll=$LEGACY_DLL
    log=$OUT/server-$arm.log
    echo "== server $arm ($dll)"
    env MAX_CONTEXT="$CTX" TS_SCHED_MAX_RUNNING_SEQS=4 CUDA_VISIBLE_DEVICES="$GPUS" TENSORSHARP_LOG_DIR="$OUT/server-$arm-logs" \
      dotnet "$dll" --model "$MODEL" --backend ggml_cuda --layer-split "$SPLIT" --host 127.0.0.1 --port "$PORT" \
      --no-webui --no-skills --no-multi-agent --sampling-precedence request > "$log" 2>&1 &
    pid=$!
    start=$(date +%s)
    until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"'; do
      kill -0 "$pid" 2>/dev/null || { tail -20 "$log"; die "the $arm server exited during startup"; }
      sleep 5
    done
    echo "ready after $(( $(date +%s) - start ))s"
    python3 "$ROOT/eng/concurrent-parity.py" --url "http://127.0.0.1:$PORT" --n 4 --max-tokens "$MAXTOK" --out "$OUT/$arm-c4.json" | tee "$OUT/$arm-c4.txt"
    for think in on off; do
      python3 "$ROOT/eng/validation/multiturn-reuse.py" --url "http://127.0.0.1:$PORT" --surface openai --think "$think" --turns "$TURNS" \
        --max-tokens "$MAXTOK" --nonce "glm5next-s4-think-$think" --out "$OUT/$arm-think-$think.json" | tee "$OUT/$arm-think-$think.txt"
    done
    kill "$pid"; wait "$pid" 2>/dev/null || true
  done
  python3 - "$OUT" "${arms[@]}" <<'EOF'
import json, os, sys
out, arms = sys.argv[1], sys.argv[2:]
def load(name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None
for think in ("on", "off"):
    reps = {a: load(f"{a}-think-{think}.json") for a in arms}
    print(f"thinking {think}: turn  " + "  ".join(f"{a:>28}" for a in arms))
    n = max(len(r["turns"]) for r in reps.values() if r)
    worse = []
    for i in range(n):
        cells = []
        for a in arms:
            t = reps[a]["turns"][i] if reps[a] and i < len(reps[a]["turns"]) else {}
            cells.append(f"prompt {t.get('prompt')} reused {t.get('reused')} waste {t.get('waste')}")
        if "legacy" in reps and "runtime" in reps and reps["legacy"] and reps["runtime"] and i < len(reps["legacy"]["turns"]):
            lw, rw = reps["legacy"]["turns"][i].get("waste"), reps["runtime"]["turns"][i].get("waste")
            if lw is not None and rw is not None and rw > lw:
                worse.append(i + 1)
        print(f"  {i + 1:>4}  " + "  ".join(f"{c:>28}" for c in cells))
    print(f"  turns where the runtime re-forwards more of the previous turn than the legacy: {worse or 'none'}")
for a in arms:
    c = load(f"{a}-c4.json")
    if c: print(f"{a}: C = 4 identical to lone {c['summary']['identical_to_lone']}, aggregate {c['summary']['aggregate_tok_s']} tok/s, errors {len(c['summary']['errors'])}")
EOF
fi
