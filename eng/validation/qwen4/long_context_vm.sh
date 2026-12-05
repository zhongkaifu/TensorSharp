#!/usr/bin/env bash
# Launch one Qwen4 benchmark lane with the engine's native model and cache.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: $0 {tensorsharp,llama,vllm,sglang} LANE [CONTEXT_CAPACITY]" >&2
    exit 2
fi
engine=$1
lane=$2
limit=${3:-262400}
root=${BENCH_ROOT:-/workspace/pr448}
harness=$(cd "$(dirname "$0")" && pwd)
results=${BENCH_RESULTS:-"$root/long-context/lanes"}
manifest=${BENCH_MANIFEST:-"$root/long-context/prompts/manifest.json"}
port=${BENCH_PORT:-23728}
block=${BENCH_PREFILL_CHUNK:-1024}
output_tokens=${BENCH_OUTPUT_TOKENS:-128}
host_bin=${TS_HOST_BIN:-"$root/qwen4-sglang-parity/greedy-prefill-bin"}
hf="$root/models/qwen4-hf-nvfp4"
gguf="$root/models/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
hf_revision=7d83fac3c8f038eebf69d6373e332853fb5001a7
export PATH="/usr/local/cuda/bin:$root/dotnet:$PATH" CUDA_HOME=/usr/local/cuda
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export TENSORSHARP_HF_CACHE=${TENSORSHARP_HF_CACHE:-$root/cache}
reasoning=kwargs
weights="RadixArk Qwen4-35B-A3B ModelOpt NVFP4 ($hf_revision)"
case "$engine" in
    tensorsharp)
        : "${TS_REVISION:?Set TS_REVISION to the commit that built TS_HOST_BIN}"
        revision="$TS_REVISION"
        reasoning=top
        kv="${BENCH_KV_DTYPE:-f16}"
        cmd=(env "MAX_CONTEXT=$limit" TS_SCHED_MAX_RUNNING_SEQS=1 "TS_SCHED_MAX_BATCHED_TOKENS=$block"
             "TS_SCHED_SOLO_PREFILL_CHUNK=$block" "TS_KV_INITIAL_TOKENS=${TS_KV_INITIAL_TOKENS:-2048}"
             dotnet "$host_bin/TensorSharp.Server.Host.dll" --model "$hf" --backend ggml_cuda
             --host 127.0.0.1 --port "$port" --no-multi-agent --no-skills --no-prefix-cache --no-spec
             --no-webui --kv-cache-dtype "$kv" --repeat-penalty 1.0 --sampling-precedence request)
        ;;
    llama)
        revision=$(git -C "$root/llama" rev-parse HEAD)
        kv="${BENCH_KV_DTYPE:-f16}"
        weights="Qwen4-35B-A3B UD-IQ4_XS GGUF (two shards)"
        cmd=("$root/llama/build/bin/llama-server" --model "$gguf" --alias qwen4 --host 127.0.0.1
             --port "$port" -ngl 999 -np 1 -c "$limit" --kv-unified --kv-unified-per-slot "$limit"
             -b "$block" -ub "$((block < 512 ? block : 512))" --no-cache-prompt --cache-ram 0
             --flash-attn on --no-context-shift --cache-type-k "$kv" --cache-type-v "$kv" --reasoning off)
        ;;
    vllm)
        revision=${VLLM_REVISION:-"vLLM 0.1.dev26393+gf247de72b (day-0 image)"}
        kv="${BENCH_KV_DTYPE:-auto}"
        cmd=(env "PYTHONHOME=$root/images/vllm/usr" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
             "$root/images/vllm/usr/bin/python3.14" -m vllm.entrypoints.cli.main serve "$hf"
             --served-model-name qwen4 --host 127.0.0.1 --port "$port" --trust-remote-code
             --language-model-only --max-model-len "$limit" --max-num-seqs 1 --max-num-batched-tokens "$block"
             --gpu-memory-utilization "${BENCH_GPU_UTIL:-0.97}" --kv-cache-dtype "$kv"
             --no-enable-prefix-caching --engram-config '{"disk_offload":true}'
             --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
        ;;
    sglang)
        # Request context and KV pool capacity are different limits. With ignore_eos, SGLang
        # reserves a rounded input, an extra page, the output budget and a corner token.
        # A 16,407-token input plus 128 outputs needs 16,641 pool tokens at page size 64;
        # setting both limits to 16,640 leaves that request waiting forever for admission.
        if [[ ! $limit =~ ^[1-9][0-9]*$ || ! $output_tokens =~ ^[1-9][0-9]*$ ]]; then
            echo 'SGLang context and output token limits must be positive integers.' >&2
            exit 2
        fi
        # Reserve output tokens and two 256-token pages, then round the pool to 1,024.
        # Expose the pool independently for engines configured with larger pages/reservations.
        pool=${BENCH_SGLANG_KV_POOL_TOKENS:-$(((limit + output_tokens + 512 + 1023) / 1024 * 1024))}
        if [[ ! $pool =~ ^[1-9][0-9]*$ ]] || ((pool <= limit)); then
            echo 'BENCH_SGLANG_KV_POOL_TOKENS must exceed the request context capacity.' >&2
            exit 2
        fi
        revision=$(git -C "$root/sglang" rev-parse HEAD)
        kv="${BENCH_KV_DTYPE:-bf16}"
        cmd=(env MAX_JOBS=2 "PATH=$root/sglang-venv/bin:$PATH" "PYTHONPATH=$root/sglang-flashinfer-prebuilt"
             "$root/sglang-venv/bin/python" -m sglang.launch_server --model-path "$hf"
             --served-model-name qwen4 --host 127.0.0.1 --port "$port" --trust-remote-code
             --json-model-override-args '{"language_model_only":true}' --ple-offload-embedding
             --moe-runner-backend flashinfer_cutlass --kv-cache-dtype "$kv" --disable-shared-experts-fusion
             --disable-radix-cache --context-length "$limit" --max-total-tokens "$pool" --max-running-requests 1
             --skip-server-warmup
             --mem-fraction-static "${BENCH_GPU_UTIL:-0.94}" --chunked-prefill-size "$block"
             --cuda-graph-max-bs-decode 1 --cuda-graph-max-bs-prefill "$block" --reasoning-parser qwen4
             --tool-call-parser qwen4 --model-loader-extra-config '{"enable_multithread_load":false}')
        ;;
    *)
        echo "Unknown engine: $engine" >&2
        exit 2
        ;;
esac

# Document the few external settings that affect the selected TensorSharp
# routes. The runner also records the complete launched argument vector.
notes="prefill max batch=$block; ${BENCH_NOTES:-}"
if [[ $engine == sglang ]]; then notes+=" request context=$limit; KV pool tokens=$pool; background warmup disabled;"; fi
if [[ $engine == tensorsharp ]]; then
    while IFS= read -r setting; do
        notes+=" $setting;"
    done < <(env | LC_ALL=C sort | grep -E '^TS_(Q4E_|GGML_|SCHED_|KV_|UNIFIED_)' || true)
fi
if [[ $engine == vllm && $kv == auto ]]; then kv="auto (model BF16)"; fi
sizes=()
if [[ -n ${BENCH_SIZES:-} ]]; then
    read -r -a selected <<< "$BENCH_SIZES"
    sizes=(--sizes "${selected[@]}")
fi
cd "$root"
exec flock "$root/gpu.lock" python3 "$harness/long_context.py" run \
    --engine "$engine" --lane "$lane" --weights "$weights" --kv-dtype "$kv" \
    --revision "$revision" --notes "$notes" --port "$port" --context-limit "$limit" \
    --manifest "$manifest" --results "$results" --reasoning "$reasoning" --sample-gpu \
    --tokens "$output_tokens" --timeout "${BENCH_TIMEOUT:-1800}" "${sizes[@]}" -- "${cmd[@]}"
