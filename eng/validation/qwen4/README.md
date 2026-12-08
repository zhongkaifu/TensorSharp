# Qwen4-35B-A3B validation harness

Client-side tools that measure OpenAI-compatible servers with the same requests and timing. Prompt generation uses
`tokenizers` and charts use `matplotlib`. The HTTP clients use standard-library Python.

| Tool | What it measures |
| --- | --- |
| `long_context.py` and `long_context_vm.sh` | Long-context ingest, generation, and exact retrieval with strict usage checks and per-lane capacity records. The Python runner supports concurrent waves. |
| `plot_context_matrix.py` | TTFT and per-stream decode by hardware, context size, and offered concurrency, plus retrieval and run coverage. |
| `oai_bench.py` | Streaming throughput and latency: TTFT, decode tok/s per stream, aggregate output tok/s, at a given concurrency. |
| `quality_eval.py` | Greedy quality suites: sanity, GSM8K (first 50 test rows, `data/`), JSON schema output, tool calls, multi-turn recall, needle in a haystack (16K-128K tokens). |
| `run_lane.py` | Starts one local server on Linux or macOS, waits for its OpenAI endpoint, runs the latency, concurrency, and quality suites, then stops its process group. |
| `summarize_platform.py` | Combines matching long-context and concurrent receipts into one platform report with TTFT, prefill, decode, concurrency and quality charts. Requires matplotlib. |
| `compare_quality.py` | Compares every graded case between two quality receipts. Missing coverage, new errors, or a previously passing check that fails cause a nonzero exit, even when aggregate scores are unchanged. |
| `summarize_decode_trace.py` | Measures stable CUDA decode cycles in an Nsight Systems SQLite export, including kernel calls, launch geometry, duration, and gaps in observed GPU activity. |
| `scenarios.py` | Multi-turn KV reuse (thinking off and on) and an agentic tool loop, read from `usage.prompt_tokens_details.cached_tokens`. |
| `nonce_prompts.py` | Copies of a long prompt with a unique first line each, so TTFT never hits another request's prefix cache. |
| `make_ctx_prompts.py` | Long-context prompts (512 / 4K / 16K / 32K-token user messages) cut from WikiText-2 with the model's tokenizer. |

The long-context prompt files (`prompts/ctx*.txt`) are generated, not committed:

```bash
python3 eng/validation/qwen4/make_ctx_prompts.py wikitext-2-raw/wiki.test.raw tokenizer.json \
  eng/validation/qwen4/prompts 512 4096 16384 32768
```

then rename the outputs to `ctx512.txt`, `ctx4k.txt`, `ctx16k.txt`, `ctx32k.txt`.

For a speculative comparison, prepare the same throughput and retrieval manifests for every engine and keep generated
receipts under `docs/validation/` or `artifacts/`. Use `--repeats 4` with `long_context.py prepare` for one wave of four
clients. Use `--concurrency 4 --batches 1` with `long_context.py run` to launch the four distinct prompts together. Set
`--context-limit` to the configured **per-request** window including template and output space. Disable server prefix
caching and record the target quantization, KV dtype, draft method, actual draft counts, and any CPU offloading. The
throughput lane requires the full output budget and server-provided token counts. With `--retrieval-manifest`, the runner
then grades three exact codes per prompt on the same server using new input and normal EOS handling.

`plot_context_matrix.py --matrix MATRIX.json --output OUTPUT` reads the selected `status.json` receipts from paths
relative to `MATRIX.json`. The matrix defines `sizes`, `concurrency`, and `platforms`. Each platform maps engine labels
to `speculation` and `receipts` (a list of glob patterns). Use `blocked` for an engine-wide limitation and
`blocked_concurrency` for a map of specific concurrency widths to reasons. Select one qualified receipt per cell and
verify actual speculation from the receipt and server log. The CSV includes end-to-end aggregate output, TTFT p90,
and client-observed decode overlap.

To run a full lane, place the long prompts in `PROMPTS` and give the server command after `--`.

```bash
python3 eng/validation/qwen4/run_lane.py --engine tensorsharp --port 8080 --prompts PROMPTS \
  --results docs/validation/qwen4 --reasoning top -- \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model MODEL \
  --backend ggml_cuda --port 8080 --no-prefix-cache --no-spec --no-multi-agent --no-skills \
  --repeat-penalty 1.0 --sampling-precedence request
```

Typical runs (thinking off, greedy, fixed output length):

```bash
OFF='{"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"}}'
python3 eng/validation/qwen4/nonce_prompts.py eng/validation/qwen4/prompts/ctx4k.txt /tmp/ctx4k.jsonl 3 run1
python3 eng/validation/qwen4/oai_bench.py --base-url http://127.0.0.1:5000 --model MODEL --prompt-file /tmp/ctx4k.jsonl \
  --num-requests 3 --concurrency 1 --max-tokens 256 --ignore-eos --temperature 0 --extra-body "$OFF"
python3 eng/validation/qwen4/oai_bench.py --base-url http://127.0.0.1:5000 --model MODEL \
  --prompt-file eng/validation/qwen4/prompts/short8.txt --num-requests 16 --concurrency 8 --max-tokens 256 \
  --ignore-eos --temperature 0 --extra-body "$OFF"
python3 eng/validation/qwen4/quality_eval.py --base-url http://127.0.0.1:5000 --model MODEL \
  --suites gsm8k,json,tools,multiturn,niah --parallel 4 --max-context 32768 --out quality.json
python3 eng/validation/qwen4/scenarios.py --base-url http://127.0.0.1:5000 --model MODEL --out scenarios.json
```

Run TensorSharp.Server.Host with `--no-multi-agent --no-skills --repeat-penalty 1.0 --sampling-precedence request`
for comparisons. The other engines default to no repetition penalty. The request precedence lets the benchmark's explicit
sampling values reach the sampler when a serving preset pins different values. For a greedy comparison, check the
TensorSharp `chat.start` log for `sampling(temp=0,` on the measured requests. Keep results in the ignored
`docs/validation/` or `artifacts/`.

On a shared Mac, serialize builds and all engines' benchmark processes with the same advisory lock:

```bash
python3 eng/validation/exclusive-resource.py --lock artifacts/mac-compute.lock --label qwen4-metal \
  -- python3 eng/validation/qwen4/run_lane.py ...
```

Use that lock for native and managed builds too; unrelated desktop applications are outside its scope.
Keep each measured application in its own output directory and retain its source and binary hashes with the results.

Compare the same quality suite before and after a change, retaining response differences separately from graded failures:

```bash
python3 eng/validation/qwen4/compare_quality.py BASELINE/quality.json CANDIDATE/quality.json \
  docs/validation/quality-regressions.json
```

## CUDA decode traces

Collect a CUDA node trace (`--cuda-graph-trace=node`) over fixed-length, warmed decode at the target concurrency,
then export the `.nsys-rep` to SQLite. Use an unprofiled run for throughput. Summarize the GPU time window in which
the target batch width is active (timestamps are nanoseconds on the Nsight timeline).

```bash
python3 eng/validation/qwen4/summarize_decode_trace.py --sqlite docs/validation/profile/tensorsharp.sqlite \
  --start-ns 800000000 --end-ns 2350000000 --output docs/validation/profile/tensorsharp-decode.json
python3 eng/validation/qwen4/summarize_decode_trace.py --sqlite docs/validation/profile/sglang.sqlite \
  --start-ns 500000000 --end-ns 1700000000 --marker '^softcap_inplace_logits_kernel$' \
  --markers-per-cycle 1 --output docs/validation/profile/sglang-decode.json
```

The timestamps are examples from the Qwen4-35B-A3B 16-stream traces. TensorSharp's default marker occurs in its 30 GDN layers.
SGLang's logits soft cap occurs once per captured forward in the example. Adjust the marker for other engine builds and
verify the selected batch against request or scheduler logs. The script selects consecutive cycles with matching kernel
names, graph node IDs, and launch geometry, then trims two cycles at each end. When the graph correlation is available,
each cycle starts at its graph's first recorded kernel. Otherwise the marker kernel supplies the boundary.

Inspect the positive graph-node count and named kernels in the result before drawing conclusions. Repeated nodes establish
stable attribution for the observed work. Kernel duration sums can overlap on different streams. The activity union counts each
covered GPU timestamp once. Time outside that union, including any profiler overhead, cannot establish CPU idle or GPU utilization.


## 64K, 128K and 256K comparison

Prepare one common prompt manifest with the local Qwen4 tokenizer and a text corpus. The VM commands below use the
existing WikiText-derived 32K fixture, repeated with numbered sections. Use a larger corpus for distinct text throughout
each prompt. Every engine gets the same text at each length and repeat. The tokenizer sizes the user message. The runner
checks the engine's actual usage, including its chat template, and excludes missing usage, cached tokens, truncation,
and early termination from successful measurements. Each request has 128 output tokens by default.

```bash
cd /workspace/pr448
sglang-venv/bin/python ts/eng/validation/qwen4/long_context.py prepare \
  --tokenizer models/qwen4-hf-nvfp4/tokenizer-compat/tokenizer.json \
  --corpus prompts/ctx32k.txt --output long-context/prompts
TS_REVISION=SERVER_COMMIT TS_HOST_BIN=/path/to/server/bin \
  bash ts/eng/validation/qwen4/long_context_vm.sh tensorsharp ts-f16
bash ts/eng/validation/qwen4/long_context_vm.sh llama llama-f16
bash ts/eng/validation/qwen4/long_context_vm.sh vllm vllm-bf16
bash ts/eng/validation/qwen4/long_context_vm.sh sglang sglang-bf16
```

Each lane acquires the shared GPU lock and records the server command, precision, revision, GPU samples, complete usage,
and per-request failures under `/workspace/pr448/long-context/lanes`. Context capacity defaults to 262,400 tokens to
leave room for template and generated tokens beyond 262,144 input tokens. SGLang keeps that same request context
limit and reserves a separate KV pool: the context limit plus the output budget and 512 page-reservation tokens,
rounded up to 1,024 tokens (263,168 by default). `BENCH_SGLANG_KV_POOL_TOKENS` overrides the pool independently;
the launched command and notes record both limits. Set a larger pool for nondefault page sizes or reservations.
This separation also applies when passing a smaller context cap: a 16,407-token prompt and 128 fixed output
tokens need 16,641 pool tokens under SGLang's 64-token-page admission rule, so a shared 16,640-token limit can
leave the request waiting indefinitely. The launcher gives a 16,640-token context a 17,408-token pool.
The SGLang lane also disables its background server warmup. `/v1/models` can respond before that warmup
finishes, allowing its generation requests to overlap the measured workload. The harness's common short
warmup still runs before the benchmark. Keep startup duration separate from request TTFT.
An engine may fail startup or run out of
memory at that cap. Keep its original lane artifacts and run a separate lower-capacity lane for the points it can serve.
For example, this records 64K and 128K in a new vLLM lane, using a 131,328-token context cap.

```bash
BENCH_SIZES='65536 131072' \
  bash ts/eng/validation/qwen4/long_context_vm.sh vllm vllm-bf16-cap128k 131328
```

`BENCH_PREFILL_CHUNK`, `BENCH_GPU_UTIL` and `BENCH_KV_DTYPE` select engine-specific settings. Use a distinct lane name
for each configuration. TensorSharp, vLLM and SGLang use the same ModelOpt Safetensors checkpoint. The existing
llama.cpp lane uses the separately quantized UD-IQ4_XS GGUF for the same model family.

Report TTFT from the first emitted text delta. Effective prefill throughput divides the engine-reported input tokens by
TTFT and includes request, parsing and streaming latency. Decode throughput uses output tokens after the first divided
by the time from first to last text delta. The raw artifacts retain native timings when supplied. Medians use valid
requests only and preserve the number of attempts and failure reasons. Add `--plot` when matplotlib is available.

```bash
python3 eng/validation/qwen4/long_context.py summarize \
  --status docs/validation/qwen4-long-context/lanes/*/status.json \
  --output docs/validation/qwen4-long-context/report --plot
```

### Access-code retrieval

Use a separate manifest and lane directory for retrieval. Each prompt contains three distinct synthetic access codes
near 10%, 50%, and 90% of its input tokens. The manifest records each code's measured position and the complete
prompt hash. All engines read the same prompts, with prefix reuse disabled. The request lets the engine stop naturally
within the output budget. Scoring counts each exact, case-sensitive code appearing as a complete identifier in the
visible answer. A completed response can recover zero codes. Failed requests and inputs with unverifiable context
length are unavailable. This test measures retrieval of explicit facts from this corpus.

```bash
cd /workspace/pr448
sglang-venv/bin/python ts/eng/validation/qwen4/long_context.py prepare --retrieval \
  --tokenizer models/qwen4-hf-nvfp4/tokenizer-compat/tokenizer.json \
  --corpus prompts/ctx32k.txt --output long-context/retrieval-prompts
export BENCH_MANIFEST="$PWD/long-context/retrieval-prompts/manifest.json"
export BENCH_RESULTS="$PWD/long-context/retrieval-lanes"
TS_REVISION=SERVER_COMMIT TS_HOST_BIN=/path/to/server/bin \
  bash ts/eng/validation/qwen4/long_context_vm.sh tensorsharp ts-retrieval-f16
bash ts/eng/validation/qwen4/long_context_vm.sh llama llama-retrieval-f16
bash ts/eng/validation/qwen4/long_context_vm.sh vllm vllm-retrieval-bf16
bash ts/eng/validation/qwen4/long_context_vm.sh sglang sglang-retrieval-bf16
python3 ts/eng/validation/qwen4/long_context.py summarize \
  --status "$BENCH_RESULTS"/*/status.json --output long-context/retrieval-report --plot
```

Use the context cap and precision that successfully served each engine's throughput measurements. Include any
failed attempts alongside successful lanes. The summary records the count recovered, the count actually graded,
and the count expected from all attempted prompts.

To avoid repeating expensive model loading and kernel tuning, a `long_context.py run` throughput command may add
`--retrieval-manifest /path/to/retrieval-prompts/manifest.json`. It runs the original throughput requests first, then
natural-EOS retrieval at the same selected lengths on that server. The common short warmup runs once; no full prompt
is added before the timed throughput. Retrieval gets its own `<lane>-retrieval/status.json`, with links to the shared
server log, warmup and GPU samples. It has no second startup measurement. The GPU log covers the whole session;
`throughput_ended_utc` marks the end of the throughput phase. A retrieval failure returns nonzero while preserving the
original throughput cases. If server startup fails, `followup_started` remains false and no retrieval is attempted.
Keep prefix reuse disabled and validate cached-token usage as with separate sessions. Protocol and cleanup tests run
without a GPU using `python3 -m unittest eng/tests/test_qwen4_long_context.py -v`.

## Concurrent throughput and quality comparison

Copy each `run_lane.py` lane directory with its `status.json`, `c16.json`, `c16.jsonl`,
and `quality.json` receipts. The report command checks the prompt hash, request count,
sampling settings and complete token usage. It compares quality lanes with matching
suite settings, including the suite concurrency.

```bash
python3 eng/validation/qwen4/summarize_comparison.py \
  --lane TensorSharp artifacts/qwen4/lanes/tensorsharp \
  --lane llama.cpp artifacts/qwen4/lanes/llama \
  --lane vLLM artifacts/qwen4/lanes/vllm \
  --lane SGLang artifacts/qwen4/lanes/sglang \
  --note "Record the GPU, weight revisions and each engine’s KV dtype." \
  --output artifacts/qwen4/comparison --plot
```

The command writes Markdown and JSON, plus two PNG charts when matplotlib is
available. It retains incomplete lanes with their error reasons and returns a
nonzero status when evidence is missing or a lane had request errors.

For a combined platform report, write a manifest in the ignored evidence directory. Paths are relative to the manifest;
each engine may name several long-context lanes when capacity limits required separate runs. Use the same model and
prompt manifests across engines. Record distinct quantizations, KV precision, engine revisions and unavailable backends
in `notes`. Keep Mac and GPU reports separate, and include only the latest validated TensorSharp build in each chart.
When quality ran in an independent server session, add a `quality` directory to the engine entry, alongside `short`.
It must contain the original `run_lane.py` status and quality receipts. The report validates its protocol separately;
it does not imply that a serial quality suite was repeated at every measured concurrency level. If omitted, quality
continues to come from the `short` directory.

```json
{
  "title": "Qwen4 · platform and device",
  "sizes": [65536, 131072, 262144],
  "concurrency": [1, 4, 8, 16],
  "notes": ["Describe the weights, precision, hardware and coverage here."],
  "engines": [{
    "name": "TensorSharp backend",
    "throughput": ["long/throughput/status.json"],
    "retrieval": ["long/retrieval/status.json"],
    "short": "short/tensorsharp"
  }]
}
```

```bash
python3 eng/validation/qwen4/summarize_platform.py \
  --manifest docs/validation/qwen4/platform/manifest.json \
  --output docs/validation/qwen4/platform/comparison
```

The renderer rejects unfinished long lanes and mismatched prompts, token budgets or concurrent workloads. Missing or
failed measurements remain explicit, and coverage counts accompany the quality scores. A successful rendering means
the report was generated, not that all engines or scenarios passed. Charts are saved as both PNG and SVG.

For cold-request diagnosis, `long_context.py run --sample-process` records Linux `/proc` fault, CPU, I/O and memory
counters immediately before and after each measured request, including shared-server retrieval. These reads are
outside request wall timing. Missing or denied counters are explicit; they are not zero. The sampled PID is the
launched server process only, so use an unwrapped server command (not `nsys` or a launcher that forks the real server).
Counters exclude child processes; global file-cache values are not attribution to that PID. Snapshots are not atomic,
and deltas cover the complete request, not just prefill. Request UTC boundaries also align cases with GPU sampling.
