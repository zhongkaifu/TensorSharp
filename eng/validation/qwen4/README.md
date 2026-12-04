# Qwen4-35B-A3B validation harness

Client-side tools that measure any OpenAI-compatible server (TensorSharp.Server.Host, llama-server, vLLM, SGLang) the
same way, so the engines can be compared on equal terms. Standard-library Python only, except `make_ctx_prompts.py`
(needs `tokenizers`).

| Tool | What it measures |
| --- | --- |
| `oai_bench.py` | Streaming throughput and latency: TTFT, decode tok/s per stream, aggregate output tok/s, at a given concurrency. |
| `quality_eval.py` | Greedy quality suites: sanity, GSM8K (first 50 test rows, `data/`), JSON schema output, tool calls, multi-turn recall, needle in a haystack (16K-128K tokens). |
| `run_lane.py` | Starts one local server on Linux or macOS, waits for its OpenAI endpoint, runs the latency, concurrency, and quality suites, then stops its process group. |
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

To run a full lane, place the long prompts in `PROMPTS` and give the server command after `--`.

```bash
python3 eng/validation/qwen4/run_lane.py --engine tensorsharp --port 8080 --prompts PROMPTS \
  --results docs/validation/qwen4 --reasoning top -- \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model MODEL \
  --backend ggml_cuda --port 8080 --no-prefix-cache --no-spec --no-multi-agent --no-skills --repeat-penalty 1.0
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

Run TensorSharp.Server.Host with `--no-multi-agent --no-skills --repeat-penalty 1.0` for comparisons: the other
engines default to no repetition penalty. Keep results in the ignored `docs/validation/` or `artifacts/`.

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
