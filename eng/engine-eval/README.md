# engine-eval: one evaluation harness for every inference engine

`eng/engine-eval` compares inference engines (TensorSharp, llama.cpp, vLLM, SGLang, mlx-lm, ...) on the same model, from
the client, over the OpenAI-compatible HTTP API. Every engine receives the same request bytes, is timed the same way and
is scored by the same program. Results are JSONL rows that carry the engine, its version, the model file and its SHA-256,
the machine and the backend; `summarize.py` turns any set of result files into markdown tables.

It measures speed (time to ready, prompt processing, decoding, speculative decoding, concurrency), long context (answers
at depth, cost of asking several questions about one document, a long conversation), agent tasks (a tool-calling loop over
31 checked tasks), multimodal understanding (42 generated cases with known answers), structured output, quality parity
(task accuracy, greedy identity, determinism, perplexity), memory, and parallel requests (a scaling curve, realistic
mixes, long prompts at once, overload, and whether the answers under load are the answers given one at a time).

Image and video *generation* is not covered here (see `eng/media-eval`).

## Quick start

```bash
# once per machine: its own file, from an example (git ignores the copy); set its model and engine directories
cp eng/engine-eval/specs/machines/mac.example.json eng/engine-eval/specs/machines/mac.json

# one engine on one model: quick profile (a smoke test of every suite, minutes)
python3 eng/engine-eval/run.py --machine mac --engine tensorsharp --model gemma-4-e4b --quick \
    --out artifacts/engine-eval/mac-gemma4-quick.jsonl
python3 eng/engine-eval/run.py --machine mac --engine llamacpp --model gemma-4-e4b --quick \
    --out artifacts/engine-eval/mac-gemma4-quick.jsonl

# the measured comparison: full profile, one results file per machine and model family
python3 eng/engine-eval/run.py --machine mac --engine tensorsharp --model gemma-4-e4b --full \
    --out artifacts/engine-eval/mac-gemma4.jsonl
python3 eng/engine-eval/run.py --machine mac --engine llamacpp --model gemma-4-e4b --full \
    --out artifacts/engine-eval/mac-gemma4.jsonl
# speculative decoding: the same suites with another variant of the same engine
python3 eng/engine-eval/run.py --machine mac --engine tensorsharp --model gemma-4-e4b --full --variant spec \
    --suites speed,quality --scenarios decode,greedy --out artifacts/engine-eval/mac-gemma4.jsonl

# parallel requests: a suite with its own launch (more slots, a KV pool for several long prompts), run by itself
python3 eng/engine-eval/run.py --machine mac --engine tensorsharp --model gemma-4-e4b --full --suites parallel \
    --out artifacts/engine-eval/mac-gemma4.jsonl

python3 eng/engine-eval/summarize.py artifacts/engine-eval/mac-gemma4.jsonl --out artifacts/engine-eval/mac-gemma4.md
python3 eng/engine-eval/nll_parity.py --machine mac --model gemma-4-e4b --out artifacts/engine-eval/mac-gemma4.jsonl
```

One `run.py` invocation is one arm: (machine, engine, variant, backend, model, profile). It starts the engine, waits for
it, records what the engine says about itself, runs the suites, stops the engine. Rows are appended; **a rerun skips the
cells the file already holds** (`--retry-failed` reruns failed cells, `--force` everything), so a killed run continues
where it stopped. `--suites a,b` and `--scenarios x,y` select; `--set key=json` overrides one profile knob; `--url`
measures a server you started yourself (no load-time cells); `--dry-run` prints the launch command.

Run engines one after the other, never two at once on one device. For an A/B of builds or engines interleave the
arms (run the timing suites of A, B, B, A into separate files, or with `--force`) rather than A A then B B: the
box drifts.

On a shared machine use `run-slices.sh`: it runs a whole profile for several engines as bounded turns under the
machine's queue wrappers (timing slices under a "quiet" wrapper, the accuracy slice under the plain one), alternates
which engine goes first, and continues a slice that ran out of time in its next turn:

```bash
bash eng/engine-eval/run-slices.sh --machine nvidia --model gemma-4-e4b --profile full --engines "tensorsharp llamacpp" \
    --out results/nvidia-gemma4.jsonl --timing-wrapper "<queue command for timings>" --wrapper "<queue command>" \
    --slice-seconds 2040
```

`run.py --time-limit SECONDS` is the mechanism: it stops cleanly with exit code 124 and keeps every finished cell.
Slices 1-7 are the six suites of `--suites all`; slice 8 is the parallel suite, named explicitly (`--slices 8`).

Requirements: Python 3.9 or newer, standard library only. Pillow only to regenerate the media set (`gen_media.py`).

## Layout

| Path | Role |
|---|---|
| `run.py` | the driver: specs, launch, suites, results |
| `summarize.py` | results -> markdown tables, with the cross-arm checks |
| `nll_parity.py` | perplexity parity with each engine's own offline scorer (no server) |
| `gen_media.py` | generates the multimodal media set and its manifest (once; then copied between machines) |
| `package.sh` | assembles a self-contained copy for a machine without the repository |
| `run-slices.sh` | a whole profile for several engines as bounded turns under a job queue |
| `new_model_spec.py` | a model spec skeleton from a TensorSharp `--config` preset |
| `evalcore/client.py` | one chat request, streamed, with client-side timings |
| `evalcore/engines.py` | launch specs: start, readiness, stop, version, placement lines, the no-download preflight |
| `evalcore/records.py` | the JSONL recorder and resumption |
| `evalcore/machine.py` | machine description, memory sampler, page-cache eviction, cached file hashes |
| `evalcore/corpus.py` | the seeded English and Chinese corpus |
| `evalcore/profiles.py` | the `quick` and `full` profiles |
| `evalcore/agent_tools.py`, `agent_tasks.py` | the agent's seven sandboxed tools and the 31 tasks |
| `evalcore/mm_scoring.py` | answer scorers (exact, contains, closed choice, number, CER, ...) |
| `evalcore/loadgen.py` | closed-loop and open-loop load generators, error kinds, fairness and divergence statistics |
| `suites/*.py` | `speed`, `longctx`, `agent`, `multimodal`, `structured`, `quality` (= `--suites all`), and `parallel` (run by itself) |
| `specs/engines`, `specs/models`, `specs/machines` | what to launch, with which files, where |
| `tests/` | unit tests (`python3 -m unittest discover -s eng/engine-eval/tests`); `tests/mock_engine.py` is a stand-in engine that lets `test_driver.py` run the driver, every suite and `summarize.py` end to end without a model |

Reused from the repository (not duplicated): the four decode tasks of `eng/openai-engine-perf.py`, the task set of
`eng/validation/openai-task-eval.py` with `eng/validation/qwen4/data/gsm8k_test_first50.jsonl`, and
`eng/TeacherForcedNll` (through `nll_parity.py`).

## How requests are made the same for every engine

- The portable part of a request (messages, tools, tool_choice, response_format, max_tokens) is built by the suite; its
  SHA-256 is stored with every sample (`request_sha256`), and `summarize.py` reports whether all arms sent the same digests.
- Sampling is greedy for every request: `temperature 0, top_p 1, seed 1, presence_penalty 0, frequency_penalty 0`,
  streamed with `stream_options.include_usage`.
- What engines spell differently lives in the engine spec's `request` block and nowhere else: `base` (always sent),
  `no_think` / `think` (thinking is switched explicitly in every request; it is off in every suite), `no_cache` (sent by
  cells that must not reuse an earlier prompt).
- Cells that must not reuse a prompt also start the prompt with a unique line `[<16 hex>]` derived from the cell's
  coordinates (the same for every engine), because not every engine has a per-request cache switch. Cells that are about
  reuse (agent turns, questions on one document, the conversation) send neither.
- Prompt sizes are nominal token counts turned into characters of the harness corpus with a fixed ratio
  (`chars_per_token` in the model spec, default 4.6 English / 1.45 Chinese); every row stores the token count the engine
  reported, and rates use that count.

## Suites and metrics

All timings are taken on the client. `ttft_s` = send to the first streamed delta that carries text, reasoning or a tool
call. `decode_tok_s` = (completion_tokens - 1) / (last delta - first delta), for replies of more than 8 tokens.
`prefill_tok_s` = prompt_tokens / ttft_s. Token counts come from the server's `usage`. A timing cell reports the median of
its measured requests with min-max and n; one unmeasured warm-up precedes each timing cell (for prompts above
`speed.prefill.warmup_max_tokens` the previous size is the warm-up). The engine's own `timings` object is stored beside
the client's numbers where it sends one.

### speed

| Scenario | Cases | What is sent | Metrics |
|---|---|---|---|
| `ready` | `cold`, `warm` | the engine is restarted; `cold` drops the model files' page cache first | `first_reply_s` (launch to the end of a tiny first request), `ready_s` (launch to the readiness probe) |
| `prefill` | `0.5k` ... `256k` | corpus text of that size behind a unique line, 8 output tokens | `ttft_s`, `prefill_tok_s`, `prompt_tokens` |
| `decode` | `code`, `prose`, `zh`, `edit` | the decode tasks of `eng/openai-engine-perf.py`, 384 tokens | `decode_tok_s`, `ttft_s`, `completion_tokens` |
| `concurrency` | `1x`, `4x`, `8x`, `16x` | N of the decode tasks at once | `aggregate_tok_s` (all completion tokens / wall time), `request_decode_tok_s` (each request's own rate), `ttft_s` (median, p95), failed requests |

Sizes above the launch context are skipped with the reason, and so are the sizes after one that failed. Cold starts: the
eviction (Linux `posix_fadvise`, macOS `msync(MS_INVALIDATE)`) is checked with `mincore`, and the sample stores the
fraction of the files still cached (`evicted.resident_after`): a load is cold only when that is near 0.

**Speculative decoding** is the same suite under another `--variant` whose arguments turn the engine's best lossless
drafter on (`spec` in the shipped model specs). `summarize.py` pairs a variant with the engine's `plain` variant: decode
speed-up per task and whether the text is identical (same prompts, so it should be).

### longctx

| Scenario | Cases | What is sent | Metrics |
|---|---|---|---|
| `depth` | `<lang>-<size>` | one generated document with planted facts; 3 x `longctx.items` questions that share the document prefix | `accuracy_retrieval`, `accuracy_multihop`, `accuracy_aggregation`, `first_question_ttft_s` (the document is read), `later_question_ttft_s` (median, p95), `later_cached_fraction`, `prompt_tokens` |
| `decode` | `<size>` | a summary request after the English document | `decode_tok_s` at depth, `ttft_s` |
| `conversation` | `<lang>-<N>t` | N turns about one document; the engine's own answers stay in the history | `accuracy`, `first_turn_ttft_s`, `later_turn_ttft_s` (median, p95), `later_cached_fraction`, `wall_s` |

Retrieval: the access code of a named vault (the other vaults are distractors), at evenly spread depths. Multi-hop:
keeper -> locker -> item, and for every second item -> donating town; the facts are planted in shuffled order. Aggregation:
the sum of five invoices of one vendor, or the number of shipments to one city, among other vendors' and cities' entries.
English and Chinese. A code, item or town is right when the answer names it and none of the other codes, items or towns of
the document; a number is right when it is the last standalone number of the answer. Each sample stores the planted
depths, so accuracy can be broken down by depth.

### agent

A fixed client-side loop (`suites/agent.py`): one system prompt, seven tools (`list_dir`, `read_file`, `write_file`,
`edit_file`, `search_files`, `calc`, `run_python`) declared through `tools` with `tool_choice: "auto"`; tool calls are
executed in a throwaway sandbox directory and their results appended until a reply has no tool call, a request fails or
`agent.max_turns` is reached. 31 tasks in seven categories (file edits, multi-file search and fix, data wrangling, planning
with 5-15 calls, long tool output, parallel calls, error recovery; four in Chinese), each with a checker that inspects the
final sandbox and the answer.

| Scenario | Cases | Metrics |
|---|---|---|
| `tasks` | task id | samples only: one per turn and one per task (ok, why, turns, tool calls, tokens, isolation) |
| `summary` | `all`, category, `zh` | `success` (passed / tasks), `invalid_tool_calls`, `unparsed_tool_calls`, `cut_off_tasks`, `turns`, `wall_s`, `first_turn_ttft_s`, `later_turn_ttft_s`, `later_turn_total_s`, `later_turn_server_prompt_ms`, `cached_fraction`, `completion_tokens`, `prompt_tokens` |
| `concurrent` | `<N>x` | N agents at once: `success`, `wall_s`, `aggregate_tok_s`, `later_turn_ttft_s` |

Invalid tool call: unknown tool, arguments that are not a JSON object, unknown or missing parameters, a wrong JSON type;
it is answered with an error text and counted. Unparsed: a final reply whose text looks like a tool call the engine did not
return as `tool_calls`. Cut off: a reply that ended at `agent.max_tokens`. An engine that sends a tool call only when it is
complete shows the whole turn as TTFT on tool turns, so compare `later_turn_total_s` and the engine's own prompt time
between engines, not `later_turn_ttft_s` alone. Tools never reach outside the sandbox and there is no network tool;
`run_python` runs under `sandbox-exec` (macOS) or Landlock (Linux) where available, else with its static guards only (the
isolation that applied is recorded per task).

### multimodal

42 cases generated by `gen_media.py` with known answers, three visually different variants each (so every timed request
encodes an image the engine has not seen): OCR in English and Chinese, charts, tables, counting, colors, positions, a UI
screenshot mock, two and three images in one message, video as timed frames, the same content at 1568 px and 448 px,
spoken audio (`input_audio`), and a real video file (`video_url`). Request: the media parts first, then one text part
with the unique line and the question.

| Scenario | Cases | Metrics |
|---|---|---|
| category | case id | `accuracy`, `ttft_s`, `image_tokens_per_image` (prompt tokens minus a text-only twin's, per media item) |
| `summary` | `all`, category | `accuracy`, `ttft_s`, `media_ttft_extra_s`, tokens per item, `cer` for transcriptions |

The media set is generated **once** (fonts and the Pillow version change the pixels) and copied to the other machines;
`python3 gen_media.py media --check` verifies a copy against the manifest without Pillow. It is ignored by git. Real video
files measure each engine's own frame sampling, not identical model inputs.

### structured

Ten extraction and generation cases with a JSON schema and a known answer, each in two arms with the same prompt:
`constrained` (`response_format` of type `json_schema`) and `free` (the prompt alone asks for JSON).

| Scenario | Cases | Metrics |
|---|---|---|
| `constrained`, `free` | case id | `valid_json`, `schema_ok` (the harness's own validator), `correct` (the expected values), `reply_tok_s` (completion tokens / whole request time), `decode_tok_s`, `ttft_s`, `completion_tokens` |
| `summary` | `constrained`, `free` | the three counts over all cases, median `reply_tok_s` and `decode_tok_s`; the report gives the constrained / free ratio of `reply_tok_s` (an engine may validate a constrained reply before sending it, which leaves no streaming window to time) |

### quality

| Scenario | Cases | Metrics |
|---|---|---|
| `task_eval` | kind, `all` | `eng/validation/openai-task-eval.py` run unchanged (49 tasks + the first 50 GSM8K test questions): `accuracy` |
| `greedy` | prompt id | the text of 16 fixed prompts at temperature 0 (with per-token log-probabilities where the engine returns them); compared across arms by `summarize.py`: identical or not, the first diverging character, the top-2 log-probability gap there |
| `determinism` | `sequential`, `concurrent`, `cached` | `distinct_outputs` over repeats of one request (1 = deterministic), in sequence and at once; `equals_uncached` for the reused-prefix path |

An engine without a per-request cache switch serves the sequential repeats of one identical request from its prefix
cache, so for it `sequential` already covers the reused path. `openai-task-eval.py` executes model-written code for its
`code` kind (under `sandbox-exec` on macOS, in a plain child process elsewhere: run it on a disposable machine).

`nll_parity.py` scores the same text with each engine's own offline tool (the engine spec's `perplexity` block:
`llama-perplexity`; `eng/TeacherForcedNll`, built against the measured tree without rebuilding it; the same protocol:
the second half of every window of `--ctx` tokens) and writes `ppl` and `nll_per_token` rows with the per-window values;
`summarize.py` pairs the windows between arms (mean difference and its standard error). An engine without such a tool
is recorded as not measured: log-probabilities over HTTP are not available from every engine (TensorSharp's server
returns none), so they are not used for parity.

### parallel

Many requests at once: how much work gets done, how long each request waits, and whether the answers are still the
answers the engine gives one request at a time. **Run it by itself** (`--suites parallel`; it is not part of
`--suites all`): it has its own launch, with `parallel.slots` requests in flight (quick 8, full 32), `parallel.ctx_cap`
tokens for one request (24K / 48K, at most the model's `ctx`) and `parallel.kv_tokens` of KV for all requests together
(81,920 / 294,912). Each engine spec turns these into its own flags, and every row of the run carries them as `serving`:

| Engine | N requests in flight, C tokens each, a KV pool of K tokens |
|---|---|
| TensorSharp | continuous batching is on by default; `TS_SCHED_MAX_RUNNING_SEQS=N` (default 16), `TS_SCHED_NUM_BLOCKS=K/256` (default 65,536 tokens), `--max-context C` |
| llama.cpp | `-np N -kvu -c K --kv-unified-per-slot C` (one pool, C per slot; when it is full the newest request is paused and recomputed later) |
| vLLM / SGLang | `--max-num-seqs N --max-model-len C` / `--max-running-requests N --context-length C`; the KV pool is the GPU memory left after the weights |

A model that cannot hold the default pool on a machine gets its own sizes in the model spec
(`"machines": {"nvidia": {"profile": {"parallel.kv_tokens": 131072, "parallel.slots": 16}}}`) or with `--set`; cells that
need more slots or more KV than the launch has are skipped with the reason. Beside other suites
(`--suites speed,parallel`) the shared launch applies and most cells skip.

Requests are fixed bytes built from seeds, the same for every engine, each behind a unique first line unless the cell is
about reuse. A request that fails is a result: its kind is counted (`http_503`, `http_400`, `timeout`, `connection`,
`dropped_stream`, `error_event`, `no_usage`) and nothing is retried; a cell with such requests is `failed` and keeps its
numbers (`!k`), except under `overload`, where what happened is the result. **Closed loop** = N clients, each sends its
next request when its previous reply has ended. **Open loop** = arrivals at scheduled times whatever the engine does.

Efficiency:

| Scenario | Cases | What is sent | Metrics |
|---|---|---|---|
| `scaling` | `1x` ... `32x` | closed loop of short chats with long answers (`parallel.scaling.tokens`), `windows` windows of max(`min_requests`, level x `rounds`) requests after a warm-up wave | `aggregate_tok_s` (all completion tokens / wall time of a window; median of the windows), `speedup_vs_1x`, `scaling_efficiency` (speed-up / level), `request_tok_s` (each request's own decode rate: median, `p5`), `ttft_s` (`p50`, `p95`, max), `total_s` (send to last token: `p50`, `p95`), `jain_fairness` of the requests' rates ((sum x)^2 / (n sum x^2): 1 = equal), `errors` (+ `kinds`), `ttft_outside_prompt_s` (TTFT minus the engine's own prompt time, where it reports one: queueing shows here), `queue_wait_s` (only an engine that reports it), `peak_*` memory of the level, `in_flight_max` |
| `open_loop` | `<R>rps` | `parallel.open_loop.requests` short chats at seeded Poisson arrivals of R a second | the same latency metrics, `offered_rps`, `achieved_rps`, `send_lag_s` (how late the client itself was) |
| `mix` | `solo`, `<N>x` | `parallel.mix.requests` requests cycling through: short chat, ~2K-token retrieval answer, tool-calling turn (`tools`), JSON-schema answer, chat, ~8K-token document question, image question, retrieval; one at a time (`solo`) and N at a time | `wall_s`, `wall_speedup_vs_solo`, `aggregate_tok_s`, `pass` and `pass.<kind>` (each request's checked answer), `ttft_s.<kind>`, `total_s.<kind>`, `slowdown.<kind>` (total in the mix / total alone: who waits behind whom) |
| `longctx` | `<N>x-<size>` | N questions, each about its own document of that size, at once; one such request alone first | `solo_ttft_s`, `ttft_s` (p50, p95, min-max), `ttft_spread` (min / max TTFT: near 1 = the prompts were processed together, near 1/N = one after the other), `prefill_aggregate_tok_s` (all prompt tokens / time to the last first token), `prefill_gain_vs_solo` (against the lone request's prefill rate: 1 = no gain from concurrent prompts), `correct`, `wall_s` |
| `prefix` | `<N>x-<size>` | N questions that share one long system prompt and differ in the last line, at once (`wave1`), and N other questions about it `parallel.prefix.gap_s` after the first wave ended (`wave2`); before them one question alone about another document (`solo_cold`) and a second one about it (`solo_warm`) | per wave `*_ttft_s`, `*_cached_fraction` and `*_computed_tokens` (where the engine reports cached tokens), `*_wall_s`; `correct`. `wave1_ttft_s` max near `solo_cold_ttft_s` = the shared prompt was computed once; near N times it = computed for every request |
| `overload` | `short-<N>`, `long-<N>x<size>` | N short chats at once with N well past the slots; N long prompts at once that together exceed the KV pool | what happened, not a score: `completed`, `errors` (+ `kinds`), `truncated` (replies cut before their limit, prompts counted far below the others), `correct`, `ttft_s`, `wall_s`; the cell row has `behavior` (one sentence), `exceeds_slots`, `exceeds_kv_pool` and the warnings the engine logged meanwhile |

Speculation under concurrency is `scaling` under another `--variant` (`--variant spec --suites parallel --scenarios
scaling`); `summarize.py` pairs it with the engine's plain variant level by level (aggregate ratio, same text or not).

Quality under load:

| Scenario | Cases | What is sent | Metrics |
|---|---|---|---|
| `invariance` | `identical-<K>x`, `mixed-<K>x` | per prompt one fixed greedy request: alone (twice), K copies in flight together, and among K-1 different requests of other lengths (`mixed_repeats` waves) | `identical_to_solo` (replies byte-identical to the lone reply / replies), `first_divergence_char` and `first_divergence_token` (approximate: the reply's characters per token), `distinct_among_k`, `solo_repeat_identical` (the lone request twice: when this is not all, the engine differs from itself without any load). A fact per engine: greedy outputs may change at numerical near-ties when the batch changes. Never a failed cell |
| `crosstalk` | `<N>x` | N clients, `rounds` requests each; every request starts with its own session id and passphrase, has a context of its own length and asks for both | `contamination_events` (replies that hold another request's id or passphrase; zero expected, each one is a defect and a note), `own_answer_correct` |
| `integrity` | `stream-<N>x` | `parallel.integrity.requests` streams of different lengths at concurrency N, a quarter of them ending by themselves | passed / streams for: `finish_reason_present`, `done_marker_present` (`[DONE]`), `usage_present`, `length_consistent` (a reply cut at `max_tokens` has that many tokens, give or take the end token; no reply has more), `usage_monotonic` (where a stream carries several usage blocks), `text_intact` (no U+FFFD, no tokens without text), and, where the engine spec declares a tokenizer endpoint (`tokenize`), `usage_matches_text` (usage minus the tokens of the streamed text is 0 or 1) with `usage_minus_text_tokens` |
| `accuracy` | `tasks`, `agent`, `multimodal`, `structured` | the same items one at a time and `parallel.accuracy.concurrency` at a time; the engine is restarted between the two arms, so the second arm cannot reuse a prompt of the first (a server given with `--url` cannot be restarted: the cell row then says `restarted_between_arms: false`). `tasks` = the tasks, tools and checkers of `eng/validation/openai-task-eval.py` (+ GSM8K questions) sent by the harness's own client; `agent` = the first tasks of the agent suite; `multimodal` = the first picture cases; `structured` = the structured suite's own requests | `sequential_accuracy`, `concurrent_accuracy`, `verdicts_changed` (+ `flipped_to_fail`, `flipped_to_pass`), `texts_identical`, `sequential_wall_s`, `concurrent_wall_s`, `wall_speedup` (the same work done in parallel), `*_tok_s`; for `structured` also `*_valid_json`, `*_schema_ok` |

Sizes: the quick profile took 5.5 to 6 minutes an engine on an Apple M5 Pro with Gemma 4 E4B; the full profile is sized,
by estimate, for one 35-minute turn on a GPU with a mid-size model (`run-slices.sh` slice 8 continues in a next turn if
it is not). The KV pool is the knob to check per model and machine: llama.cpp allocates all of it at launch (Gemma 4
E4B: about 18 MiB per 1,000 tokens), TensorSharp as prompts arrive. `longctx` needs 68K tokens for 4x-16k, 137K for
8x-16k, 132K for 4x-32k and 265K for 8x-32k; everything else stays under 75K.
Limits: the client is one Python process with a thread per request in flight, and it opens a connection per request;
per-request `queue_wait_s` exists only for an engine that reports it; `first_divergence_token` is approximate; an
engine without a per-request cache switch serves the identical requests of `invariance` from its prefix cache after the
first one (`solo_repeat_identical` shows whether that path alone changes the text); open-loop rates are absolute, so
choose them for the model (`--set 'parallel.open_loop.rates=[r1, r2]'`: one well under and one near the closed-loop
throughput in requests a second).

### memory

While a suite runs, the launched process tree is sampled every 5 s (never `nvidia-smi -l`): RSS, on macOS
`phys_footprint` and the system's wired memory, on NVIDIA the memory the process holds and the device total. Each suite
ends with `memory/<suite>/peak` metric rows; the whole series is in `memory.tsv` in the run directory.

## Profiles

`--quick` (default): 16K launch context, 4 slots, prompts to 8K, 128-token decodes, 7 agent tasks (one per category), 13
multimodal cases (every category), 3 structured cases, part of the task evaluation, n = 3 for the cheap timing cells.
For smoke tests: its numbers are not results. `--full`: the model spec's context, 16 slots, prompts 0.5K to 256K (what
exceeds the context is skipped), 384-token decodes, concurrency 1/4/8/16, cold and warm starts, long-context sizes
8K/32K/64K/128K in English and Chinese, an 18-turn conversation over 24K tokens, every agent and multimodal case, every
structured case, 99 quality tasks, n = 3. Every knob is in `evalcore/profiles.py`; `--set key=json` overrides one and the
run row records the settings. The `parallel.*` knobs belong to the parallel suite, which launches the engine itself.

## Spec files

**Engine** (`specs/engines/<name>.json`): `launch.cmd` / `cwd` / `env` / `mkdirs` / `cleanup` (scratch directories of a
launch, removed when it has stopped; only inside the run directory), `ready` (probe path, timeout), `stop`,
`version` (commands whose output names the version; `fallback_var` for a tree without `.git`), `request` (`base`,
`no_think`, `think`, `no_cache`), `capabilities` (`tools`, `vision`, `audio`, `video`, `json_schema`, `logprobs`),
`log_lines` (regexes of the engine's placement and memory lines, copied into the run row: read them before trusting a
comparison), `log_warnings` (lines that spoil a comparison, reported as notes), `abort_patterns` (lines that stop a
launch), `serving` (the launch flags and environment variables that size concurrent serving: their effective values go
into every row), `tokenize` (the tokenizer endpoint, if any), `vars` (defaults of the spec's own variables). `{name}` in
any string is a variable; `{"if": "name", "args": [...]}` / `{"unless": ...}` are conditional list items, and
`{"if": "name", "value": "..."}` is a conditional environment entry. `kv_tokens` (a KV pool in tokens) is set by the
parallel suite's launch, a spec variable or `--var`; a spec uses it only inside such conditions, so other launches
do not change.

**Model** (`specs/models/<name>.json`): `model`, `family`, `ctx` (the context both engines are launched with),
`capabilities`, `chars_per_token`, `files` (names searched under the machine's `models_root`; they become variables),
`sha256` (declared hashes; undeclared files are hashed once and cached), and per engine `engines.<engine>`: `args` (how
this engine is given the model), `variants` (`plain`, `spec`, ... = extra arguments), `vars`, `env`. `profile` holds
profile knobs this model needs to differ (e.g. a smaller `parallel.kv_tokens`); `--set` still wins. A `machines.<name>`
block overrides any of this for one machine.

**Machine** (`specs/machines/<name>.json`, your own copy of a `.example.json` there; git ignores it): `machine`,
`models_root` (absolute or `~` paths), `backend` per engine, and `engines.<name>.vars` (where each engine is installed).
An entry may point at a spec with `"spec": "llamacpp"`, so two builds of one engine run under two names (`--engine
llamacpp`, `--engine llamacpp-release`) and stay apart in the results.

### Adding an engine

1. Copy `specs/engines/llamacpp.json`; write the launch command with `{port}`, `{ctx}`, `{parallel}`; set the readiness
   path, the version probe and the request spellings (how thinking is turned off, how prompt caching is turned off).
2. Declare its capabilities honestly: a suite skips, with the reason, what an engine or model does not declare.
3. Add `engines.<name>` to each model spec it can serve (its arguments, its weights under `files`), and its install
   location to the machine files.
4. `run.py --dry-run`, then `--quick --suites speed`, then read the run row's `engine_lines`: confirm the device, the
   offload and the context are what you meant to compare.

An engine that reads other weights than the GGUF (safetensors, MLX, its own pack) gets its own `files` entries; say so in
the model name or variant, since every speed number then needs the quality numbers beside it.

### Adding a machine

Copy an example in `specs/machines/` to `<name>.json` there and set the paths. The copy names one computer's own
directories: git ignores it, and `package.sh` takes it along. Rules that keep a launch from downloading weights:

- `models_root` holds absolute paths (or `~`, expanded with the real home before anything is launched). Never derive a
  model path from `$HOME` in a command that also redirects `HOME`: the TensorSharp spec gives the server an empty `HOME`
  (its saved MCP servers would otherwise add their tool definitions to every request).
- Every file the model spec names is resolved to an existing absolute path before the engine starts; if one is missing
  the run ends with the failed cell `run/launch/weights` ("weights not local") and nothing is started.
- A TensorSharp `--config` preset downloads the files it does not find and has no switch against it. Before a preset
  launch the harness reads the preset, exports `TENSORSHARP_MODELS` as the first `models_root` that holds all of the
  preset's files, and refuses to start when there is none. Options given on the command line (`--model`, `--mmproj`,
  `--draft-model`) are not downloaded by the host and are not required.
- A download line in the engine log during startup stops the launch (`abort_patterns`).

### Adding a model

`python3 eng/engine-eval/new_model_spec.py config/<preset>.json > specs/models/<name>.json` writes a skeleton from a
preset (files, pinned hashes, both engine blocks); or copy `specs/models/gemma-4-e4b.json`. For TensorSharp prefer `["--config", "config/<preset>.json"]` (the preset carries
the family's tuned settings; `--sampling-precedence request` in the engine spec makes the harness's greedy sampling win
over the preset's) and add `--no-spec` to the `plain` variant when the preset names a drafter. Give llama.cpp the same
files and whatever offload flags the machine needs under `machines.<name>`. Check `chars_per_token` once per family: the
`prompt_tokens` of the `prefill` cells should be near the nominal sizes.

## Results

Row kinds: `run` (one per launch: command, environment, versions, files and hashes, machine, load average, the engine's
placement lines, time to ready, profile settings), `sample` (one request or scored item with its raw timings and text),
`metric` (`value` = median or passed / n, `n`, `min`, `max`, `values`, `failed`, `unit`, `better`), `cell` (status `ok`,
`failed` or `skipped` with the reason), `note`, `run_end`. A skipped cell is "not measured" with its reason and is never
a result; a cell the model answers wrongly is a measured cell.

`summarize.py` prints one section per machine, model and profile: the arms with their run conditions, whether all arms
sent the same requests, one table per suite and scenario (median [min-max] n; `+` for n < 3, `!k` for failed requests,
`n/m` with the reason), ratios against the reference arm, greedy output identity between arms, each engine's variants
against its plain variant, and the cost of the schema constraint. `--detail` adds the per-task and per-case tables.

## Running on a machine without the repository

`eng/engine-eval/package.sh <dir>` copies the harness, the media set and the reused repository files (under `_repo/`)
into `<dir>`; rsync it anywhere and run `python3 <dir>/run.py ...`. Generate the media once
(`python3 eng/engine-eval/gen_media.py eng/engine-eval/media`, needs Pillow and the fonts it names) before packaging.

## Known traps (read before trusting a number)

- **TensorSharp presets pin sampling**, and the server's default precedence ignores a request's temperature: the spec
  passes `--sampling-precedence request`. Its default `repeat_penalty` is 1.1: the spec sends 1.0.
- **TensorSharp's KV block pool** defaults to 65,536 tokens (raised to one model context) and its scheduler runs at
  most 16 sequences at once: many concurrent long prompts wait or are preempted. The spec reports `preempting` /
  `waits for capacity` log lines as warnings. The parallel suite sizes both (`serving` in its rows); the other suites
  run on the defaults.
- **llama.cpp divides `-c` among `-np` slots** unless the KV is unified: the spec passes `-kvu`, and the run row keeps the
  `n_ctx_slot` line. In the other suites one pool of `ctx` tokens is shared by all slots; the parallel suite gives the
  pool its own size and each slot `ctx` (`--kv-unified-per-slot`).
- **Completion tokens**: llama.cpp counts one more per reply than TensorSharp (the end token); rates over 100+ tokens
  move by under 1%.
- **Tool turns and TTFT**: see the agent suite above.
- **Image sizing**: engines resize images by their own rules (TensorSharp fills Gemma 4's 280-token budget; llama.cpp
  does not upscale small images), so tokens per image differ; they are reported.
- **A shared machine**: a number taken beside another heavy job is not a measurement. The run row stores the load
  average; use the machine's own queueing for model runs.
