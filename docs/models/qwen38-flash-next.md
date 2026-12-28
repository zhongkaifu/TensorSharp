# Qwen 3.8 Flash Next (`qwen4exp`)

[← back to model index](README.md) | [中文](qwen38-flash-next_zh-cn.md)

> **Multi-node execution:** on `ggml_cuda`, add `--tp-node-id` and `--tp-peers`
> to `--layer-split N` or `--tp N`; N is the GPU count on each node. Use the
> same checkpoint, build and numerical settings everywhere. See the
> [multi-node guide](../multi-node-inference.md) for launch order and limits.
> Historical local measurements below do not qualify distributed performance.

Qwen3.8-Flash-Next is a hybrid MoE: GatedDeltaNet recurrent layers interleaved
with full-attention layers (some behind Qwen Sparse Attention's indexer), a
PLE n-gram embedding block, ×4 hyper-connection streams and a 512-expert MoE.
The GGUF architecture id is `qwen4exp`. Weights:
[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
(multi-shard per quant directory; point `--model` at the `-00001-of-` shard;
image input needs its matching vision projector, such as `mmproj-BF16.gguf` or
`mmproj-F16.gguf`: the CLI loads it from beside the model when
`--image` is given, and the server needs `--mmproj`).

## Recommended presets

| Hardware | Preset | Files | Measured (2026-11-08) |
| --- | --- | --- | --- |
| Apple Silicon, 48 GB | `config/qwen3.8-flash-next.json` | ISTA-DASLab GSQ-RCO `Q2_0` (two shards, 66.4 GB) + DFlash2 Q4_K_M drafter, `ggml_metal` | M5 Pro: decode 51-94 tok/s, prompts of 2K-8K tokens 1,170-1,200 tok/s, four requests at once 86 tok/s (December 26, 2026), Strata's sanity checks 12/12 |
| NVIDIA, 32 GB VRAM + ~45 GB RAM | `config/qwen3.8-flash-next-cuda.json` | the same `Q2_0` + the shared MTP head, `--backend cuda` (the shared runtime on the CUDA graph executor) | not re-measured on the runtime; the removed direct-CUDA engine measured, on an RTX 5090: decode 131-250 tok/s, 4K / 16K / 100K prompt TTFT 1.0 / 4.2 / 30.4 s |
| Apple Silicon, UD-Q2_K_XL files | `config/qwen3.8-flash-next-ud-q2_k_xl.json` | UD-Q2_K_XL (four shards) + shared MTP head | M5 Pro: ~31 tok/s decode (the previous preset, with the upload of 2026-10-06) |

The `Q2_0` files are [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
(pinned at `ed59f920`) and the drafter is [incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF)
(pinned at `4f5a39be`); the presets download and verify them (sha256).

## How TensorSharp runs it

One implementation serves the family:

- Every backend (`ggml_metal`, `ggml_cuda`, `ggml_vulkan`, `ggml_cpu`, `cpu` and `cuda`) runs it on the shared decoder
  runtime (`Qwen4ExpRuntimeModel`). On `--backend cuda` its graphs run on the CUDA graph executor; see
  [Serving on `--backend cuda`](#serving-on---backend-cuda). It is the same runtime that serves Qwen 3.5. The family
  adds only its own parts:
  - the hyper-connection streams;
  - the sigmoid-gated recurrence;
  - the PLE layer, whose n-gram rows are gathered from the on-disk table;
  - QSA: dense up to the indexer's budget (2,051 cells on the shipped checkpoint), selecting whole blocks past it.
- `--backend mlx` is refused.

A step runs as one graph. On Metal, a step of more than 16 rows has nodes of TensorSharp's own in it, in the same command
buffers as ggml's:

- a GDN layer's whole recurrence;
- the hyper-connection reads and writes, and the dense products (GPUs with the Metal 4 tensor API: M5 and newer);
- the selected QSA attention over wide windows.

Every request has its own slot, so continuous batching, the prefix cache and tensor parallelism come from the shared
runtime. They are not family code. The same applies to:

- `--tp N`: per-rank graphs on `cuda`, `ggml_cuda` and `ggml_vulkan`.
- `--layer-split N`: whole-layer stages, and multi-node pipelines.
- Host experts with accelerator tiers: the routing profile is collected on discrete GPUs too, so the next load keeps
  each layer's most-routed experts in VRAM.
- Speculative decoding: the shared MTP head through `--draft-model mtp-*.gguf`, or a DFlash2 drafter.

`--tp T --layer-split P` runs the runtime's hybrid: every whole-layer stage runs its layers as per-rank graphs over its own
T devices (Qwen4ExpRuntimeTests.HybridRankGraphsMatchOneDeviceOnTheManagedCpu, simulated devices only).

Vision rides the Qwen3.5-VL tower with (T,H,W) IMRoPE positions. Multi-image and multi-turn image sessions are
supported.

Radix reuse can continue past an identical image or video span. A slot's copies carry:

- the M-RoPE delta;
- the PLE conv and n-gram histories;
- the QSA indexer cache;
- the rotary positions of the recent cells. QSA turns a block's pooled key at its first cell's position, which is not
  its KV index after media.

A long conversation with images therefore selects past the budget too. The GDN recurrence cannot rewind, so a cached
prefix is reused only when the new prompt extends it exactly.

Thinking can be switched on or off. With it off, the assistant turn opens with the closed, empty `<think>\n\n</think>`
block the published template emits. Replayed history keeps that exact suffix, so cached prefixes still match.

The published Qwen4Exp vision patch merger uses GELU(erf), separately from the transformer blocks'
`gelu_pytorch_tanh` ([Transformers v5.16.1 reference](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1705)).
TensorSharp keeps the tanh merger, which is the shipped projector's validated default:

- The delivered default passes 12/12 image cases.
- An erf trial passed 10/12.
- A same-build OCR control read blue `9364` as `9334` with erf.

The erf opt-in went with the removed implementation. See the
[image validation guide](../../eng/validation/qwen38-parallel-vision.md).

**Against `Qwen4ExpModel`**, measured against `main` (`032fdf24`, which still served it), 3.6K-token prompt:

| Route | Prefill | Decode |
|---|---|---|
| `ggml_metal`, M5 Pro, Q2_0 file | 3.95-4.15 s vs 3.95-4.23 s | 30.4 vs 30.3 tok/s |
| `ggml_cuda`, one A40, 30 GB tier | 6.09 s vs 6.54 s | 41.3 vs 41.4 tok/s |
| `ggml_cuda`, 2x A40, `--layer-split 2` | 2.64-2.69 s vs 2.80 s | 51.6 vs 51.1 tok/s |

Further notes:

- On `ggml_metal` the outputs are identical, and the runtime peaks at 35-36 GB wired against 39 GB.
- Slot capacities are whole multiples of 256 cells. ggml-cuda groups a KV head's queries only over keys whose length
  is a multiple of 256, and an exact-size slot (prompt plus `max_tokens`) had kept the layer-split decode at 48.4
  tok/s: a QSA layer's attention took 133 us against 26.
- With a 55-token prompt and 128 tokens on the two A40s, the runtime's first token comes at 345-398 ms against
  517 ms and the whole answer about 60 ms sooner, but its decode rate is 54.4 against 57.1 tok/s (open).
- `Qwen4ExpModel`'s goldens on the synthetic fixtures (`InferenceWeb.Tests/Fixtures/Qwen4ExpLegacy`) hold the runtime
  to its numerics.

### On the runtime on an M5 Pro, 2026-11-30

The Apple Silicon preset (`config/qwen3.8-flash-next.json`: GSQ-RCO `Q2_0` and the DFlash2 drafter on `ggml_metal`),
48 GB M5 Pro, ggml `bb877c0c`:

- **Quality.** A six-prompt greedy batch (fact, arithmetic, Chinese, code, an ordered list, a 3K-token needle) answers
  all six, its text byte-identical on `main` and this branch. Through the server (`eng/qwen38-engine-bench.py`): short
  chat, JSON object and schema, single and parallel tool calls, multi-turn (2.8-3.0K cached tokens a turn, follow-up
  TTFT 0.42-0.66 s), long generation and 2 / 4 concurrent requests pass; one of two runs of the image case read 7319 as
  7219; `quality_tasks` fails, the 2-bit model's known sums.
- **Speed through the server**, the expert tier pinned at 22.4 GB (`TS_MOE_HOT_TIER_GB`, 93% of the profiled routes):
  long-generation decode 55-67 tok/s on code, 36-41 on prose, 26-30 copying a passage; a 4.86K-token prompt's first
  token 5.4-5.7 s; two requests at once 36-39 tok/s in all, four 43-47 (the removed engine measured 55-56 on 2026-11-09).
  `main` measures the same.
- **The tier follows the memory macOS can give at load.** With 24.4 GB of it (other work left 7 GB compressed) the
  planner kept 11.2 GB of experts, 74% of the routes, and four requests ran 34-38 tok/s.
- **`--benchmark`** (512-token prompt, 128 fixed tokens, no drafter): 794 / 38.4 tok/s. llama.cpp master `77783978`
  on the same files, `llama-bench --n-cpu-moe 32` (random tokens, so other routes): 318 / 26.8.
- **A model reached through symbolic links** (a Hugging Face snapshot, a folder of links) was sized by its links:
  the routing profile's identity read 262 bytes for the two shards, so the load ran window-only expert slots (decode
  29 against 33 tok/s, the needle's prompt 4.8 against 3.2 s). Model files are now sized through their links
  (`ModelFileLength`).
- `--backend mlx` stays refused: 66 GB of files on a 48 GB Mac, and no MLX kernels for the indexer, the
  hyper-connections or the n-gram table.
- **December 26, 2026**, the same preset and Mac, `0e0c7deee` -> this version, medians of 3 through the server, every
  start with a full routing profile (16,220 experts, 22.4 GB): prompts of 0.5K / 2K / 8K tokens 744 / 974 / 1,001 -> 903 /
  1,174 / 1,201 tok/s; decode on code / prose / Chinese / an edit 80 / 50 / 45 / 67 -> 94 / 54 / 51 / 91 tok/s; one / two /
  four requests at once 75 / 66 / 49 -> 92 / 78 / 86 tok/s. Started without a profile, every slot filled on demand, this
  version was ready 3.6 s sooner and as fast on these prompts.
- **Concurrency after long requests (fixed).** Four requests decoded 66-69 tok/s in all on a fresh server and 49-51
  after a 4K-token prompt and a long answer in the same process (two: 57 -> 42). The tree of 2026-11-09 (the removed
  engine) held 63 either way, and a bisect found the commit that started it: the Qwen-VL tower's load-time warm-up
  (0abb5235, 2026-11-23) left the projector's weights bound on the GPU, 1.4 GB of wired memory a text-only server had
  never used, taken from what the host's experts are read through. The tower now skips the warm-up and drops its
  device copies after each request's images beside a model that serves experts from the host: four requests 66.0
  fresh and 67.3 after an image, a 4K-token prompt and a long answer (two 56.8 and 55.6); the first image's TTFT
  0.87 s, 1.06-1.16 with the warm-up. `--mmproj none` measured the same (65.8 / 68.6). Several sequences then verify 6
  rows in all instead of 8 (`Qwen4ExpRuntimeModel.ExpertVerifyRowBudget`; four or more decode plainly together): four
  requests 82.0 fresh and 81.6 after (two 57.3 and 55.1); the preset bench's two requests 43-50 and four 63-64 tok/s
  in all (36-39 and 43-47 above).

### On an A40, 2026-11-30

The NVIDIA preset (`config/qwen3.8-flash-next-cuda.json`: the same `Q2_0` shards with the MTP head on `--backend
cuda`), one A40 48 GB (sm_86, CUDA 13.2), 50 GB of host memory, ggml `bb877c0c`, `eng/qwen38-engine-bench.py`, two
runs each:

- **Speed.** Long-generation decode 141-151 tok/s on code, 107-117 on prose, 103-110 copying; a 4.86K-token prompt's
  first token 1.84-1.94 s, then 105 tok/s; an 18.7K prompt 7.4-7.5 s, then 109-116. Two requests at once 93-101 tok/s
  in all, four 135-144. llama.cpp master `77783978` on the same first shard (`llama-bench -fa 1`, no speculation):
  1,654 / 74.0 tok/s.
- **Concurrency.** Two requests together decoding about one request's speed is the model's cost, not a regression:
  every verify row routes its own ten of 512 experts, so a step costs about its rows (one sequence's 4-row window 19.5
  ms for 2.6 tokens, two sequences' 8 rows 31.7 ms for 4.4). The direct CUDA engine the runtime replaced (main
  `038fb303`, its GGML library built without CUDA) decoded 101 tok/s alone, 93 for two requests and 139 for four on the
  same prompts; the runtime 99, 109 and 158. Several sequences now verify 6 rows in all instead of 8
  (`Qwen4ExpRuntimeModel.ExpertVerifyRowBudget`: two 3 rows each, three 2 each, four or more decode plainly): two
  requests 118 tok/s, four 162 (the preset bench 102-104 and 142-143), the same after a 4K and a 16K prompt.
- **Quality.** Short chat, JSON, a tool call, multi-turn (2.9-3.0K cached tokens a turn), long generation and the
  concurrent cases pass, the concurrent answers all correct; `quality_tasks` fails on the 2-bit model's sums as on the
  Mac.

> **Historical sections.** The dated sections below that describe the GGML backends record `Qwen4ExpModel`, which was
> removed on 2026-11-13. That covers its token span, arenas, retained holders, one-token verify-row kernels and expert
> cache. Its GGML-only switches went with it (the verify-row kernels and commit, the arena decode, the QSA pool cache
> and sparse attention, the explicit layer split, PLE prefetch, Metal fusion, the erf vision merger and the
> retained-cache budget), as did the expert cache's `TS_HOST_MOE_EXPERT_CACHE_*` and the debug dumps; the sections
> below describe them by what they did. Setting one now stops the server or CLI at startup with a removal notice. The direct-CUDA
> engine (`Qwen4ExpCudaModel`, the Q4e kernels) that `--backend cuda` used to load was removed after it, and its switches
> stop the server or CLI at startup as well.
> Undated sections describe the runtime's behaviour; figures they quote from before 2026-11-13 were measured on the
> removed implementations.

## Vision encoder memory and validation

The shared Qwen-VL whole-encoder graph now writes CUDA attention tiles into one
output allocation, preserving the default attention arithmetic. On 2026-10-03,
the supplied photo produced 7,920 patches / 1,980 tokens with `mmproj-BF16.gguf`;
all 5,068,800 projected float32 values were bit-identical to the previous
encoder. Attention scratch fell from 394.8 MB to 343.6 MB (13%). One warmup
and three standalone samples measured a median of 2,947.4 ms versus 2,982.0 ms;
the small, noisy difference does not establish an end-to-end latency gain.

Experimental `TS_QWEN_VISION_F32=1` selected TensorSharp-owned streaming F32
CUDA attention for 72-wide heads: the same encoder measured 2,635.7 ms, an
11.6% improvement, with 36.5 MB of attention scratch. Its full-embedding
comparison failed the conservative minimum-row cosine gate (0.999856 versus
0.9999 required; aggregate relative L2 0.002069), so it stayed opt-in without
end-to-end model-quality qualification; the switch went with the legacy encoder in
2026-12 (the graph tower's choices are in [Qwen 3.5, § 4.5](qwen35.md#45-vision-encoder-qwenvlvisiontower)). Validation used a single RTX 3080
Laptop GPU (16 GB, WDDM, CUDA 12.6) and unchanged upstream ggml
`353b63b439f27ab2cc19dac97ab1681ba6d2d084`: 168 native numerical cases and ten
broader CPU regression targets passed, with no failures or skips. The numeric
cases comprise 78 existing attention cases and six vision cases on each of CPU
and CUDA; other projectors, videos and devices were not benchmarked. See the
[shared encoder checks](qwen35.md#45-vision-encoder-qwenvlvisiontower) for reusable
tools. Generated evidence stays in ignored `artifacts/qwen-ttft/`.

## Tool calling and agent workflows

`qwen4exp` returns structured tool calls through the Qwen ChatML output parser.
Both JSON and `<function=...><parameter=...>` bodies inside `<tool_call>` are
accepted, including streamed fragments and thinking-enabled responses. Generic
client tools return OpenAI `tool_calls` with call IDs and
`finish_reason: "tool_calls"`; built-in skill and code tools run through the
server's agent loop when configured.

XML parameters use the declared tool schema: string values such as `123`,
`true`, and JSON source stay strings. The parser removes one framing newline
on each side, retaining code indentation and additional blank lines. Literal
`</tool_call>` inside a parameter or JSON string does not terminate the call.
Incomplete parameters/functions do not become executable calls; a complete
body at EOS retains the existing recovery for an omitted outer closing tag.

Enable skills with `--skills-dir`, skill scripts with `--skills-allow-exec`,
and workspace file/shell tools with `--code-exec`. Editing uses `apply_patch`.
See [Agent Skills](../agent_skills.md) for execution and sandbox configuration.

Because the family renders tool declarations and has this parser, it is also
eligible, on the server, for [sub-agent delegation](../multi_agent.md), which is
on by default in the Web UI's chat (an API request asks for it with `multi_agent: true`)
and does not depend on skills or `--code-exec`. `--no-multi-agent` (or
`multi_agent: false` in a Web UI request) turns it off; the CLI
has no sub-agents. No delegation results are published for this family.

Reusable checks:

```bash
python3 eng/validation/validate-qwen38-tool-calls.py \
  --url http://127.0.0.1:5098 \
  --output docs/validation/qwen38-tool-calling/generic.json
python3 eng/validation/validate-release-agent-workflows.py \
  --url http://127.0.0.1:5098 --concurrency 1 \
  --output docs/validation/qwen38-tool-calling/workflows.json
```

The workflow check uses `eng/validation/fixtures/skills` as the server's skills
directory and verifies skill discovery/read/script execution, shell commands,
code generation, and read/patch/run workflows. Add `--thinking` to repeat with
reasoning enabled. `verify-agent-code-artifacts.py` independently executes the
final source artifacts against additional inputs. On a validation host started
with its sandbox disabled, pass `--sandbox-off` to both execution validators;
those reports establish functional execution only, not sandbox isolation.

Validation on 2026-09-19 used the supplied UD-IQ4_XS checkpoint on three NVIDIA
A40 GPUs (`ggml_cuda`, 15/16/17-layer split, MTP disabled), built against clean
upstream ggml `456172ec733a135778adcd32d00e576a58232e45`:

- 160 managed regression tests passed, with no failures or skips.
- All 12 ordinary generic-tool cases passed: weather, string-looking numbers /
  JSON source, and multiline Python with a trailing newline, each with streaming
  and thinking independently on/off. Each call also completed a tool-result
  round trip using its actual call ID.
- All required tools executed successfully across 12 skill/shell/code workflows.
  Four retained generated or edited programs passed independent execution with
  additional inputs. Strict final-answer checks passed 9/12 after separating
  pre-tool narration from the final turn; three responses added backticks or
  prose around the correct value and remain failures.
- All four literal-tool-marker stress prompts ended with EOS before completing
  the call. They remain failed end-to-end cases, although complete XML/JSON
  marker-containing calls pass parser regressions. The logs do not identify
  which terminal token was sampled; the tool-marker token IDs are not EOS IDs.

The VM denied user namespaces, so execution checks used an explicitly disabled
sandbox. This campaign tested one quantization and sequential requests; it did
not validate sandbox isolation, MTP, other devices, or performance. Full requests,
SSE events, artifacts, build provenance, and failures are retained in the ignored
`docs/validation/qwen38-tool-calling/` directory.

## Video input

A video reaches the model as an OpenAI Chat Completions `video_url` content
part carrying a base64 MP4, WebM or MOV data URI (remote URLs are not
fetched):

```json
{"type":"video_url","video_url":{"url":"data:video/mp4;base64,...","fps":1,"max_frames":8}}
```

`fps` (0 < fps ≤ 60) and `max_frames` (1–64) are optional; the defaults are
`VIDEO_SAMPLE_FPS` and a positive `VIDEO_MAX_FRAMES`, otherwise 1 fps and 16
frames, and a longer clip is sampled evenly across its length. The server
decodes the clip into ordered frames, each with its source time (frame index
over the probed frame rate, approximate for variable-rate clips), and the
Qwen-VL video layout takes over from there:

- **Temporal pairs.** The tower's patch embedding has two temporal slices
  (`v.patch_embd.weight` and `.weight.1`), so consecutive frames are merged
  two at a time exactly as the Qwen-VL processor stacks them; an odd clip
  repeats its last frame to complete the final pair. The processor samples at
  2 fps, so the frames it merges are 0.5 s apart, and TensorSharp pairs two
  sampled frames only when they are that close (at most
  `QwenVideoFrames.MaxPairedFrameGapSeconds`, 0.575 s). A sparser frame — the
  default 1 fps, or a long clip spread over `max_frames` — is a different scene,
  so it fills its own temporal patch (repeated, like a still image) and keeps
  its own time label. Pairing such frames blended them: a three-frame 1 fps
  clip of the cards 17, 42, 86 read back as `["12", "47", "86"]` and reads
  `["17", "42", "86"]` with a patch per frame. The cost is one patch per
  sampled frame instead of per two. Each pair is encoded on
  its own (the reference tower attends within one temporal patch only) and
  yields the same merged-patch token count as one still frame. The clip is
  resized as a whole against one video pixel budget
  (`Qwen35ImageProcessor.VideoMinPixels` / `VideoMaxPixels`), so every pair of
  a clip shares one grid; a frame count that cannot fit that budget even at the
  minimum grid is rejected.
- **Prompt layout.** The template renders a video part as
  `<|vision_start|><|video_pad|><|vision_end|>`, and that whole outer span is
  replaced — as the Qwen3-VL processor (transformers v4.57.1
  `processing_qwen3_vl.py`) does, with no second pair of delimiters around the
  clip — by one `<t seconds><|vision_start|><|video_pad|>…<|vision_end|>` block
  per pair, `t` being the pair's mean source time with one decimal. Because a
  pair's label loses its two frames' individual times (and a `max_frames` cap
  can select non-adjacent frames), the blocks are preceded by one text line,
  `Sampled video frame times in chronological order: 0, 1, 2 seconds.`, listing
  every sampled source time to the millisecond (`0.471`, not the probed rate's
  `0.47124812030075186`); the per-pair vision-token layout is unchanged.
  Two `video_url` parts in one message render as two clips. Still images in the
  same message keep their `<|image_pad|>` spans, in attachment order.
- **Encoding cache.** A pair's embedding is cached under both frame paths and
  the clip size, and invalidated when either frame file's size or timestamp
  changes (not only the later one).
- **Positions.** Each pair is positioned like a still image whose (T, H, W)
  coordinates start at the running position of that pair — the Qwen3-VL
  `get_rope_index` rule, which splits a video grid into per-pair entries — so
  consecutive pairs carry strictly increasing temporal M-RoPE ids, the label
  text between them advances the stream, and the text after the clip resumes
  past the last pair's grid. The QSA indexer's position history, MTP
  draft catch-up and the post-clip rotary/cache gap all record those same
  coordinates, so speculation and retained prefixes agree with the target.

What this is not: frames are sampled, not decoded by a temporal encoder, and
the frame times are the sampled source times rather than a re-timed 2 fps
stream. Frames uploaded through the Web UI carry no source time and stay
still images, one span each, as before. The full-checkpoint check is
`benchmarks/engine_comparison/validate_deepseek41_media.py` with the
`video_order` / `video_timestamp` scenarios against a served Qwen3.8 with its
`mmproj-BF16.gguf`.

## Thinking budget

With thinking on, a reasoning block that reaches `TS_THINKING_BUDGET` (default
75% of `max_tokens` from 512 up) is closed and the answer follows inside
`max_tokens`, in the server and in the interactive CLI. `</think>` is one
trained token (248069), and ahead of it the host writes Qwen's published
hand-over sentence ("Considering the limited time by the user, I have to give
the solution based on the thinking directly now."). Before 2026-09-29 the family
had no closing token, so a turn whose reasoning reached the budget was stopped
with an EMPTY answer (`finish_reason` `thinking_budget`): four concurrent
three-turn conversations with `max_tokens` 2000 on 4x A40 (`--tp 4` and
`--layer-split 4`) passed 0/4, every failure an empty turn. With the hand-over,
the same `--tp 4` run passed 4/4: the sentence closed four turns, every turn
answered, and every conversation reused its previous turn (turn 3: 1564-3482 of
1591-3509 prompt tokens).

## Continuous batching

Concurrent requests run on the shared runtime's per-request slots
(`StandardDecoderModel.Slots.cs`). A slot is one request's whole decoder state:
its attention K/V rows and the QSA layers' indexer keys on each layer's device,
in the configured KV dtype, and its recurrent states (the GDN conv window and
delta state and, on the PLE layers, the PLE conv history, the n-gram history and
the recent cells' rotary positions), plus its M-RoPE delta. A lone request runs
the single-sequence graphs on its bound slot; binding another request swaps
references, never bytes. A batched step packs every scheduled row of every
running request, decode rows and prompt chunks alike, into one activation: the
embeddings, norms, projections, hyper-connection mixers, experts and head run
once over all rows, while attention, the QSA selection and the recurrences run
per sequence on that sequence's slot. Under `--tp N` each rank holds its shard
of every slot; under `--layer-split N` each stage holds its layers' rows and
states.

A fresh slot starts small and grows on demand, in whole multiples of 256 cells
up to the context limit (ggml-cuda groups a KV head's queries only over keys
whose length is a multiple of 256). A new request whose slot does not fit
beside the running ones waits for one of them to finish
(`SequenceSlotUnavailableException`, which the scheduler re-queues); a lone
request always gets its slot, and the prefix cache gives up finished requests'
slots first. `TS_BATCHED_FUSED_DECODE=0` decodes each sequence in its own
forward (round-robin), whose output does not depend on which requests share a
step. With batching on, ggml picks some matrix kernels by row count, so a
batched step can round differently from a lone request's and greedy text can
part from it at a near tie.

`Qwen4ExpModel`'s per-sequence holders and its fused decode arena, which the
dated measurements below describe, were removed with it.

Reusable checks: [parallel text and request isolation](../../eng/validation/qwen4exp-concurrent-http.md)
and [parallel image content, attachment order and history](../../eng/validation/qwen38-parallel-vision.md).
The image guide includes pinned projector sources and hashes. Keep generated
reports in ignored `docs/validation/` or `artifacts/`; failed, skipped or
unavailable model/device cases are not passing validation.

### Local Metal validation, 2026-10-04

> **Historical (`Qwen4ExpModel`).** These runs measured the removed implementation's fused decode arena, with a
> native probe that was deleted with it; the figures are kept as a record.

Both requested checkpoints were exercised on an Apple M5 Pro with 48 GiB unified
memory, using unchanged ggml revision
`353b63b439f27ab2cc19dac97ab1681ba6d2d084`. The
native probe covered
widths 2, 3 and 4, 64 teacher-forced decode steps and two repetitions. All 4,728
retained prefill/decode/continuation comparisons measured max |Δlogit| = 0 and
zero greedy differences. Raw logit bitwise identity was not separately checked.
The aggregate native decode measurements were:

| Checkpoint | Fused decode tokens/s | Gain versus round-robin | Delivered image cases |
| --- | ---: | ---: | ---: |
| Base UD-Q2_K_XL | 23.86–25.61 | 17.37–50.77% | 12/12 passed |
| Uncensored IQ2_XXS | 18.70–26.82 | 15.04–35.36% | 4/12 passed; suite failed |

Matched two-request HTTP topic answers and exact markers agree between enabled
and round-robin configurations, with runtime evidence of fused execution. Across
two repetitions, topic throughput improved 7.01% for base and 8.18% for
uncensored; uncensored markers improved 0.71%. Base marker results were mixed:
the cold-first, prefix-cache-off pair was 3.08% slower, while the delivered
serial-before-parallel, prefix-cache-on pair was 11.705% faster in one repetition.
All matched requests in the latter pair reported zero cached prompt tokens;
workload order does not establish a cache-hit or warming cause. These measurements
support no uniform speedup or no-regression guarantee.

The delivered tanh-default image checks reproduce all earlier default answers:
16 completed base turns and 14 completed uncensored turns. Exact C=1/C=2 parity
holds for all eight base and seven uncensored completed turn pairs. The
uncensored checkpoint reads blue `9364` as `9324` in single-image OCR and also
fails both attachment-order checks. Its two blue-image follow-up requests were
unreached after incorrect initial OCR; they are untested and not passing. Exact
parallel parity therefore does not establish image-quality acceptance. These
two-card OCR/color/order/history checks and the text relevance/marker checks
cover a limited quality scope.

Evidence is retained in ignored `docs/validation/qwen38-parallel/` and
`artifacts/validation/qwen38-locality-{base,uncensored}-native/`. Native, paired
HTTP and delivered vision runs have distinct managed build identities; the
final native library is unchanged across those phases. Native rates exclude
HTTP/prefill, while HTTP rates include admission and prefill. The model files
exceed physical RAM, so paging, process/cache state and short measurements limit
performance conclusions. This validation does not qualify other devices,
CUDA/TP execution, broad factual/visual quality or long-context performance.
The image harness compares assembled content and request hashes; its raw SSE
framing and completion IDs remain unverified.

**Prefill shape remains a separate numerical caveat.** The scheduler prefills
a lone request in one large chunk (the smaller
of `TS_SCHED_SOLO_PREFILL_CHUNK` and `TS_SCHED_MAX_BATCHED_TOKENS`) and
concurrent requests in shares of the step budget, and this model's logits
can depend on the chunk size. Historical CUDA checks with `benchmarks/ChunkParityProbe` on
UD-Q2_K_XL over a three-GPU layer split, a 19,121-token prompt: the same 4096
chunking reproduces itself bit for bit (max |Δlogit| 0), while 1024- and
512-token chunks move the logits by up to 1.3 and flip greedy decoding at
near-ties — first at output token 9, where the top-2 margin is 0.002 (the
heading's first word). Holding the shape equal removes the effect: four
concurrent requests x three waves of a 2,928-token prompt that every request
prefills in one chunk (`TS_SCHED_PREFILL_CHUNK=4096`,
`TS_SCHED_MAX_BATCHED_TOKENS=16384`) came back byte-identical to solo, 12/12
over 512 tokens. Those results qualified the removed implementation's
round-robin workload and settings; they do not qualify the runtime's batched
steps or every concurrent workload. Prefill shape is not promised to be
width-invariant on CUDA.

## Retained-prefix reuse

The runtime's radix prefix cache serves `qwen4exp` as it serves Qwen 3.5
(`StandardDecoderModel.PrefixCache.cs`, `StandardDecoderModel.Checkpoints.cs`).
The stack has recurrent layers, so cache pages do not carry the running state
and the state cannot rewind:

- A finished request's slot is **donated** to the turn that continues it
  exactly, with no copy, and a finished primary cache that another request
  displaces is adopted as a retained slot. The slot carries everything the next
  step reads: K/V, the QSA indexer cache, the GDN state, the PLE conv and n-gram
  histories, the recent cells' rotary positions and the M-RoPE delta.
- **Prefix checkpoints** copy a slot's rows and states at a boundary every
  conversation shares and clone them into each new request that starts there.
  They can be written to and read from checkpoint files, so a later process
  running the same weights starts there too. An identical prompt sent again
  resumes at its end, with nothing prefilled.
- Reuse is **exact-prefix only**: a partial match re-prefills. It can continue
  past an identical image or video span; changed media or span boundaries cannot
  claim a state. Another conversation's state is copied only where conversations
  share their prompts (`--prefix-cache-isolation shared`, the server's default).
- Retained slots and checkpoints use the memory the running slots leave; the
  cache evicts them before a new request needs their room. A multi-node
  pipeline keeps no retained slots.

Evidence (synthetic fixtures, not trained-model acceptance or performance):
`InferenceWeb.Tests/Qwen4ExpRuntimeTests.cs` runs the prefix-cache conformance
script (capture, clones, donate/return/donate, settle then clone and primary
conversion, each continued and compared token for token with a cold run of the
same tokens) on the managed CPU and `ggml_cpu` with QSA dense and selecting,
and on `ggml_metal` and `ggml_cuda` with QSA dense
(`PrefixCacheReuseContinuesAsColdRuns*`).
`AnIdenticalPromptResumesAtItsEndOnTheManagedCpu` resends a prompt, decoding
plainly and with the MTP head drafting from the resumed state.
`ShiftedPositionsSelectAsThePlainPrompt*` and `MediaPositionsSelectAsTheManagedCpu*`
cover QSA's block selection at rotary positions that are not the KV index (media
spans and the text after them). `DeferredPrimaryCacheTests` covers the cache's
live-primary policy. `Qwen4ExpModel`'s retained holders
(`Qwen4ExpModel.RetainedCache.cs`), their retention budget and their tests were
removed with it.

## Single-GPU HTTP validation (2026-10-03)

The supplied UD-IQ1_M shards and BF16 projector were exercised through the Web
UI API with the original `20241021_022843061_iOS.jpg`, `请详细描述这幅图`, then
`请继续`. The machine was an i7-11800H with 32 GB RAM and one RTX 3080 Laptop
GPU with 16 GB VRAM. Both builds used GGML CUDA, default context and expert
placement, greedy sampling, repetition penalty 1, no skills or agent delegation,
and no speculative decoding. The owned streaming vision kernel remained off.
The original image produced 7,920 patches and 1,980 vision tokens.

| 128-token workflow | Original TTFT | Updated TTFT | Updated cache reuse |
|---|---:|---:|---:|
| Initial image question | 98.218 s | 45.981 s | 0/1,997 tokens |
| First `请继续` | 87.697 s | 2.381 s | 2,125/2,140 tokens |
| Second `请继续` | Not comparable | 1.243 s | 2,268/2,283 tokens |

The initial 128-token answer was identical. The first continuation had identical
input history but different output text; the second continuation therefore had
different histories between builds and has no qualified comparison. These are
single-pass observations, not an aggregate answer-parity or quality score.
The first two updated replies hit the 128-token cap; the third stopped after
124 tokens. GPU clocks, WDDM paging and the OS file cache were uncontrolled,
and model loading/startup warmup are excluded. The original image benchmark
followed two text requests, while the final image benchmark followed startup.
Do not attribute the entire first-request difference to vision attention alone.
The unchanged placement still runs routed experts for 40 of 48 layers on the
CPU, so a fresh 1,997-token multimodal prefill remains expensive.

A separate 1,024-token-limit run completed the initial image description at EOS
after 496 tokens; its beginning matched the original 128-token answer. Its
follow-up reused 2,494/2,508 tokens with 4.289 s TTFT, but hit the 1,024-token cap.
The saved descriptions contain unverified interpretive claims; there is no
uncapped original-build comparison or formal visual-accuracy grade.

Final CUDA cache coverage passed 13 distinct synthetic cases: 12 use supported
GDN/attention geometry with 64-wide attention heads; the small-buffer chunking
regression uses supported GDN geometry with 8-wide attention heads so its KV
buffers remain below 4,096 bytes. The physical two-GPU case was skipped. CPU
cache/ownership suites passed 410 cases with nine unavailable checks excluded;
26 focused adapter/failure tests passed after the final exception cleanup.
Upstream ggml remained unchanged at
`353b63b439f27ab2cc19dac97ab1681ba6d2d084`. Reproduction and comparison rules
are in [the HTTP benchmark guide](../../eng/validation/README-qwen-chat-cache-benchmark.md).
Generated reports, answers, provenance and coverage remain in ignored
`docs/validation/qwen-ttft/`; vision numerical evidence is under
`artifacts/qwen-ttft/`.

## Speculative decoding with the shared MTP head

Speculation is the shared runtime's, on every backend the family loads on
(`StandardDecoderModel.Speculative.cs`, `.BatchedSpeculative.cs`, `.Draft.cs`
and `.BlockDraft.cs`). Naming a drafter with `--draft-model` is the request to
speculate; `--no-spec` decodes without it.

- **The shared MTP head**, `--draft-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`
  (a single GGUF file, attached when the model loads): one NextN block after the
  trunk that reads the trunk's whole hyper-connection stream and chains its own.
  The family's defaults are windows of 3 drafts and a confidence gate of 0.5
  (`--spec-draft`, `--spec-pmin`). `TS_Q4E_MTP_EXPERTS=q2_0` requantizes the
  head's 512 routed experts at load (2,550 -> 675 MiB), as the CUDA preset does.
- **The DFlash2 block drafter**, `--draft-model Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`
  (the Apple Silicon preset's): windows of up to 6 drafts, gate 0.5. It reads the
  hyper-connection-stream means of the residual entering its target layers (see
  [DFlash2 drafter on ggml_metal](#dflash2-drafter-on-ggml_metal-2026-11-08)).
- **n-gram drafts**, `--spec --spec-type ngram`, need no file.

A verify window runs as one forward over the request's slot and keeps the
recurrent state (GDN, PLE conv and n-gram histories) after every row, so the
accept count commits the accepted prefix's state with no second forward;
attention only rewinds its position. Concurrent requests speculate together:
each drafts over its own drafter state (its slot's draft-layer rows, its own
DFlash ring), and one forward verifies every request's window. A turn that
continues a donated slot or a checkpoint drafts from that state. The engine's
governor parks speculation while it does not pay.

On the synthetic fixtures (`InferenceWeb.Tests/Qwen4ExpRuntimeTests.cs`:
`SpeculationMatchesPlainGreedy*`, `DFlashSpeculationMatchesPlainGreedy*`),
speculative text equals plain greedy decoding on the managed CPU and
`ggml_metal`. On `ggml_cpu` and `ggml_cuda` a verify window's rows round unlike
one-row steps, so the streams may part at a near tie (within 1e-2), to the
runner-up.

## Larger than memory

The UD-Q2_K_XL file is 79.6 GB in four shards: a 28.8 GB n-gram (PLE) table, 46.0 GB of
routed experts and about 5 GB of everything else (the measurements below used the publisher's
upload of 2026-10-06, 78.9 GB in three shards). A token reads 16 rows of the table and
10 of each layer's 512 experts, so TensorSharp runs the file on machines that cannot hold
it and reads those parts from the SSD as tokens need them.

- **The n-gram table is never uploaded or copied.** On the GGML backends it stays in the
  GGUF memory mapping with random-access advice (`madvise(MADV_RANDOM)`), and a token's 16
  rows (90 bytes each) are gathered on demand, in parallel. This is the idea behind
  llama.cpp's `--lazy-mode`, on by default there for tensors over 4 GiB. Every such load
  logs it:
  `PLE n-gram table: 28.8 GB read on demand from the GGUF mapping (random-access advice).`
  Every backend but `ggml_metal` warms the table into the page cache in the background
  after loading, but only where the host can keep it cached: Linux, where the room is `MemAvailable` capped by the
  process's memory cgroup (a container's limit, not the host's). On Linux a table that fits
  in process memory with 6 GB to spare is copied there instead, since a memory cgroup's page
  cache dropped the warmed rows. The larger-than-memory
  Mac skips it, since reading the table there would only evict experts. On a network
  filesystem the warm matters most: an uncached row on a geesefs mount took 92-120 ms.
  On the GGML backends the same background warm also reads every routed expert the host
  serves (the ones outside the accelerator tier, most-routed first), within what the
  cgroup can keep cached: on a discrete GPU each route outside the tier is computed on the
  host from the mapping, and a cold expert there is several storage round trips inside a
  decode step. `TS_HOST_WARM_WAIT=1` makes the load wait for the warm (benchmarks).
- **Every layer's routed experts are scheduled at a host seam, and the GPU computes them
  from per-layer expert slots.** On `ggml_metal` with neither `--n-cpu-moe` nor `--cpu-moe`
  set, the engine plans the placement itself (the same scheme as NInfer's Flash Next expert
  cache, on unified memory):
  - *Fixed slots* hold each layer's most-routed experts for the whole load. They are chosen
    from a **routing profile**: every host seam counts the expert ids it routes, and the
    counts are merged into a per-model file (`~/.cache/tensorsharp/moe-routing/`,
    `TENSORSHARP_MOE_PROFILE_DIR` / `TENSORSHARP_MOE_PROFILE`) when the model is disposed.
    What the start-up runs of its own (the kernels' warm-up, the timing of the speculation
    steps) is left out: its tokens are of no text.
    The budget is spent across layers where it covers the most routes per byte; by default
    it is the 14.4 GB the old plan wired as whole layers (`TS_MOE_HOT_TIER_GB`).
  - *Window slots* (7/8 of the explicit-I/O budget, `TS_HOST_MOE_IO_CACHE_GB`) are filled on
    demand: a routed expert without a slot is read with `pread` straight into the least
    recently used slot (Metal shared memory, the file opened with `F_NOCACHE`). On the M5 Pro
    SSD that runs at 13-14 GB/s with 8-16 reads in flight, against 1-3.5 GB/s for page faults.
  - The host only remaps ids and reads misses; the GPU computes all ten routes in the same
    graph with the all-GPU span's own kernels. A route left without a slot (a step wider
    than the window) runs on the host decode kernel as before.

  ```
  [moe-offload] qwen4exp (tiered): all 48 layers' routed experts run at a host seam; 48 layers keep their most-routed experts on the accelerator (7659 experts, 14.4 GB of a 14.4 GB budget) covering 67.6% of profiled routes, plus 7466 window slots (14.0 GB) filled on demand.
  ```

  With no profile covering the model yet, every slot of that load is a window slot (least
  recently used, no fixed set) while the seams record the profile: measured 18.4 / 19.4 /
  20.4 tok/s, within 3-5% of a profiled load; the fixed slots come with the next load.
  `TS_MOE_HOT_TIER=0` restores the old plan, which wires whole trailing layers. That plan
  wastes RAM: a wired layer holds all 512 experts, used or not, and takes page cache from
  the layers that read theirs from the SSD.
- **Decode** of a step whose experts all have slots never computes on the host. Overflow
  routes run on TensorSharp's host decode kernel (ggml's CPU dot products on a thread team
  that is woken once per layer and parked when the layer is done; a spinning team slowed
  the GPU's work between layers 1.5-2x on Apple silicon). `TS_HOST_MOE_DECODE=0` restores
  the ggml graph path for those.
- **Prefill** up to 2,048 tokens a chunk uses the slots like decode: the fixed slots hold
  nearly every route a prompt makes and the window reads the misses. A wider chunk streams
  each layer's used experts to the GPU, read with `pread` straight into the CPU-visible
  staging memory (`TS_HOST_MOE_STREAM_PREAD=0` faults the mapping in and copies instead).
  Streaming first stages the whole layer, about 0.7 GB a layer for ISTA `Q2_0` and about
  1.3 s a chunk whatever its width. When streaming started at 65 tokens, every short prompt
  paid that: cold TTFT for 88-473 token prompts went from 1.35-1.4 s to 0.33-0.76 s with
  the split, and 900 / 1,770 tokens from 1.76-2.0 / 2.7 s to 1.33-1.55 / 2.55 s. At 3,500
  tokens the two paths are level. `TS_HOST_MOE_TIER_MAX_ROWS` sets the width. A tier
  without window slots (a discrete GPU's) splits up to one row below where streaming starts (127): when it stopped at
  64, a 65-127 row span was neither split nor streamed and ran every route on the host (see "Concurrent requests on
  ggml_cuda" below). Routes that neither the slots nor the
  window take at a prompt width run on the GPU too, their experts read into the one
  staging buffer: on the host decode kernel, which works in blocks of 8 rows and reads
  every overflow expert again per block, a 1,024-token span of Strata's records prompt
  took 3.2-3.7 s (that prompt routes far outside the profile). With prompts forced into
  1,024-token spans, Strata's 4K / 16K prompts took 14.4-15.0 / 52.5-54.2 s with host
  overflow, 6.8-7.7 / 26.9-27.4 s with GPU overflow, and 7.0-7.7 / 28.1-29.7 s streaming
  whole layers.
- **`--backend mlx` is refused up front**: MLX has no kernels for the sparse-attention
  indexer, the hyper-connections, the n-gram table or the IQ2_XS/IQ3_XXS experts. Use
  `ggml_metal`.

Measured on that Mac (ggml `353b63b`, unmodified) against llama.cpp `a868c3e3` on the same
machine. llama.cpp's default full offload fails there (`Insufficient Memory
(kIOGPUCommandBufferCallbackErrorOutOfMemory)`); its best configuration was CPU only with
12 threads, with its lazy mode reading the n-gram table on demand.

| Real text: a 1,818-token prompt, 256 greedy tokens | prefill tok/s | decode tok/s |
| --- | --- | --- |
| TensorSharp `ggml_metal`, the planned split | 109.4-115.5 | 12.8-12.9 |
| llama.cpp `-ngl 0 -t 12` | 20.4-22.4 | 13.00-13.24 |
| llama.cpp `-ngl 0 -t 12 --no-op-offload` | 28.8-31.6 | 11.94-12.48 |

| llama-bench's method: random tokens, pp512 / tg128, one session | prefill tok/s | decode tok/s |
| --- | --- | --- |
| TensorSharp `ggml_metal`, the planned split (15 layers' experts on the GPU) | 147.6 | 21.1 |
| TensorSharp `ggml_metal`, `--n-cpu-moe 32` (16 on the GPU) | 153.4 | 21.2 |
| TensorSharp `ggml_metal`, `--n-cpu-moe 30` (18) | 183.9 | 20.6 |
| TensorSharp `ggml_metal`, `--n-cpu-moe 28` (20) | 171.9 | 20.3 |
| TensorSharp `ggml_metal`, `--n-cpu-moe 26` (22) | 80.7 | 19.0 |
| llama.cpp CPU only, `-t 12 -nopo 1` | 50.07 | 22.55 |

Decode is flat from 15 to 16 layers on the GPU (21.1-21.2) and slower with each layer past
16, and at 22 the page cache left for the host layers is too small and prefill collapses. Runs from earlier
the same day, not side by side with the rest: the planned split 137.3 / 19.2 and llama.cpp
48.43 / 22.26 (an hour and a half apart), `--cpu-moe` (no expert on the GPU) 142.3 / 17.5,
`ggml_cpu` with 18 threads 46.1 / 16.6, and llama.cpp's `-ngl 28 -t 12` 36.64 / 20.06.

TensorSharp prefills real text 3.5-5x faster and random tokens about 3x faster. Decode is
on par on real text and 6% behind on random tokens (21.1 against 22.55). On Metal, decode
is bound by ggml-metal's cost per dispatch (about 4,200 dispatches a token, 29.4 ms when
the whole token is a single graph) plus about 0.19 ms for each host seam. Real text also pays page faults for experts that are not in the page
cache, so it depends on what else the Mac is doing: the same run decoded at
10.3-11.3 tok/s while other work kept 5 GB compressed. TensorAgent offers this file on
48 GB Macs ([measured in the app](../../TensorAgent/README.md#the-macs-own-models)).

### Loading from network storage

A checkpoint larger than half the process's memory used to skip the parallel page-cache
warm entirely, and everything the load reads then arrived through serial page faults.
Measured on an RTX 5090 VM with the GGUF on a geesefs (S3 FUSE) mount and a 93 GB memory
cgroup, `ggml_cuda`, profiled tier: the load took **505 s** (F32 tensors 43 s, dense
weights uploaded to the GPU 94 s, the 23.0 GB tier filled through page faults 363 s at
~63 MB/s), and the first answer then stalled on cold host experts and PLE rows. Now:

- When the whole checkpoint is over the budget, the tensors the load reads at once
  (everything but the routed experts) are still warmed in parallel: 3.7 GiB in 13 s.
- The tier's experts are read with 32 parallel large reads before the slots are filled:
  31.2 GB (the tier plus neighbouring host experts the reads coalesce over) in 52 s.
- The PLE table and the host-served experts warm in the background (56 GiB in ~125 s).
- The kernel warm-up prefills 64 tokens instead of 2,048 when experts are host-served: a
  2,048-token dummy prompt routes to nearly every expert and streamed most of the 46 GB
  (minutes on network storage, before the first request could start).

The model is ready in about 70 s (202 s with `TS_HOST_WARM_WAIT=1`). Every read goes
through a pool of 32 handles per shard, opened once before any tensor data is read: geesefs
drops a file's entire page cache at every `open()` (a 64 MB range went from resident to 0
when a second descriptor was opened, the mapping still live), so a reader that opened its
own handle threw away what the others had read. For the same reason, do not open the model
files from another process (a second server, `dd`, a GGUF inspector) while one is serving
from such a mount: that open drops the serving process's warm cache.

### Expert tiers, 2026-11-06

Same Mac and file, ggml `57e2c2ca` (unmodified), real text: four requests in one CLI
process (`--input-jsonl`, a warm-up, then a ~50-token code prompt, a ~1,300-token prose
prompt and a ~30-token list prompt, 256 greedy tokens each). Medians of three interleaved
repetitions in one session; the profile came from a separate 12-prompt calibration run.

| | decode tok/s, code / prose / list | TTFT s, code / prose / list |
| --- | --- | --- |
| Before (whole layers wired) | 13.80 / 13.87 / 15.59 | 3.14 / 13.58 / 2.78 |
| Expert tiers + explicit reads | 19.16 / 19.88 / 20.70 | 0.78 / 6.39 / 0.53 |
| Before, MTP head | 14.67 / 11.98 / 16.66 | 5.31 / 13.61 / 3.27 |
| Expert tiers, MTP head, exact verify rows | 23.47 / 19.01 / 24.60 | 0.77 / 7.39 / 0.57 |
| Expert tiers, MTP head (batched verify, the default) | 30.87 / 21.31 / 28.31 | 0.75 / 7.03 / 0.56 |
| `config/qwen3.8-flash-next-ud-q2_k_xl.json` (the line above, with its sampling settings) | 27.00 / 20.62 / 32.72 | 0.80 / 7.96 / 0.53 |

The tiered plan computes the experts with the GPU's F32 activations where the old plan's 33
host layers quantized them to Q8_K, so greedy text can differ from before (here the prose
answer, from character 655); with every route in a slot a tiered layer is bit-identical to
the all-GPU span (`TieredExperts_AnswerAsTheAccelerator_Metal`). Teacher-forced perplexity
over the same text: see the 2026-11-06 report.

Single-device `ggml_cuda` also plans expert placement against current free VRAM,
pending float weights and caches, driver headroom and a 3 GiB graph reserve, and a
local `--layer-split N` on `ggml_cuda` plans each stage against its own GPU.
Explicit `--n-cpu-moe` / `--cpu-moe` settings override this plan. For single-stage
local TP placement, see [Multi-GPU](#multi-gpu).

With a routing profile that covers every layer, that plan uses the same fixed slots as
`ggml_metal` instead of whole layers: every layer keeps its most-routed experts in VRAM
(the bytes the layer plan would have given whole layers) and the rest of each step's routes
run on the host decode kernel; discrete VRAM has no host-writable window. A load without
such a profile keeps the layer plan, and its resident layers' graphs also record their
routing, so the profile it saves covers every layer and a later load is tiered. On an RTX
5090 (32 GB, UD-Q2_K_XL, 12,245 experts / 23.0 GB in slots covering 85% of the profiled
routes, everything in RAM) plain decode measured 51.3 / 50.4 / 45.8 tok/s against
44.5 / 44.8 / 44.9 for the layer plan (code / prose / list), teacher-forced perplexity
16.12 against 16.22 over 1,024 tokens. At first the MTP head did not pay off there: CUDA
verified each row with the one-token kernels (~75 ms a 4-row verify) and re-forwarded a
partial acceptance, and its 2.8 GB cut the slots to 20.1 GB, so code and prose decoded at
42.2 and 34.2 tok/s with it. `TS_MOE_HOT_TIER=0` keeps the layer plan.

#### CUDA tiers, 2026-11-07

Same VM and file, ggml unmodified, four requests in one CLI process (code, ~1,300-token
prose, list, and a 329-token code-edit answer; 256 greedy tokens otherwise). Every run starts
from its own copy of one calibration profile (`TENSORSHARP_MOE_PROFILE`): each process merges
its routing into the profile when it exits, and a chain of runs sharing one profile tunes the
slots to the benchmark prompts (plain decode went 42.8 -> 57.5 tok/s on code over a chain).
Repeated arms agreed within 1.5 tok/s.

| decode tok/s | code | prose | list | edit | greedy text against plain |
| --- | --- | --- | --- | --- | --- |
| Plain | 52.2 | 52.4 | 47.6 | 43.1 | - |
| Plain, `TS_HOST_MOE_OVERLAP=0` | 49.6 | 49.6 | 45.5 | 41.3 | identical |
| MTP, old rollback | 49.6 | 39.5 | 47.8 | 52.5 | differs on all four |
| MTP, exact rows + row commit (default) | 60.9 | 49.6 | 58.1 | 53.1 | identical on code and edit |
| MTP, batched verify | 64.3 | 55.0 | 57.9 | 54.8 | not exact by design |
| Plain, adaptive slots (`TS_MOE_TIER_ADAPT=1`) | 57.1 | 61.4 | 58.8 | 53.3 | depends on earlier output |
| MTP + adaptive slots | 62.6 | 56.9 | 60.7 | 57.5 | depends on earlier output |

- **Seam overlap** (default): a tiered seam launches the graph part for the routes its slots
  hold asynchronously, then computes the other routes on the host meanwhile. Bit-identical.
- **Row commit on the device**: the accepted row's GDN, conv and PLE state is copied by one
  ggml copy graph instead of restoring the state and re-forwarding the kept rows. The old
  rollback was not exact on tiered CUDA loads either.
- **Adaptive slots** (opt-in): Strata's adaptive expert cache. Each layer keeps a decayed
  route count per expert, and every 32 seams up to two clearly hotter host-served experts are
  copied into its coldest slots. Over teacher-forced perplexity (2,048 tokens, eight 512-token
  windows of these docs) the slots held 889k routes instead of 685k, and perplexity was
  22.90 against 23.07 with the slots fixed. Which routes run on the host then depends on what
  was generated before, so repeated requests need not give identical greedy text; that is
  why it is off by default.


**Historical: the CUDA selected-expert cache.** `Qwen4ExpModel` had an opt-in CUDA cache
of selected routed experts in compact device slots (Strata's approach: LRU eviction, the
original GGUF bytes, upstream ggml kernels), set with `TS_HOST_MOE_EXPERT_CACHE_MB` and its
`_LAYERS`, `_BRIDGE`, `_OUTPUT_BRIDGE`, `_PREFETCH` and `_DIAGNOSTICS` companions. It was
removed with that implementation, together with its A/B script and probe; setting one of
those variables now stops the server or CLI at startup. The trained-checkpoint comparison
below was measured with it.

On 2026-10-02, the trained UD-IQ1_M checkpoint was tested on an i7-11800H,
32 GiB RAM and an RTX 3080 Laptop GPU with 16 GiB VRAM, using CUDA 12.6.
All three shards passed publisher SHA-256 checks at Hugging Face revision
`38bb39ee97821de2c9009abb7e93950eec396e66`; inference used the NVMe SSD copy.
TensorSharp used unchanged ggml `353b63b439f27ab2cc19dac97ab1681ba6d2d084`.
Stock Strata `36fa455e579b23a9c909c2c6fe1bddd9e51cb8ca` used its pinned
llama.cpp `3cf03257f219afbe7334045ff7c6a06ac68c627d`, native GGUF experts,
the stock expert profile and an 8 GiB CPU resident budget. Its pack converts
some dense projections to BF16; cross-engine logits are not claimed bit-exact.

Four independent semantic checks cover integer arithmetic, extraction, a Python
function and the ordered squares of 1 through 20. All 40 fresh-process arms
completed at EOS with identical generated IDs across TensorSharp and Strata.
Context was 512 with F16 KV, thinking off and scalar greedy generation without
MTP or suffix drafts. Strata's configured verifier capacity was two, with the
observed target windows all exactly one row and zero drafts. TensorSharp's
8192/9472 MiB cache budgets produced byte-identical complete final vocabulary
logits and cached every subsequent scalar layer. Automatic CUDA placement also
matched explicit host placement on the trained code case.

The 88-token squares answer was repeated with each of the four engines/budgets
first once. The table gives **median (range)** across those four fresh processes.
TensorSharp here uses `TS_HOST_MOE_EXPERT_CACHE_MB=9472` (9.25 GiB ceiling).

| Measurement | TensorSharp | Strata |
|---|---:|---:|
| Reported decode tokens/s | 11.09 (9.22–14.02) | 10.24 (9.37–10.46) |
| Whole-process seconds | 16.54 (14.95–19.31) | 62.15 (59.76–66.89) |
| Sampled device-wide GPU peak, MiB | 14832.5 (14831–14842) | 15729 (15719–15737) |
| OS peak working set, GiB | 19.74 (19.66–19.82) | 18.51 (18.48–18.53) |

TensorSharp counts 87 subsequent forwards; Strata counts all 88 target runs,
including the first generated token. Strata's reported TTFT includes resident
expert setup, while TensorSharp's excludes model construction. Whole-process
latency includes each engine's loading and output serialization. OS page-cache
history and clocks were not controlled: these are retained-page-cache runs,
not cold-storage or warmed-service parity. All prompts exceeded eight rows and
used TensorSharp's existing CPU expert prefill. Its prompt timing differences
are not proof of a prefill cache optimization. Short math/extraction decode
remained slower than Strata; the larger-cache code case was faster. GPU samples
include desktop memory and can miss transients. Working sets include mapped
pages; TensorSharp's higher host working set on squares prevents a claim that
it uses less memory in every tier.

A separate warmed TensorSharp code A/B (one warmup, three measured requests)
reached median 27.92 tokens/s with direct input/output copies, versus 23.29 with
input-only copies and 21.97 with full staging. Every variant matched complete
output IDs and final logits. Prefetch reached 21.43, so it remains off by default.
This A/B does not compare warmed TensorSharp with fresh Strata. CPU-offloaded
final logits differ from CUDA (code relative L2 0.09463) despite identical IDs;
strict CPU numerical parity and broad language quality are not established.

The final native binary (`66e50ad3…`) passed all 11 native tests without skips.
Qwen/MoE regressions passed 327 CUDA tests (17 skipped) and 319 CPU tests
(22 skipped); the changed validation tools passed 49 Python tests. Missing
target/head fixtures, Metal, a QSA opt-in and unavailable multi-GPU scenarios
remain outside coverage; trained MTP integration and TP classes were excluded.
The wider historical validation-script suite remains failed on Windows/path
assumptions, missing September evidence and archived hash mismatches; its
unmodified modules are recorded separately. No trained vision, long-context,
perplexity, MTP or multi-GPU quality/performance claim follows from these checks.
Local evidence is in ignored `docs/validation/qwen38-strata-trained-audit/`,
`qwen38-trained-transfer-ab-final/` and `strata-qwen38/`. Reusable runners and
commands remain in `eng/validation/`.

On CUDA, `--n-cpu-moe` serves the same purpose on a GPU too small for the file. On one
A40 (46 GB) with 12 layers' experts on the host, `ggml_cuda` measured 600 / 30.2 tok/s
(random tokens, pp512 / tg128) against llama-bench's 466.14 / 18.84 with `-ncmoe 12`.

`--backend cuda` runs the shared runtime on the CUDA graph executor, which accepts `--n-cpu-moe` /
`--cpu-moe` (host experts), `--tp N`, `--layer-split N` and their hybrid as `ggml_cuda` does. See
[Multi-GPU](#multi-gpu) for what `--tp` splits and what it refuses.

**Historical: the removed direct-CUDA engine.** Until its removal in 2026-11, `--backend cuda` loaded a direct
engine of its own (`Qwen4ExpCudaModel`). It ran UD-Q2_K_XL's IQ2_XS and IQ3_XXS experts with per-token kernels
ported from ggml's dot products for decode (a captured CUDA graph a step) and tensor-core and register-staged grouped
kernels for prefill, and UD-Q4_K_XL's Q5_1 down projections; it had no host-expert seam (`--n-cpu-moe` printed a
warning there) and refused `--tp N`. The measurements below were taken on that engine and have not been repeated on
the runtime.

Both A40s, warm, the same 1,818-token prompt and 256 greedy tokens. TensorSharp ran as
`TensorSharp.Server.Host` with `--no-multi-agent --no-skills`, three requests per process,
each with its own first line so that none reused another's prefix; llama-server answered two
requests with `cache_prompt` off.

| 2x A40, `--layer-split 2` (llama.cpp `-ngl 99`) | prefill tok/s | decode tok/s |
| --- | --- | --- |
| TensorSharp `cuda` (the removed direct engine) | 1,612-1,613 | 56.85-56.93 |
| TensorSharp `ggml_cuda` | 1,174-1,217 | 52.9-53.1 |
| llama.cpp | 752-963 | 59.04-59.86 |

The direct engine's first request after a fresh kernel build ran its prefill at 335 tok/s
while the driver compiled the PTX; the driver caches the result. On random tokens
(pp512 / tg128) the direct engine measured 1,222.0 / 61.0 and `ggml_cuda` 410.9 / 43.2, where
llama-bench's two-GPU run gave 210.74 / 41.99, far below its own server's numbers on the same
machine, so the real-text table is the comparison to go by. There, TensorSharp prefilled
1.2-2.1x faster and decoded at 88-90% (`ggml_cuda`) and 95-96% (the direct `cuda` engine) of llama.cpp's speed.

### Memory limits, 2026-11-07

Two failures surfaced when this model ran beside Strata on ISTA-DASLab's `Q2_0` file, whose
small experts let the tier plan fill every byte it was given.

- **A prompt span that does not fit.** A span's graph grows with its length: 5.1 GB for a
  4K-token span, which the 3 GiB reserve beside a full expert tier cannot hold on a 32 GB
  card. The span used to mark itself unsupported, and with no other path for QSA every later
  request failed. Now a prompt span whose graph cannot be allocated, before anything ran, is
  prefilled again as two halves (recursively, down to 64 tokens), plain or for the MTP head,
  and the length that fit caps later prompt spans; the log says so once per halving. A
  verify window, an image prompt, tensor parallelism and layer splits keep their single span.
- **Metal running out of memory.** Metal cannot fail an allocation and go on: an out-of-memory
  command buffer ends the backend. The tier plan was sized against Metal's working set
  (40.2 GB of a 48 GB Mac), which is a ceiling, not what macOS can give with an editor and a
  browser open. The experts on the accelerator now also stay within what macOS can give
  without compressing anything, less max(7 GB, 15% of the RAM) - Strata's arena rule - and
  within 65% of the RAM wired in all; window slots fit what the tier leaves of the working
  set; retained KV is bounded the same way. On the 48 GB Mac with `Q2_0` that is a 23-26 GB
  tier (97.6-99% of the profiled routes), and the long-prompt scenarios that ran Metal out
  of memory before now pass, plain and with the MTP head.
- **What runs beside the tier.** The plan sets ~3 GB aside for scratch, but a 4K-token prompt
  span's arena alone is 3-5 GB, each concurrent request's state (K/V, indexer keys, recurrent
  state) ~1.1 GB at a 32K context, and idle graph slots keep their last arena. Strata's
  benchmark (16K-token prompts that think, then four concurrent requests) took a 48 GB Mac from
  14 GB free to 2.2 GB and Metal out of memory. Now a graph arena of 512 MB or more that would not
  leave max(1 GB, 1/32 of the working set) free is refused after the kept arenas are released,
  so the prompt runs in halves (`[ts] a 2.89 GB graph arena does not fit ...`); and a new
  concurrent request whose state would not fit waits for a running one to finish
  (`SequenceSlotUnavailableException`, "The model has no device slot for another concurrent
  request"). The same sequence then ran clean: the engine benchmark, Strata's bundle, 12/12
  sanity, three four-request rounds.

Side by side on the same file (`eng/qwen38-engine-bench.py`, greedy, 3 repeats), Strata
(github.com/Niko1221/Strata `146df3c4`) was faster everywhere but on cached follow-ups:

| | long answer decode | 4K prompt TTFT | 16K prompt TTFT |
| --- | --- | --- | --- |
| RTX 5090, Strata (MTP) | 306 tok/s | 0.92 s | 2.75 s |
| RTX 5090, TensorSharp (MTP) | 74 tok/s | 4.17 s | 27.4 s |
| RTX 5090, TensorSharp `--backend cuda` (the removed direct engine), plain (later the same day, see below) | 98 tok/s | 4.24 s | 17.8 s |
| M5 Pro 48 GB, Strata (DFlash2) | 48 tok/s | 6.32 s | 24.4 s |
| M5 Pro 48 GB, TensorSharp (MTP) | 32 tok/s | 16.8 s | 65.3 s |

A TensorSharp decode token on the 5090 took 11-13 ms: 8.6-10 ms in the 48 accelerator
segments of the tiered span (each a submit and a wait; CUDA graphs on or off changed it by
under 1 ms), 2.3-3.5 ms of host experts. Strata runs a token as one captured CUDA graph,
decides hits on the device and computes misses on a CPU pool in place, concurrently.

### DFlash2 drafter on ggml_metal, 2026-11-08

Strata drafts with DFlash2 on Macs: a block drafter that proposes up to 7 tokens per pass. TensorSharp now takes the
same drafter on the GGML backends: pass the official GGUF of
[incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF) as
`--draft-model`. Strata's Mac pack is the same stock weights.

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf --backend ggml_metal \
  --draft-model Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf
```

- **Features.** The drafter was trained on the completed outputs of layers 5, 15, 25, 35 and 45, each averaged
  over the four hyper-connection streams (12,800 floats a position). The token span computes those means inside its
  own graph and writes them into the speculative forward's feature rows, so a verify, a plain step and a prompt
  chunk all feed the drafter's ring. The drafter borrows the target's token embedding and LM head.
- **Defaults.** Windows of up to 6 drafts, ended where the product of the drafter's confidences falls below 0.5
  (Strata uses 0.7; on this Mac 0.5 decoded the code and prose answers at 47.3 / 30.8 tok/s against 46.4 / 28.0).
  `--spec-draft` and `--spec-pmin` override them. Not under `--tp` or distributed stages.
- **The prompt now reaches the drafter.** A block drafter used to be armed after a PLAIN prefill (a shortcut meant
  for drafters that keep no context), so its ring held only the answer's own tokens. Prompts now prefill through the
  speculative context (`ISpeculator.ConditionsOnPrompt`): short answers 13 -> 18 tok/s, 4K-prompt answers
  30-39 -> 47-51. This applies to every DFlash target (Qwen 3.5/3.8, Muse-Glimmer).
- **Verify graphs per width.** A token that runs as one span keeps one persisted graph per width (1..8 rows); one
  shared graph was rebuilt whenever a window's width changed. Graphs that captured into a row buffer a wider window
  has since grown are rebuilt, not replayed.
- **Per-row states in place.** A verify window's GatedDeltaNet output, every row's state included, is allocated in
  the buffer the commit reads, which removes a copy of about 3 MB a row per layer (7 ms of GPU time in a 4-row
  window on the Mac).
- **Prompts stage tier experts from their slots.** A prompt-width batch streams every expert an offloaded layer
  routes into a staging tensor. The experts the layer's tier already holds are now copied from their slots in
  memory instead of read from the file again: 4K TTFT 12.7 -> 8.9-10.2 s, 16K 62-67 -> 47-48 s. Same bytes, same
  answers.

Mac M5 Pro 48 GB, ISTA `Q2_0`, `ggml_metal`, 32K context, `TS_Q4E_HC_Q8=1`, tiered experts, the same client as the
Strata comparison (3 repeats; long generation is a code answer, a prose answer and a passage copy):

| run | short chat TTFT / decode | long-gen decode (code / prose answers) | 4K TTFT / decode | 16K TTFT / decode | pass |
| --- | --- | --- | --- | --- | --- |
| TensorSharp MTP, before | 0.43 s / 18 | 32.2 | 16.8 s / 38 | 65.3 s / 33 | 15/15 |
| TensorSharp DFlash2 Q4_K_M | 0.32-0.35 s / 15-18 | 32.8-33.4 (50.1-52.7 / 32.8-33.5) | 8.9-10.2 s / 35-51 | 46.7-47.9 s / 37-45 | 15/15 |
| Strata DFlash2 (`--spec 2`, streamed experts) | 0.56 s / 19 | 47.8 (53.7-55.2 / 47.6-48.0) | 6.32 s / 61 | 24.4 s / 61 | 15/15 |

What did not help, measured and removed: every expert mapped on Metal (`--n-cpu-moe 0`; 36-63 tok/s but 34 GB of
experts plus a 4K prompt's buffers ran Metal out of memory on the 48 GB Mac); dense IQ4_XS rewritten as IQ4_NL for
ggml-metal's multi-row kernel; the speculation governor off. What remains is the verify window itself: 4 rows cost
about 70 ms of which 63 ms on the GPU, against 39 ms for one row; Strata spends about 55 ms a 3.6-row step.

Windows of more than 4 rows are verified as one batched forward on Metal (see "Verify rows run the one-token
kernels"), so DFlash text can differ from plain greedy decoding.

#### TensorSharp-owned Metal expert kernels, 2026-11-08

A node profile of the token span on the Mac (`TS_GGML_NODE_PROFILE=types`, every expert mapped, the per-node sync
subtracted) put the routed experts first: ggml-metal's MUL_MAT_ID reads each (row, route) pair's weights on its own,
6.9 ms of GPU time for a 1-row step (89 GB/s) and 16.2 ms for a 4-row verify window. The tiered layers now compute
the routes their slots hold with Strata's grouped expert kernels (MIT, ported unchanged into
`TensorSharp.GGML.Native/tsm/`): each distinct slot's rows are read once for every row of the window that routes to
it. The seam builds the grouping plan from the routes it already reads and encodes the kernels on ggml-metal's own
command queue, so they run in order between the two segments with no host round trip of their own. They agree with
MUL_MAT_ID to 1e-6 and with a double-precision reference to 2e-7 (`TsmMoeKernelTests`). `TS_METAL_MOE=0` keeps
MUL_MAT_ID.

M5 Pro, ISTA `Q2_0`, tiered: the experts of a 4-row window take 0.2 ms of GPU time a layer (0.08 ms at 1 row); a
4-row verify pass 69.9 -> 59.8 ms, text identical. The same client as above, DFlash2 Q4_K_M, 15/15:

| run | short chat decode | long-gen decode (code / prose answers) | 4K TTFT / decode | 16K TTFT / decode |
| --- | --- | --- | --- | --- |
| DFlash2, MUL_MAT_ID | 15-18 | 32.8-33.4 (50.1-52.7 / 32.8-33.5) | 8.9-10.2 s / 35-51 | 46.7-47.9 s / 37-45 |
| DFlash2, grouped kernels | 15.6-19.0 | 34.8-36.1 (53.8-57.0 / 34.9-36.2) | 9.1-10.3 s / 45-49 | 46-48 s / 29-45 |
| Strata DFlash2 | 19 | 47.8 (53.7-55.2 / 47.6-48.0) | 6.32 s / 61 | 24.4 s / 61 |

This is the first piece of a TensorSharp-owned Metal decode window (Strata's design: a whole window in one command
buffer, weights read in place, the host's turn at each layer through a shared event); the rest of the span still runs
on ggml-metal.

#### Seams on a shared event, and a GPU keep-alive, 2026-11-08

A tiered pass used to end each of its 48 segments with a submit and a wait: the GPU idled while the host woke, read
the routes, encoded the held routes and the next segment, and committed them. On Metal the seams now hand over on a
shared event, as Strata's host turns do (`run_graph_seg`), without patching ggml: the segments are enqueued two ahead
on ggml-metal's own queue (`ggml_backend_graph_compute_async`), and each seam is a TensorSharp command buffer between
two of them - the prepared input (hazard tracking orders it after the segment that wrote the routes), a signal, a wait
for the host's release, the grouped expert kernels with their grids read from the plan, and the combine whose output
the next segment reads. The host spins until the signal, reads the routes, computes the ones no slot holds, writes
the plan and releases the GPU. The kernels, their order and their buffers are those of a submit-and-wait seam, so the
logits are the same bits (`TsmSeams_OnASharedEvent_AnswerAsSubmitAndWait_Metal`, with every route held and with half
the experts left to the host). `TS_METAL_SEAM_EVENTS=0` keeps a submit and a wait per seam.

A handshake still costs a round trip: on an M5 Pro ~190 us of GPU time on a quiet GPU. While seamed passes run, short
spin kernels on a second queue keep the GPU awake (Strata's keep-alive): the round trip falls to ~83 us and its p90 from
880 to 475 us. `TS_METAL_KEEPALIVE=0` turns it off. `TS_METAL_SEAM_PROFILE=1` prints, on the GPU's clock, the segments'
time and the seams' (their kernels and the wait for the host); `TS_HOST_MOE_TIMING=3` now also prints the tier's routes
held, window reads and host routes per pass.

M5 Pro, ISTA `Q2_0`, tiered, per pass (`TS_HOST_MOE_TIMING=3`):

| pass | submit and wait | event seams | + keep-alive | Strata window (`STRATA_METAL_PROFILE=1`) |
| --- | --- | --- | --- | --- |
| 1 row | 37.7-38.9 ms | 37.0-38.3 ms | 32.8-33.9 ms | 28.1 ms |
| 4 rows | 59.0-64.5 ms | 56.7-62.1 ms | 52.8-59.0 ms | 45.7-46.2 ms |

At one row the GPU spends 21.9 ms in ggml's segments and 8.6-9.7 ms in the seams, of which 3.7 ms is the expert
kernels; the host's turns take 3.2-4.3 ms, mostly 9-13 window reads of ~1.3 MB each. At four rows the turns take 8-14 ms
for 26-47 window reads and up to 13 routes the window could not hold. Plain decoding of a 512-token answer took 17.3-17.6
s against 20.0 s. Splitting a window read into 64 or 128 KB requests was slower (more requests, more wake-ups) and was
not kept. Strata's default `STRATA_ROUTE_TAIL_SKIP=7` skips a missed expert that every row of a window routes at rank 7
or lower; TensorSharp computes every route.

The same client as above, DFlash2 Q4_K_M, 15/15 (`df2-seams`):

| run | short chat decode | long-gen decode (code / prose answers) | 4K TTFT / decode | 16K TTFT / decode |
| --- | --- | --- | --- | --- |
| DFlash2, grouped kernels | 15.6-19.0 | 34.8-36.1 (53.8-57.0 / 34.9-36.2) | 9.1-10.3 s / 45-49 | 46-48 s / 29-45 |
| DFlash2, event seams + keep-alive | 18.8-19.8 | 37.8-39.5 (56.6-59.6 / 37.9-39.6) | 8.9-10.0 s / 42-56 | 41.6-47.3 s / 38-48 |
| Strata DFlash2 | 19 | 47.8 (53.7-55.2 / 47.6-48.0) | 6.32 s / 61 | 24.4 s / 61 |

Short answers and code now match or pass Strata. Prose is behind at the same acceptance (298-305 of 440-478 drafts
against Strata's 314-318 of 469-501): a TensorSharp verify window of ~3.9 rows costs ~58 ms where Strata's 4-row
window costs 46 ms, and the drafter declines to draft for 38-59 of a prose answer's steps.

#### Long-context QSA and the expert window, 2026-11-08

After a 16K prompt a 1-row pass spent 30.0 ms of GPU time in ggml's segments against 21.9 ms at a short context. The
QSA layers explained all of it (timed by switching parts off): re-pooling every block's indexer key each step (3.8 ms),
the cell-level selection (1.1 ms), and attention over every cell of the window under the selection mask. Three changes,
all with upstream ggml ops:

- Each QSA layer keeps its pooled keys between steps (`Q4eSeqStateEntry::aux`), and a step pools only the blocks its
  cells complete. Block membership is fixed by position for text. A rollback leaves a block incomplete until it is
  re-pooled, and any other writer of the raw keys (an upload, the concurrent-decode arena) makes the next step pool
  everything. Same per-block arithmetic, so the logits are the same bits
  (`QsaPooledKeys_KeptBetweenSteps_AnswerAsPoolingEveryBlock_Cpu/_Metal`).
- The selection mask comes from `ggml_top_k_mask` (one op for what was a fill, a scatter and an add over the whole
  window), and decode steps and verify windows attend only the selected cells (`ggml_flash_attn_ext_set_n_kv_max`).
  Doing it for prompts too was slower on an M5 Pro.
- On unified memory 12% of the tier budget goes to window slots instead of profile-ranked fixed slots
  (`TS_MOE_WINDOW_SHARE`). The window follows the text; the fixed slots follow other prompts.

| pass (M5 Pro, ISTA `Q2_0`, tiered) | before | after |
| --- | --- | --- |
| 1 row after a 16K prompt, ggml segments (GPU) | 30.0 ms | 24.7 ms |
| 4 rows, short context (window 0.3 -> 3.1 GB) | 52.8-59.0 ms (26-47 window reads) | 49.4-51.0 ms (14-19) |

The same client, DFlash2 Q4_K_M, 15/15 (`df2-qsa`):

| run | short chat decode | long-gen decode (code / prose answers) | 4K TTFT / decode | 16K TTFT / decode |
| --- | --- | --- | --- | --- |
| DFlash2, event seams + keep-alive | 18.8-19.8 | 37.8-39.5 (56.6-59.6 / 37.9-39.6) | 8.9-10.0 s / 42-56 | 41.6-47.3 s / 38-48 |
| + QSA pooled keys, sparse decode attention, window share | 22.6-24.8 | 42.1-43.4 (63.1-69.7 / 42.2-43.5) | 8.9-9.6 s / 50-71 | 42.9-45.4 s / 54-66 |
| Strata DFlash2 | 19 | 47.8 (53.7-55.2 / 47.6-48.0) | 6.32 s / 61 | 24.4 s / 61 |

Short answers, code and long-context decoding now match or pass Strata; prose is ~10% behind. Prompt reading is what
remains: a 4096-token chunk takes 8.2 s of compute at a short context (9.9 s at 16K), of which ~1 s is staging every
expert of each layer before the GPU may compute it (`TS_HOST_MOE_TIMING=1`).

#### Route tail skip (approximate, on by default), 2026-11-08

Strata skips, by default, a missed expert that every row of a decode or verify window routes only at rank 7 or lower
(`STRATA_ROUTE_TAIL_SKIP=7`). TensorSharp does the same now, by the user's decision, in the accelerator expert tiers
(ggml_metal and ggml_cuda): such an expert is neither read into a window slot nor computed on the host, and its routes
contribute nothing (`TS_MOE_ROUTE_TAIL_SKIP`, `0` computes every route). It stays off at prompt widths, when the tier
holds every expert, or 90% or more of them (`TS_MOE_TAIL_SKIP_MAX_CACHED`). Answers become approximate: Strata
measured KL 0.003-0.006 against the exact run and ~98% top-1 agreement on 2-3-bit packs. Parity tests that assert
exact answers set `TS_MOE_ROUTE_TAIL_SKIP=0`; `RouteTailSkip_SkipsOnlyMissedLowRankRoutesAtDecode_Metal` checks that
only decode steps skip, that the prompt keeps its exact bits and that a tier holding every expert skips nothing.

M5 Pro, ISTA `Q2_0`, DFlash2, two interleaved off/on pairs: window reads per decode pass 88-114 -> 33, short chat
22.4-24.6 -> 23.5-25.9 tok/s, long generation 39.8-44.2 (mean 42.1) -> 42.1-44.3 (mean 43.4) tok/s. A decode pass
spends ~26 of its ~31 ms in the accelerator's segments, so fewer reads move it only a little.

#### Prompt reading: staged experts ahead, PLE rows read explicitly, 2026-11-08

Splitting a prompt chunk's wall clock by phase showed two host costs in front of the GPU:

- Every offloaded layer staged the experts it routes (tier copies and file reads) before its MoE graph could run, ~20 ms
  a layer. A prompt routes nearly every expert, so the next offloaded layer's stacks are now staged whole, on a thread,
  while the GPU runs the segment before it, and its MoE graph binds them (`TS_HOST_MOE_STAGE_PREFETCH`). Staging on the
  critical path fell from ~600 to 24 ms per 30 layers. One buffer, reused once the previous layer has computed: two ran a
  48 GB Mac's Metal out of memory on a 16K prompt.
- The PLE n-gram rows (16 a token from the 29 GB table) were faulted in through the mapping: 1.1-3.1 s for a 4096-token
  chunk's 65K rows. A prompt-sized gather now reads them with one `pread` each on the native I/O team, 0.52-0.54 s a
  chunk, the rate Strata reports.

Both stage the same bytes, so the logits are the same bits (`PromptExpertPrefetch_AnswersAsStagingEachLayer_Metal`,
`PleRows_ReadExplicitly_AnswerAsTheMapping_Metal`). A block-first QSA selection (the best ~515 blocks, then their cells)
was tried and dropped: no measurable gain, and it changes cutoff ties that the batched-arena parity tests pin.

| run (same client, DFlash2 Q4_K_M, 3 repeats) | 4K TTFT | 16K TTFT |
| --- | --- | --- |
| QSA pooled keys (`df2-qsa`) | 8.9-9.6 s | 42.9-45.4 s |
| + experts staged ahead, explicit PLE reads (`df2-pf1`) | 8.46-8.81 s | 38.0-38.3 s |
| Strata DFlash2 | 6.32 s | 24.4 s |

What remains is the chunk's compute, ~7.5 s per 4096 tokens: the routed experts (~1.5 s), ggml's gated delta net
(~0.9 s), the per-token element-wise and layout work of the hyper-connections and the GDN block (~3 s: a [T, 10240]
transpose, the conv input concat, q/k/v copies, the q/k head repeat), and the dense projections (~1.6 s). Strata runs
those as fused prompt kernels (`gdn_prompt.metal`: conv + norms + gates, a column-parallel state scan, the gated norm).

#### Prompt kernels: the GDN recurrence and the hyper-connection passes, 2026-11-08

Two kinds of a prompt's work moved from ggml's ops to TensorSharp's own Metal kernels (`tsm/`):

- The GDN recurrence (`tsm_gdn_prompt.metal`, ported from Strata's `gdn_prompt.metal`): conv + SiLU + q/k L2 norms +
  gates in one pass, a column-parallel state scan (a threadgroup keeps 32 columns of a head's state in registers), and
  the gated RMS norm. It replaces ggml's `[T, conv_dim]` transpose, the conv-input concat, `ssm_conv`, the q/k/v
  copies, the q/k head repeat, the gated delta net and the norm. The conv history and the state are updated in place in
  ggml's layout, so decode, which runs ggml's ops, continues from them (`TS_METAL_GDN_PROMPT`).
- The hyper-connection passes: every half-layer's gated stream mean after the up projection and its scatter
  `res + b * 2 sigmoid(inject / hc)`, one pass each. ggml ran chains over `[hc * n, T]` for these: sigmoid, product, a copy
  and three adds, scale; then scale, sigmoid, a repeat, product, add.

(The graph was cut at each kernel then. Since 2026-12-25 the kernels are nodes of the graph from 17 rows on, and the
hyper-connection reads and writes run on the kernels of `TS_METAL_STEP_KERNELS`; the switches they had are gone. On an
M5-class GPU the recurrence runs on those too, in blocks of 16 rows.)

The span's graph arena is also kept across a prompt's chunk rebuilds. A new Metal buffer costs ~75 ms a GB to map and
make resident, and the window grows every chunk (3.1 -> 3.5 -> 4.2 GB at 16K), so each rebuild paid 100-400 ms.

Parity (`PromptKernels_AnswerAsGgmlsOps_Metal`: a 160-token prompt and six decode steps on the synthetic fixture): 4.3e-5
relative error with the GDN kernels, every argmax equal.

| 16K prompt, phase timing (M5 Pro) | compute per 4096-token chunk | prompt + 50-70 tokens |
| --- | --- | --- |
| ggml's ops | 7.6 / 8.3 / 9.0 / 9.5 s | 44.3 s |
| + GDN kernels | 6.3 / 6.8 / 7.4 / 8.0 s | 36.9 s |
| + hyper-connection kernels | 5.2 / 5.7 / 6.3 / 6.9 s | 33.1 s |

| run (same client, DFlash2 Q4_K_M, 3 repeats) | short chat | long-gen decode | 4K TTFT | 16K TTFT | multi-turn first turn |
| --- | --- | --- | --- | --- | --- |
| before (`df2-pf1`) | 0.30 s / 15-25 tok/s | 41-43 tok/s | 8.46-8.81 s | 38.0-38.3 s | 5.7-6.2 s |
| prompt kernels + kept arena (`df2-pk`) | 0.30-0.33 s / 22-25 tok/s | 42.7-43.3 tok/s | **6.04-6.44 s** | 27.2-28.1 s | 4.1-4.6 s |
| Strata DFlash2 | 0.56 s / 19 tok/s | 47.8 tok/s | 6.32 s | 24.4 s | - |

A 4K prompt now reads as fast as Strata's. At 16K each chunk still costs ~0.55 s more per 4K of window than the one
before: the QSA layers gather every cell's block score into `[cells, T]`, sort each row for its top 2051 cells, and
attend the whole window densely.

Selecting on TensorSharp's kernels, a per-token radix select of the best 2051 allowed cells written straight into the
attention mask, took the window out of the span's arena (3.4 GB at every chunk of a 16K prompt) and 0.1-0.6 s out of a chunk.
(The shared runtime selects whole blocks with ggml's indexer instead, so those kernels are gone.) What grew with the window
then was the attention itself, which read every cell of it.

From a 12K window on, the attention reads only each token's chosen cells too (`TS_METAL_QSA_ATTN`): the selection
writes them as ascending lists, and one threadgroup per (token, kv head) gathers them 32 at a time, with the kv head's
12 query heads as the rows of the products (Strata's `qsa_attn_mm` arrangement, on F16 caches). Against ggml's flash
attention over the same cells it differs by rounding (4.7e-5). Its cost does not depend on the window, ggml's does:
+0.40 s a chunk at a 4K window, +0.20 s at 8K, -0.23 s at 12K, -0.62 s at 16K, hence the 12K threshold
(`TS_METAL_QSA_ATTN_MIN_CELLS`).

That first kernel computed with simdgroup matrices and ran ~3x below ggml's flash attention per unit of work: on an M5,
ggml's attention runs on the Metal 4 tensor API (the matrix units). The kernel was rewritten on that API too: the structure of ggml's tensor flash attention (`matmul2d` for Q.K^T
and P.V over four simdgroups, lazy rescaling, O in a cooperative tensor) with the chosen cells' keys and values
gathered into threadgroup memory. It is compiled as its own library at Metal language 4.0, on M5-class devices only
(ggml's rule), so a device or SDK without the API keeps every other kernel and falls back to the simdgroup one. At Flash
Next's shapes (4096 tokens, 24 query heads over 2 kv heads, a 16K window) a layer takes 42 ms instead of 79; it answers as a
double-precision reference to 1.9e-4. Against ggml's flash
attention per chunk: +0.18 s at a 4K window, -0.20 s at 8K, -0.57 s at 12K, -0.97 s at 16K, so the threshold is 8K
there. 16K smoke: chunks 5.06 / 5.24 / 5.29 / 5.34 s instead of 5.06 / 5.44 / 5.86 / 6.31 s with ggml's attention.

(Since 2026-12-25 a prompt's attention on an M5-class GPU is a node of its own, `tsg_prompt_attn`, for causal masks and
chosen cells alike and at any window: 32 rows of (token, query head) share a threadgroup and the union of their cells.
It replaced the second kernel; the first one still serves the GPUs without the tensor API. See
[qwen4.md](qwen4.md#a-prompts-attention-on-ggml_metal).)

| run (same client, DFlash2 Q4_K_M, 3 repeats) | short chat | long-gen decode | 4K TTFT | 16K TTFT | multi-turn first turn |
| --- | --- | --- | --- | --- | --- |
| + QSA selection and attention kernels (`df2-sa`) | 0.30-0.32 s / 21-25 tok/s | 38.4-42.7 tok/s | **5.92-6.14 s** | **24.48-25.25 s** | 4.0-4.5 s |
| + attention on the tensor API, route tail skip (`df2-mm`) | 0.30-0.32 s / 20.5-25.8 tok/s | 43.0-45.0 tok/s | **5.97-6.22 s** | **23.91-24.23 s** | 4.0-4.5 s |
| Strata DFlash2 | 0.56 s / 19 tok/s | 47.8 tok/s | 6.32 s | 24.4 s | - |

### Concurrent requests on ggml_cuda, 2026-11-09

Requests at once on `--backend ggml_cuda` (RTX 5090, 32 GB; ISTA Q2_0 with the MTP head, MAX_CONTEXT 131072) failed:

- Every concurrent request's cache holder was the whole window: 3.6 GB of K/V and indexer keys.
- The 19.1 GB expert tier left about 4.6 GB, so the second request's state took the GPU's last memory.
- Its token span then could not allocate, and every concurrent request answered HTTP 500.
- In an earlier run, the fourth request's per-slot cuBLAS handle could not be created, and ggml aborted the server.

Now:

- A concurrent request's holder starts at 2048 rows and grows with its request, as on Metal.
- A request whose state does not fit beside a 1 GB headroom waits for a running request (the scheduler defers it).
  Its state is counted at 8192 rows plus its recurrent state, about 0.5 GB at F16. The prefix cache evicts retained
  conversations first.
- A lane count has the expert tier keep that room for that many sequences. With 4 lanes the reserve is 1.5 GB: the
  tier goes from 19.1 to 17.7 GB, and from 94.2% to about 92% of the profiled routes.
- A per-request backend that cannot get its cuBLAS handle fails that request, not the process.

Same client as above. The engine bench runs 256-token decodes twice; standard-v1 concurrency is three rounds of four.

| run | long-gen decode | parallel_2 | parallel_4 | standard-v1 concurrency |
| --- | --- | --- | --- | --- |
| before | 85.6-94.2 tok/s | HTTP 500 | HTTP 500 | 12 of 12 failed |
| 1 lane | 80.7-98.1 tok/s | 59-65 tok/s, 2/2 correct | 92-95 tok/s, 4/4 | 12 of 12 completed, 31-37 tok/s each |
| 4 lanes | 79.0-88.6 tok/s | 66-75 tok/s, 2/2 | 91-94 tok/s, 4/4 | 12 of 12 completed, 30-36 tok/s each |

Those requests still waited ~5 s for their first tokens, and a lone 73-token prompt waited 1.1-1.4 s. A prompt span of
65-127 rows was wider than a discrete GPU's tier splits (64) and narrower than the seam streams (128). Every route of
every layer ran on the host: 1.1-1.4 s of compute against 0.27-0.29 s at 64 rows. The tier now splits up to the
streaming width (see Expert tiers above).

After that, at 1 lane following four concurrent requests, a 4K prompt failed. The draft head's catch-up over its
1,045-row chunk asked 1.29 GB of a GPU with ~1.4 GB free. A catch-up whose graph does not fit now goes in halves, as
the target's prompt spans do (that run halved it 1.32 GB -> 660 -> 330 -> 165 MB).

| run, both fixes | long-gen TTFT / decode | standard-v1 concurrency TTFT | parallel_2 | parallel_4 | 4K / 16K TTFT |
| --- | --- | --- | --- | --- | --- |
| 1 lane | 0.20-0.23 s / 90-97 tok/s | 0.84-1.47 s | 91-106 tok/s | 93-128 tok/s | 5.8 / 21-27 s (after the concurrency rounds) |
| 4 lanes | 0.20-0.25 s / 90-92 tok/s | 1.20-1.72 s | 90-104 tok/s | 122-126 tok/s | 5.8 / 22.1 s |

No request failed in either arm.

Greedy identity holds only in an exact arm that runs each sequence through its own one-row span:

- The exact arm turns off the prefix cache, the route tail skip, tier adaptation and hybrid misses
  (`TS_SCHED_PREFIX_CACHE=0 TS_MOE_ROUTE_TAIL_SKIP=0 TS_MOE_TIER_ADAPT=0`, and the GPU's share of misses off).
- With the arena decode turned off as well, four requests at once give the same text as alone, 4 of 4, and so do
  repeats of each alone, 4 of 4. That arm does a parallel_4 wave in 18.5 s, against 14 s with the batched arena.
- With the batched arena, parallel matches solo 0 to 1 of 4, with or without speculation. ggml picks its matrix kernels
  by row count, so a batched step rounds differently from a lone request's, and greedy text can part at a near tie.
- Under the default settings solo repeats are not identical either (1 of 4), as on the direct engine.

The ggml path reads its host experts and the PLE n-gram table through the page cache. On this pod's network volume,
which drops a file's page cache whenever it is opened, ggml_cuda decoded at 1.8-4.7 tok/s. The runs above read the PLE
shard from RAM (`/dev/shm`).

## Multi-GPU

Both placements and their hybrid (`--tp T --layer-split P`, every stage's layers as per-rank graphs over its own T
devices) are the shared runtime's.

- **`--tp N`** runs per-rank graphs on `cuda`, `ggml_cuda` and `ggml_vulkan`.
  Vulkan reduces partial sums through host memory. Each
  rank traces its shard of every step: the attention and GDN heads split as
  Qwen 3.5's (a rank owns a contiguous block of key heads and the value heads
  that read them), and each routed and shared expert splits by its width
  (gate/up by output rows, down by input blocks on quantization-block
  boundaries). The hyper-connection mixers, the PLE layer and QSA's indexer run
  whole on every rank from replicated weights and the rank's own copy of their
  state, so every rank selects the same blocks. Each block's partial sum is
  all-reduced in F32 before it joins the rank's copy of the residual streams. A
  degree that does not divide the attention heads, the KV heads or an expert's
  width is refused at load. For local TP on a single stage, `--n-cpu-moe` and
  `--cpu-moe` select host experts. If neither flag is set, `ggml_cuda` and discrete
  `ggml_vulkan` can keep early layers’ experts on the host according to available
  VRAM. Hybrid and multi-node TP exclude this host-expert path.
- **`--layer-split N`** places whole layers on each device (`ggml_cuda`,
  `ggml_vulkan` and `cuda`). The hyper-connection streams pass from stage to
  stage as the residual rows; each stage keeps its layers' K/V, QSA, GDN and PLE
  state. On `ggml_cuda` each stage plans its own expert placement unless
  `--n-cpu-moe` / `--cpu-moe` is given.
- **Across nodes**, on `ggml_cuda`, add `--tp-node-id` and `--tp-peers` to either
  mode; N is the GPU count on each node. A multi-node pipeline keeps no retained
  slots. See the [multi-node guide](../multi-node-inference.md) for launch order
  and the remaining limits.

Coverage on `Qwen4ExpSyntheticModelBuilder` fixtures
(`InferenceWeb.Tests/Qwen4ExpRuntimeTests.cs`), with QSA dense and selecting:
whole-layer stages and per-rank graphs answer as one device on the managed CPU
over simulated devices (`StagesMatchOneDeviceOnTheManagedCpu`,
`RankGraphsMatchOneDeviceOnTheManagedCpu`, `RankGraphsSelectTheSameQsaBlocksAsOneDevice`)
and on two CUDA GPUs (`StagesOnTwoGpusMatchOneGpu`, `RankGraphsOnTwoGpusMatchOneGpu`,
`HostExpertsOnTwoGpuStagesMatchOneGpu`). `eng/ForcedLogitProbe` compares
full-model logits while forcing identical token histories, so an early greedy
mismatch cannot hide the numerical error of later decode steps.

Measured on two RTX PRO 4000 Blackwell (24 GB each, PCIe, no NCCL; the `Q2_0` preset
with `MAX_CONTEXT=16384`, `TS_Q4E_HC_Q8=1`, `TS_Q4E_MTP_EXPERTS=q2_0`; 512/128 best of
two): `ggml_cuda --tp 2` prefills 1,935 tok/s and decodes 73.5, and its 5,130-token
prompt takes 4.0 s (3.4 s over two stages). This family sums every partial exactly,
which without NCCL ran one collective per 32,764 floats (18.4 s for that prompt) until
TensorSharp's exact all-reduce over peer memory took the wider partials. Direct CUDA's
numbers, the recorded tensor-parallel decode steps and the history of these figures are
in [unified-execution.md](../design/unified-execution.md) sections 9.6 and 9.7.

**Historical: `Qwen4ExpModel`'s tensor parallelism.** The removed implementation
split only the FFNs under `--tp` on `ggml_cuda`: gate/up produced local
intermediate channels, gathered in FP32 before the down projections computed
disjoint output rows, while attention, GDN, QSA and PLE ran replicated and the
head ran on rank 0. It needed exact-strip MMQ kernels for a fixed list of FFN
weight types (IQ1_M and float FFNs were refused), kept overlapping 128-row edge
tiles, and disabled prefix checkpoints under TP. Its numerical fixtures
(`eng/tests/qwen4exp-tensor-parallel.py`, `eng/tests/qwen4exp-tp-quantized-ffn.py`)
called native entry points that went with it and were deleted. With its batched
decode arena, two H100 NVL (Q8_0, `--tp 2`, greedy, 384 tokens a request) decoded
64 / 92 / 123 / 146 / 165 tok/s at 1 / 2 / 4 / 8 / 16 requests, against 64 / 62 /
32 / 28 / 31 one at a time. The validation sections below measured it.

### UD-Q2_K_XL TP2 validation, 2026-10-05

> **Historical (`Qwen4ExpModel`).** This section and the next measured the removed implementation's FFN-only
> tensor parallelism; they do not describe the runtime's `--tp`.

The supplied checkpoint runs with `--backend ggml_cuda --tp 2` on two NVIDIA
A40 GPUs, retaining its original quantized bytes and upstream MMQ arithmetic.
The deployed native SHA-256 is
`a7d30f8ac0648372b8fd63881b9a2c915032b75ee2e51299265d61349d793301`;
upstream ggml remains unchanged at
`ffa4e8b80930029a35991f94e7c8a93cd67730ab`.
This VM's behavioral CUDA peer-access probe fails, so NCCL uses shared-memory
transport for the F32 FFN gathers.

- All 39 managed TP tests passed, with no failures or skips.
- Native strip checks passed 410 CPU comparisons and 820 CUDA comparisons
  across all 14 supported formats, with 410 checks on each A40. CUDA gate/up
  inputs have width 2560; token widths include 1, 4, 8, 9, 17, 31 and 129.
  Of the CUDA checks, 524 use the owned MMQ strip path and 296 use the upstream
  CUDA path selected for smaller shapes.
- All 26 complete synthetic FFN comparisons were bit-identical at hidden
  width 2560 / FFN width 640, with 16 experts and 10 selected experts. They
  cover IQ2_XS/IQ4_NL routed gate/down with Q5_K/Q8_0 shared weights, and
  IQ3_XXS/IQ4_NL with Q6_K/Q8_0, at widths 1 through 9, 17, 31, 128 and 129.
- Five full-model forced-history cases, with 24 rows each, produced
  29,798,400 F32 logits byte-identical to the original layer-split-2 binary.
  Five greedy answer cases passed arithmetic, extraction, Python behavior,
  ordered-square and thinking checks; their outputs also match the candidate
  layer-split-2 outputs byte-for-byte.
- The exact interactive options `--interactive --think --max-tokens 20000`
  with this model and `--backend ggml_cuda --tp 2` completed two turns at EOS,
  answering `703` then `720`, generating 163 and 76 tokens at 46.1 and 45.4
  tokens/s. The second turn reused 232 of 256 prompt tokens.

CUDA graph-enabled numerical checks passed. Targeted Q5_K memcheck with
`GGML_CUDA_DISABLE_GRAPHS=1` reported zero errors. The graph-enabled sanitizer
attempt reported handled CUDA graph-update API status 910 and is not counted
as a clean sanitized capture run. The short interactive turns do not validate
a full 20,000-token generation. Long context, vision, perplexity, TP4 and other
devices were not evaluated in this campaign. Generated evidence stays in
ignored `docs/validation/qwen38-q2-tp/`; reusable answer validation is
`eng/validation/validate-qwen4exp-tp-answers.py`, with requests in
`InferenceWeb.Tests/Fixtures/Qwen4Exp/tp-quality-requests.jsonl`.

Four fresh CLI starts compared layer2, TP2, TP2, layer2 with F16 KV, context
4096, two CPU threads and fixed-input pp512/tg128. Each start performed normal
kernel warmup and four timed repetitions. Throughput cells show **first /
median of repetitions 2–4 / range of all four**, in tokens/s; load excludes
kernel warmup.

| Mode / start | Load (s) | Warmup (s) | pp512: first / median / range | tg128: first / median / range |
| --- | ---: | ---: | --- | --- |
| layer2 / 1 | 20.49 | 138.68 | 942.0 / 998.6 / 942.0–1010.6 | 53.6 / 53.9 / 53.6–54.1 |
| TP2 / 2 | 46.56 | 2.47 | 806.8 / 882.2 / 806.8–884.6 | 49.4 / 51.5 / 49.4–52.2 |
| TP2 / 3 | 48.42 | 2.43 | 797.2 / 824.8 / 797.2–841.8 | 48.5 / 50.3 / 48.5–51.4 |
| layer2 / 4 | 19.51 | 138.08 | 942.2 / 986.2 / 942.2–998.1 | 52.8 / 53.4 / 52.8–53.6 |

Pooling the six later repetitions per mode gives TP2 **848.0 pp / 51.4 tg**
versus layer2 **997.4 pp / 53.65 tg** tokens/s: TP2 is 15.0% slower for prefill
and 4.2% slower for decode in this workload. Use `--layer-split 2` for the
highest measured throughput here. TP2 performs additional overlapping edge-row
work, replicates attention and uses two F32 gathers per FFN. These measurements
do not isolate each cost. Weight uploads occur during different startup stages
in the two modes, so compare load together with warmup when assessing startup.

All four untimed greedy chains (prefill plus 128 decode tokens) were identical;
runtime binary hashes and clean upstream identity stayed unchanged. Timings
use a repeating 17-token input cycle that can favor hot PLE rows and expert
locality. OS caches were not cleared and GPU clocks were not locked. Results
exclude natural chat formatting, HTTP, scheduling and sampling, and do not
establish real-text, long-context or cold-storage throughput. Complete logs,
timings and identity snapshots are in the ignored
`docs/validation/qwen38-q2-tp/benchmark-20261006T010554Z-21317/` directory.

### Earlier UD-IQ4_XS validation

On the UD-IQ4_XS checkpoint and NVIDIA A40, TP2 and TP4 each match the stabilized
plain layer2 execution byte-for-byte over 120 full-vocabulary rows: three text
prompts, a one-token synthetic prompt and a 128-token synthetic prefill, with
24 forced steps per case. TP2 uses the same native build (`da25f156`) for
both paths; TP4 uses native `1ba6d7a4` against the saved `da25f156` plain reference.
The final HTTP and speculation checks below use native `473ee64d`.
These runs use unchanged ggml `353b63b439f27ab2cc19dac97ab1681ba6d2d084`.
Stabilizing CUDA prefill rounding can
change logits or low-margin greedy choices from older binaries; original
reference vectors are retained separately and are not claimed as bitwise
compatible. In the final HTTP comparison with the original binary, the first
logit vector has relative L2 error 0.0416; 14 of 16 text strings match exactly,
with punctuation-only differences in the other two. That historical numerical
comparison does not pass the strict parity gate.

The final CUDA TP2 HTTP run matches same-build layer2 execution on all 16 text
prompts, four tool round-trips and four image answer turns; its first real
prefill's 248,320 logits are byte-identical. Learned MTP and n-gram speculation
each preserve all 96 plain-greedy tokens in both text and image tests. The
stress configuration uses `TS_SPEC_DRAFT=7 TS_SPEC_PMIN=0`; learned MTP actually
reaches verify width 8 in both scenarios and exercises rejection rollback.
All runs exit cleanly, with unchanged runtime binaries verified before and
after execution.

A separate six-start benchmark used 2× NVIDIA A40, UD-IQ4_XS, context 4096,
F16 KV, 128-token kernel warmup and two CPU threads. The table preserves both
starts per mode in execution order. Each process times five fixed-input
pp512/tg128 repetitions; a separate untimed 128-token greedy chain checks
correctness. Throughput cells show **first / median of repetitions 2–5 / range
of all five**, in tokens/s. Loading excludes kernel warmup.

| Mode / start | Load (s) | Warmup (s) | pp512: first / median / range | tg128: first / median / range |
|---|---:|---:|---|---|
| Original layer2 / 1 | 64.85 | 20.67 | 259.2 / 406.60 / 259.2–439.7 | 24.9 / 29.45 / 24.9–36.6 |
| Current layer2 / 1 | 48.98 | 21.51 | 262.7 / 427.75 / 262.7–446.5 | 30.3 / 37.90 / 29.2–38.0 |
| Current TP2 / 1 | 85.68 | 10.78 | 229.0 / 345.75 / 229.0–358.9 | 22.0 / 24.10 / 18.2–25.9 |
| Original layer2 / 2 | 68.74 | 22.14 | 255.9 / 419.25 / 234.0–454.1 | 29.2 / 30.40 / 29.2–35.7 |
| Current TP2 / 2 | 80.22 | 12.56 | 230.3 / 349.15 / 213.9–356.7 | 18.6 / 27.30 / 14.2–34.3 |
| Current layer2 / 2 | 25.66 | 18.13 | 258.3 / 414.65 / 234.9–422.1 | 30.3 / 33.85 / 30.2–37.8 |

All six processes exit cleanly and pass runtime identity guards. Both current
layer2 and TP2 starts produce exactly the same full greedy chain. Their
aggregate steady rates are layer2 **421.20 / 35.875** versus TP2
**347.45 / 25.70** tokens/s: TP is **17.5% slower for prefill and 28.4% slower
for decode** on this machine. Attention and recurrent state are replicated;
two exact-F32 FFN collectives per layer add communication overhead on these
PCIe GPUs (`NCCL_P2P_DISABLE=1`). Layer splitting is the faster measured option.

The original binary's synthetic greedy chain diverges from all current runs
at zero-based decode index 50. Its strict compatibility comparison remains
failed; current/original throughput ratios are not qualified by token parity.
These are mixed/warm-cache loads without page-cache eviction, and GPU clocks
are observed rather than locked. The substantial timing and loading variation
precludes a cold-storage or universal speedup claim.

One additional TP2 diagnostic used the same binaries and settings with
`GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_BF16_THRESHOLD=0`. Its full greedy
chain and runtime guards passed, but the tradeoff was mixed: pp512
**216.3 / 309.15 / 202.7–321.4**, tg128 **16.5 / 30.30 / 16.5–40.1**
(first / steady median / all-five range), load 100.69 s and warmup 10.05 s.
This single start reduces prefill throughput and does not justify changing the
default NCCL transport.

The historical measurements below (on `Qwen4ExpModel`) are for **layer splitting**, not tensor parallelism.

Measured on 2× A100-80GB, Qwen3.8-Flash-Next-UD-Q2_K_XL (73.4 GiB):

- greedy output is **byte-identical** between the 1-GPU and the 2-GPU run
  (same SHA-256).
- VRAM 24.2 GB + 26.2 GB — roughly half the model on each card instead of all
  of it on one.
- throughput unchanged: prefill ~1520–1550 t/s and decode ~56 t/s either way.
  For reference, llama.cpp on the same box: 1 GPU pp1536 1094 / tg128 61.2;
  2 GPUs `-sm layer` 1200 / 61.5 — so llama.cpp also gains ~10% prefill and
  ~0 decode from the second card.

Startup prints which mode ran and the per-GPU layer/byte split.

## Serving on `--backend cuda`

`--backend cuda` serves the family through the shared decoder runtime (`Qwen4ExpRuntimeModel`), whose graphs run on the
CUDA graph executor. Its serving contract is the runtime's, as on `ggml_cuda`: every request has a slot of its own, the
running requests' decode steps run together, `--tp N` runs per-rank graphs, `--layer-split N` places whole layers, and
`--n-cpu-moe` / `--cpu-moe` leave routed experts to the host; `--tp T --layer-split P` runs per-rank graphs on every stage's group. The
preset is `config/qwen3.8-flash-next-cuda.json`; its `TS_Q4E_HC_Q8` and `TS_Q4E_MTP_EXPERTS` settings are read by the
runtime. This path has not been measured on a GPU since the direct engine below was removed, so no figure in this card
describes it.

## Benchmark matrix

[`benchmark_config_glm53_qwen38.json`](../../benchmarks/engine_comparison/benchmark_config_glm53_qwen38.json)
registers this model as `qwen38-flash-next` at a pinned Hugging Face revision,
with its `mmproj-BF16.gguf` attached so the `image` scenario can run. Two
registry facts are worth repeating here.

The published Q8_0 shards carry **no** `nextn`/`mtp` tensors at all, so
`mtp_supported` is false and `--mtp on` cells are gated out with a reason
rather than quietly serving standard decode.

This historical matrix runs the model on the column that passes `--layer-split N`.
Its split degree comes from `--layer-split`, so on a backend column
that passes none, TensorSharp builds a single-device context and all 175.3 GiB
land on one card. The config therefore gives it a `min_tp` (4, the weights-only
floor — 8 is the degree the 8×A40 box is meant to use) and the harness records
its cells on the no-`--layer-split` column as skips reading
`needs --tp 4 (does not fit 1 GPU(s))` instead of letting them OOM. In this
harness message, `--tp` is the legacy GPU-count selector; the selected column
passes `--layer-split` to TensorSharp. Run it as:

```
python run_matrix.py --config benchmark_config_glm53_qwen38.json \
    --models qwen38-flash-next --backends ggml_cuda_split
```

That column tells llama.cpp `--split-mode layer` over the same GPUs, so the
reference column uses the same placement on both engines. It does not measure
the newer TensorSharp `--tp` implementation.
