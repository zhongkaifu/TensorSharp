# Qwen4-35B-A3B (`qwen4exp`)

[← back to model index](README.md) | [中文](qwen4_zh-cn.md)

TensorSharp runs Qwen4-35B-A3B through the `Qwen4ExpRuntimeModel` shared decoder
with GGUF or a local Hugging Face safetensors snapshot. The production Qwen4 model and
the earlier [Qwen3.8-Flash-Next preview](qwen38-flash-next.md) both use
`general.architecture = qwen4exp`; their weights, dimensions and companion files
are different. Current source handles Qwen4's merged projection tensors,
`qwen4` pre-tokenizer and compact reasoning/template framing. The presets below
record model-specific Metal and CUDA validation for their stated checkpoints and settings.

## Model and downloads

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is the
Apache-2.0 multimodal MoE released on December 4, 2026. It accepts text, images
and video and generates text. The publisher describes about 35B main parameters,
3.8B active parameters per token and 20.5B PLE n-gram parameters. Its declared
context window is 1,048,576 tokens; this is model metadata, not a tested
TensorSharp context length. See the [official configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json).
TensorAgent now defaults to a **1,048,576-token logical window**, with at most
**2,048** KV cells initially and growth on demand. Loading with that limit is not
a benchmark of a request at the full 1M window.

The primary recipe uses [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. Download both
`UD-Q4_K_XL` shards, keep them together, and pass the first to `--model`.
This package includes the NextN MTP block: its GGUF declares 41 blocks and
`nextn_predict_layers = 1`, leaving 40 decoder blocks. Enable the embedded
head with `--spec`; no separate `--draft-model` is needed. This revision
(December 9, 2026) retrained that head: the publisher measured 3.07 accepted
drafts a step, against 2.51 for the first release. The rest of the model did not
change (the headers, the sampled tensors and the second shard are equal), so
files from the first release keep working and need no new download.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-*.gguf" \
  --local-dir models/qwen4-35b-a3b
```

For image or sampled-video input, also download the matching `mmproj-F16.gguf`
from that revision. Use Qwen4's own companion files; the Flash Next projector
and draft head are separate artifacts.

[ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30)
is another distribution (revision `06c1bf24df22f0045948928730f4ac8169a81f30`).
Its `Q2_K`, `Q4_K`, `Q4_K_M` and `Q8_0` main models each have three shards,
and its projector is `mmproj-Qwen4-35B-A3B-Q8_0.gguf`. The inspected main-model
header contains 40 blocks without an embedded NextN block; its separately
published MTP sidecars use a different loading path. Do not transfer the
embedded-MTP recipe or validation between packages solely by model name.

## Hugging Face safetensors

For the same checkpoint used by vLLM and SGLang, download the
[RadixArk ModelOpt NVFP4 snapshot](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4).
TensorSharp reads the local `config.json`, the tokenizer under `tokenizer-compat/`
or at the snapshot root, and the indexed safetensors shards. Pass the snapshot
directory, the index, or an indexed shard to `--model`.

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/qwen4-nvfp4
MAX_CONTEXT=32768 TENSORSHARP_HF_CACHE="$PWD/models/tensorsharp-cache" \
  dotnet run --project TensorSharp.Server.Host -c Release -- \
  --model models/qwen4-nvfp4 --backend ggml_cuda
```

For concurrent text serving on a Linux Blackwell GPU, use the
[Blackwell NVFP4 preset](../../config/local/qwen4-35b-a3b-blackwell-nvfp4.json) with
`TENSORSHARP_QWEN4_SNAPSHOT` set to the local RadixArk snapshot directory. The
same file works with the [headless TensorAgent launcher](../../TensorAgent/README.md#on-the-desktop-macos-and-windows).

The NVFP4 name describes the ModelOpt weights. The Blackwell preset and its
long-context overlay both use an F16 KV cache. TensorSharp's `q4_0` KV option
uses GGML's separate block-quantized format.

The first load writes roughly 21 GB of derived weights for this snapshot.
The official BF16 snapshot needs roughly 46 GB of derived weights.
Later loads reuse the cache. Set `TENSORSHARP_HF_CACHE` to a writable location
with that much free space. The default is the platform's local application
data directory under `TensorSharp/huggingface`. The loader maps the remaining
weights from the original safetensors, including the FP8 PLE table on the host.

On `ggml_cuda`, routed NVFP4 experts keep their per-expert weight scales
when host expert execution, streaming or accelerator tiers move the weights.
For decode tuning, `TS_Q4E_HC_Q8=1` converts the BF16 down and up matrices of
the hyper-connections to Q8_0 once at load. This reduces their device memory
traffic and can change generated tokens.

On Blackwell with `ggml_cuda`, `TS_Q4E_CUDA_NVFP4_DECODE=1` enables W4A4 for
single-device Hugging Face NVFP4 decode batches of 9–16 requests with one
token per request. Default decode and recurrent verification use W4A8.
`--nvfp4-prompt-activations q8` requests W4A8 for those batches too.
The process-wide `GGML_CUDA_MMQ_PREC` takes precedence. With the opt-in,
generated tokens can depend on the number of requests sharing a decode step.

`TS_GGML_CUDA_GDN_PACKED_DECODE=1` fuses the causal convolution with SiLU
and prepares Q/K norms and gates inside the batched CUDA DeltaNet scan.
The recurrent state remains FP32.

For the single-device CUDA Safetensors path, these decode options follow
the kernel and stream organization used by SGLang for Qwen4.

- `TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION=1` reads 2–16 independent F16 KV windows in
  one launch per layer, while all requests are within the dense QSA budget.
- `TS_GGML_CUDA_HC_READ=1` uses BF16 Tensor Cores for Blackwell
  hyper-connection reads at 9–16 one-token rows. The low-rank projections
  round their activations to BF16.
- `TS_Q4E_CUDA_MOE_OVERLAP=1` schedules the BF16 shared expert alongside the
  routed experts inside the captured CUDA graph on Blackwell at 9–16
  one-token rows with resident experts.
- `TS_GGML_CUDA_SHARED_EXPERT_GATE=1` fuses the scalar shared expert gate and
  the addition to the routed output.
- `TS_GGML_CUDA_BATCHED_QSA_KEYS=1` batches raw F16 indexer-cache writes and
  pooling of the last complete block for 2–16 single-token text requests
  inside the dense QSA budget. It requires the d128, ratio-4 indexer.
- `TS_GGML_CUDA_BATCHED_DECODE_KV_STORES=1` batches indexed d256 F16 K/V writes
  at 2–16 requests independently of the attention kernel.
- `TS_Q4E_CUDA_BATCHED_PLE_CONV=1` batches the causal PLE convolution, history
  update, and residual for single-token CUDA decode. `TS_Q4E_CUDA_PLE_REFILL=1`
  refills the existing Safetensors PLE input buffer on replay.
- `TS_GGML_CUDA_HC_PIPELINE=1` combines hyper-connection scatter with the next
  read's normalization when `TS_GGML_CUDA_HC_READ=1` applies.
  `TS_GGML_CUDA_HC_ASYNC_TILES=1` prefetches its BF16 projection tiles.
- `TS_GGML_CUDA_GDN_GATED_NORM=1` fuses d128 recurrent output normalization
  and gating across the decode batch.
- `TS_GGML_CUDA_GREEDY_REDUCE=1` reduces large-vocabulary greedy logits on
  CUDA and copies the selected IDs back to the host. Equal logits choose the
  lowest token ID.
- `TS_Q4E_CUDA_Q8_RECURRENT=1` converts eligible BF16 recurrent projections
  of a single-device CUDA Safetensors model to Q8_0 before loading them into
  device memory. This option changes projection precision and can change
  generated tokens. The recurrent state stays FP32.
- `TS_Q4E_CUDA_PLE_UVA=1` page-locks the supported FP8 PLE Safetensors mappings
  during model load on Linux, then uploads row IDs and looks up the rows on
  the GPU for 2–16 single-token requests. The option uses pinned system RAM
  for the table. If registration is unavailable, the runtime uses host lookup.
- `TS_Q4E_CUDA_PLE_UVA_PREFILL=1` extends the mapped lookup to batches of prompts
  with at most 1,024 total rows when the table is registered.
- `TS_UNIFIED_GREEDY_PREFILL=1` returns the selected first token from the
  final multi-token prompt chunk for eligible single-GPU greedy requests.
  The option applies with prefix caching and speculative decoding disabled.
- `TS_GGML_CUDA_PREFILL_JOIN=1` joins independent ragged prompt rows once on the
  CUDA executor. `TS_GGML_CUDA_GDN_PREFILL=1` groups FP32 scans of 2–16 GDN
  slots with up to 63 prompt tokens per slot. `TS_GGML_CUDA_GDN_PREFILL_NORM=1`
  can then normalize the entire score matrix in a single pass.
- `TS_GGML_CUDA_SPARSE_PREFILL=1` lets the executor attend to selected cells
  directly during eligible single-GPU F16 KV prefill. It reuses the graph's
  QSA picks and causal tail. (Prompt steps on `ggml_cuda` always create their live
  causal masks on the device and skip masks that the lowered graph no longer reads.)
- `TS_GGML_CUDA_QSA_PREFILL_TOP_K=1` fuses exact TopK512 selection with the
  expansion into visible K/V cells for eligible sparse prefill with at least
  256 query rows, 4,096 score columns, and a 64 MiB FP32 score matrix. Equal
  scores at the selection boundary keep the earlier columns first.
- `TS_GGML_CUDA_SPARSE_DECODE=1` passes the selected KV indices to GGML CUDA
  during eligible single-stream F16 decode. `TS_GGML_CUDA_QSA_DECODE_DIRECT_SCORE=1`
  reads the mapped F16 pooled keys directly and keeps FP32 index scores.
- `TS_GGML_CUDA_PREFILL_INDEX_BF16=1` opts into a Tensor Core scorer for eligible
  four-head, 128-wide QSA prefill. It uses BF16 query and index-key operands,
  accumulates FP32 scores, and feeds TopK. BF16 rounding
  can change which blocks are selected near the score cutoff.
- `TS_GGML_CUDA_PREFILL_INDEX_PIPELINE=1` stages the next key tile while the
  active tile is scored on eligible SM120 devices. It applies when the BF16
  scorer is enabled and retains its score precision and TopK semantics.
  The Blackwell long-context preset enables the pipeline.

For single-stream prompts up to 256K on Blackwell GPUs with 32 GB or more, pass the
[long-context settings](../../config/local/qwen4-35b-a3b-blackwell-long-context.json)
as a second `--config` after the NVFP4 snapshot preset. It uses 4,096-token
prefill chunks, fuses GDN prompt convolution with Q/K normalization, and shares
selected K/V reads across pairs of adjacent QSA queries. It enables fused
TopK512 selection and cell expansion. Eligible wide projections share their
BF16 activation conversion.

On SM12x, wide hyper-connection prefill schedules neighboring stream groups together to reuse the block output
from cache; `TS_GGML_CUDA_HC_PREFILL_ROW_ORDER=0` keeps the previous launch order. Single-row QSA decode with
at least 2,048 pooled keys uses coalesced four-value key loads and interleaves independent head calculations while
preserving the FP32 dot and reduction order. `TS_GGML_CUDA_QSA_DECODE_TILE=0` restores the previous kernel.

GGML CUDA can prepare the next grouped F32 hyper-connection normalization
while it writes the residual streams. This applies to four 2,048-wide streams
and 128–4,096 prompt rows. The prepare step matches the next normalization's
residual, gamma and epsilon. On SM12x, eligible sparse prompt steps with eight
query heads per KV head also use contiguous lanes to gather the selected F16
cell vectors. `TS_GGML_CUDA_HC_PREFILL_NORM=0` and
`TS_GGML_CUDA_QSA_PREFILL_COALESCED_KV=0` control these optimizations independently.

With `--backend cuda`, the tensor executor uses the tiled QSA scorer when the
CUDA graph image includes it and a prompt step has at least 32 rows and 512
pooled keys, with four 128-wide index heads and four cells per pool. The scorer
reuses FP32 queries and F16 pooled keys while preserving the FP32 accumulation
order and causal mask. On SM12x, prompt steps with at least 256 rows and
4,096 pooled keys use 64-key tiles with eight-lane groups that preserve the
same FP32 reduction tree. Set `TS_CUDA_QSA_PREFILL_WIDE_TILES=0` to retain
32-key tiles or `TS_CUDA_QSA_PREFILL_TILED_SCORES=0` to use the original scorer.

With an SM80-or-newer Direct CUDA graph image, set
`TS_CUDA_QSA_PREFILL_PAIR=1` to share selected F16 K/V loads across two prompt
rows when there are eight query heads per KV head. Set
`TS_CUDA_QSA_PREFILL_TOP_K=1` for the exact wide-prompt selector with four-cell
blocks, 512 picks, at least 256 rows and 4,096 columns, and a 64 MiB score
matrix. Both options are scoped to sparse prompt steps.

On SM12x, Direct CUDA gathers selected F16 K/V cells with contiguous lanes
for independent query rows when there are at least 32 prompt rows and eight
query heads per KV head. The kernel keeps the original floating-point casts
and softmax reduction order. On SM120 it stages selected values during the
softmax calculation. Set `TS_CUDA_QSA_PREFILL_COALESCED_KV=0` to use the original
gather. The Direct CUDA executor also reuses a preceding hyper-connection
scatter in the F32 grouped norm on eligible SM12x prompt steps. Set
`TS_CUDA_HC_PREFILL_NORM=0` to run the two operations independently.

Direct CUDA reuses the selected expert order and gathered gate/up input in
steps of at least 32 rows. On Blackwell, eligible NVFP4 expert projections
batch activation quantization and grouped TMA launches. Gate/up projections
reuse the quantized input when they share the same gathered rows. Eligible
medium expert products share split-K launches while preserving each product's
reduction order. For contiguous F32 expert outputs, one kernel applies the
down projection scale, routing weight, and route sum in the original order.
`TS_CUDA_NVFP4_GROUPED_REUSE_INPUT=0` controls activation reuse and
`TS_CUDA_NVFP4_GROUPED_SHORT=0` controls grouped split-K dispatch.
`TS_CUDA_PREFILL_REUSE_EXPERT_ROUTES=0` and `TS_CUDA_NVFP4_GROUPED_EXPERTS=0`
control route reuse and grouped projections.

The shared graph executor also recognizes private expert projections consumed only by `MoeWeightedReduce`.
Direct CUDA can read these projections in expert order through their inverse permutation, avoiding a full row restore.
The weighted sum retains token-route accumulation order. Ordinary readers, shared outputs and unsupported layouts
use the original materialized path. `TS_CUDA_MOE_SORTED_REDUCE=0` disables this optimization. The hook is part of
the tensor executor and applies to other models emitting the same graph region.

For small resident NVFP4 expert steps, Direct CUDA can consume device router IDs directly and reuse the original
Q8 activation quantizer and GEMV arithmetic. This removes a host route readback that interrupts CUDA Graph capture.
Admission requires the worst-case route count to fit the existing matvec limit; wider Qwen4 decode batches retain
their original dispatch. `TS_CUDA_NVFP4_DEVICE_EXPERTS=0` restores host grouping for comparisons.

On Apple Silicon, the MLX tensor executor can score `LightningIndexer` in
FP32 on Metal. Published Qwen4 checkpoints use `--backend ggml_metal` for
their mapped n-gram tables and supported expert formats.

GGML CUDA, MLX and GGML Metal consume structural causal-mask descriptors from the shared runtime and construct the mask on
the device. Set `TS_MLX_STRUCTURAL_CAUSAL_MASKS=0` or `TS_GGML_METAL_STRUCTURAL_CAUSAL_MASKS=0` to retain host
construction. The common weight loader excludes host-only lookup tables from MLX eager preload and mmap wiring;
this memory policy does not by itself enable production Qwen4 on MLX.

For large selections that previously sorted on the host, the shared MLX executor
uses stable device sorting and builds the selected-cell mask on the device. It
preserves the host ordering of equal scores, NaNs, signed zeros and infinities;
existing narrow router kernels remain unchanged. `TS_MLX_DEVICE_TOPK=0` restores
the previous large-selection and mask paths. Real Qwen4 64K diagnostics produced
the same 128 output token IDs as the previous host-selection path. These
diagnostics do not change the public MLX loader policy.

For GGML Metal prefill, the shared graph executor expands a compatible
`TopKMask` selection directly into key lists. This skips materializing and
scanning the selected mask. An M5-class GPU does so for
[every prompt's attention](#a-prompts-attention-on-ggml_metal); on GPUs without
the Metal 4 tensor API it keeps the original attention kernel and its
accumulation order, and `TS_METAL_QSA_COMPACT_PICKS=0` restores the mask-based
compaction. All native code lives in TensorSharp; the fetched ggml dependency is
unchanged.

The MLX executor also reuses the exact F32 scoring kernel across growing matrix
dimensions with the same argument layout, instead of compiling a new specialization at each context width.
`TS_MLX_TILED_EXACT_MATMUL=1` opts into a tiled version that shares key loads across
queries and retains each output's increasing-K FP32 fused multiply-add order.
Both kernels are checked against sequential FP32 FMA, including partial tiles.
Two experimental paths remain opt-in: `TS_MLX_SPARSE_QSA=1` enables selected-cell
prefill, and `TS_MLX_SORTED_EXPERT_PREFILL=1` groups resident quantized expert routes
for three sorted MLX quantized products before restoring the original route order
and weighted sum. They implement shared graph regions and can be used by other
models emitting the same contracts. Unsupported shapes or formats retain their
existing operations. Indexed MLX decode requires both
`TS_MLX_SPARSE_QSA=1` and `TS_MLX_SPARSE_QSA_DECODE=1`; it is not enabled by the
prefill switch alone. Disabling the device TopK or LightningIndexer path also
disables the sparse fusion.
These experimental switches do not enable the public Qwen4 MLX loader.

The Safetensors text loader covers Qwen4 MoE inference with BF16 and ModelOpt NVFP4
checkpoints. Image and sampled-video input use the matching external GGUF
projector. The official FP8 checkpoint uses a different text-weight format
and the loader reports it as unsupported.

### Experimental CUDA prefill paths

All switches below default to off. The implementations use the shared tensor graph
executor and keep the checkpoint's weights and KV settings. The reference
revisions for the grouped expert and compact lookup work are SGLang
`b69214f35e86050e9e7663fefb0836c2b630b323` and Strata
`f60fcb314f0e6e58f0609fbcd1b1e83eb263e800`. Strata's published Balanced pack
uses different quantized weights and a separate PLE table. It is a separate
model configuration. [SGLang revision](https://github.com/sgl-project/sglang/commit/b69214f35e86050e9e7663fefb0836c2b630b323) · [Strata revision](https://github.com/Niko1221/Strata/tree/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800) · [Strata model card](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

- `TS_PACKED_BYTE_LOOKUP_PREFILL=1` stages only the requested FP8 PLE rows as
  packed bytes and expands them on the GPU using the existing 256-entry FP32
  table. The shared `ByteLookup` op also has a CPU reference. On eligible
  Qwen4 CUDA prefill chunks of at least 32 rows, each input token transfers
  2 KiB of table rows instead of 8 KiB of expanded values, plus the small
  lookup table per step. It reuses the runtime's next-chunk prefetch and works
  without registering the full table for UVA. Small chunks, unsupported table
  types and GGML plans that use host-expert pauses or ranked execution keep
  the existing float staging path. Direct CUDA requires the corresponding
  compiled kernel for device lookup.
- `TS_CUDA_NVFP4_DEVICE_PREFILL=1` enables the Direct CUDA executor to group
  recognized device router IDs for eligible resident NVFP4 expert products.
  It reuses a route plan and can reuse gathered and quantized gate/up input.
  The executor selects the existing Q8 matvec, split-K or TMA kernels by
  expert group size. Other input layouts, unsupported devices, activations or
  workspace sizes retain the existing executor selection. The graph preserves
  expert outer scales and the original route order of the weighted sum.
  The normal eligible range is 32–4,096 prompt rows. The additional
  `TS_CUDA_NVFP4_DEVICE_PREFILL_SHORT=1` switch, also off by default and requiring
  the main switch, admits 2–31 rows when the runtime identifies more rows than
  sequences and the existing activation policy allows the product. Ordinary
  one-row-per-sequence decode and unknown sequence contexts keep their existing
  dispatch. Prefill tails and speculative verification windows can both meet
  these guards. This extension uses the same per-expert 8/16-row Q8 thresholds
  and existing FP4 kernels. Whole-model validation in this round disables
  speculation; multi-token speculative verification has not been evaluated.
  Use the paired managed build and SM120/SM121 FP4 fatbin, or rebuild the
  CUDA kernels with nvcc. The launchers expect FP4 module v10. They decline
  a v9 FP4 image and use the available fallback products.

On an RTX PRO 4500 Blackwell, 40 feature tests passed without skips. Coverage
included the shared graph schema, bitwise `ByteLookup` checks with replacement
inputs, the Qwen4 PLE prefetch and held-back prefix, and GGML CUDA GDN. The
Direct CUDA `ByteLookup` test captured and replayed with updated packed inputs
and lookup tables. Seven of the tests used the portable compute_75 PTX for
the generic graph module, with the file read verified and CUDA's JIT cache
disabled. The initial Direct CUDA routing validation passed four targeted cases
and a 16-case grouped-expert suite containing those cases. The expanded suite
then passed 35 cases without skips, including short multirow routing, both
per-expert GEMV thresholds, unchanged pure-decode dispatch and dynamic capture
replay. The expanded suite includes the earlier targeted cases.

The [synthetic routed-projection diagnostic](../../eng/validation/CudaNvfp4PrefillProbe/README.md)
compared 1,024 and 4,096 rows with seven measured pairs per shape. It checked
every output bit and measured a synchronized graph from the router through
one expert projection and row restoration. Whole-model throughput and quality
are measured separately. On the earlier 24 GiB card, the full Direct CUDA
baseline needed host experts, and their path rejected per-expert NVFP4 scales.

## CLI, server and TensorAgent

The checksum-pinned presets download their model shards and matching F16
projector automatically:

| Hardware / workflow | Preset | Model |
|---|---|---|
| Apple Silicon, 48 GB | [qwen4-35b-a3b.json](../../config/qwen4-35b-a3b.json) | `ggml_metal`, UD-Q4_K_XL, 36.2 GB in two shards |
| NVIDIA, 24 GB GPU | [qwen4-35b-a3b-cuda.json](../../config/qwen4-35b-a3b-cuda.json) | `ggml_cuda`, UD-IQ4_XS, 32.0 GB in two shards, concurrent serving |
| NVIDIA, concurrent text | [local/qwen4-35b-a3b-cuda-dflash2.json](../../config/local/qwen4-35b-a3b-cuda-dflash2.json) | DFlash2 overlay for the NVIDIA preset |
| Skills and code tools on Apple Silicon | [agent-qwen4-35b-a3b.json](../../config/agent-qwen4-35b-a3b.json) | UD-Q4_K_XL with the agent host configuration |

The Apple Silicon and agent presets and the NVIDIA DFlash2 overlay download the
pinned companion when available. Both model packages keep the 11.5 GB PLE
n-gram table in the second shard.
TensorSharp reads its rows from the file mapping on the host, without binding
that table on the GPU. Total download size is therefore different from the
resident accelerator-weight size.

Set `TS_Q4E_PACKED_GGUF_PLE=1` to stage the requested IQ4_NL rows in their
original block format during single-device `ggml_metal` or `ggml_cuda`
prefill of at least 32 tokens. The shared graph expands them to FP32 with
`GetRows`. A Qwen4-35B-A3B token stages 1,152 bytes of PLE data and one
4-byte index in this mode, compared with 8,192 bytes of expanded data.
The switch defaults off. The runtime also supports next-chunk prefetch
with this representation.

After the usual [native backend setup](../getting_started.md), run a text
prompt with the Apple Silicon preset:

```bash
echo "Explain how an n-gram embedding differs from an MoE expert." > prompt.txt
dotnet run --project TensorSharp.Cli -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b.json --input prompt.txt --max-tokens 256
```

Serve browser chat and the OpenAI/Ollama-compatible APIs:

```bash
dotnet run --project TensorSharp.Server.Host -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b.json
```

On NVIDIA use `--config config/qwen4-35b-a3b-cuda.json`. Its source build needs
CUDA enabled. For DFlash2 add
`--config config/local/qwen4-35b-a3b-cuda-dflash2.json` after the preset.
The text overlay skips the vision projector and starts with a 512-token KV
allocation. Continuous batching admits requests within the scheduler's token
budget and available device memory. The scheduler defaults to a limit of 16
active sequences. Set `TS_SCHED_MAX_RUNNING_SEQS` to change the limit.
To combine DFlash2 with vision, use the base preset and pass `--draft-model`
for the companion. With the causal Qwen4
companion on one GGML CUDA GPU up to 24 GiB, the projector uploads its weights
when it encodes media and releases idle device copies afterward. The runtime
also reclaims reusable graph memory under pressure. The RTX PRO 4000 Blackwell
passed a request with 16,407 input tokens followed by two active requests at
once with the vision projector and DFlash2 both available.

The causal DFlash2 runtime compares drafting and anchor-only decode for each
eligible concurrent batch size. The verify budget is six rows for all requests
together, so three or more simultaneous Qwen4 decode streams can each verify one
draft token per step. On a Mac with an M5-class GPU and the experts in GPU
memory it is 64 rows: up to four streams verify up to 16 rows each, eight
streams 8 and sixteen 4, and the measured step costs choose the width within
that. The cost governor can temporarily pause drafting for a batch size when its
measurements favor anchor-only decode.

On Metal, the selected-cell attention used in long prompts keeps each concurrent
request's output live until the batched attention graph consumes it. Ordinary
decoding, MTP, and DFlash2 all use this prompt path.

For a manual download, replace `--config` with `--model` pointing
at the first shard, the desired `--backend`, and the matching `--mmproj` for
media. The CLI accepts `--image`; the HTTP APIs accept image content parts and
`video_url` sampled into frames. This model has no audio input or image/video
generation path.

Three single-row decode layouts are on by default on `ggml_cuda` with one GPU.
Set any of them to `0` to turn it off. No other backend and no other model
family changes. On Unsloth's UD GGUFs only the first one applies.

- `TS_Q4E_CUDA_PACKED_HC_DECODE` keeps adjacent Q8_0 hyper-connection down and
  injection rows in the same weight binding and reads them with one product in
  single-row decode. Unsloth's UD GGUFs store each pair together: UD-Q4_K_M binds
  80 pairs.
- `TS_Q4E_CUDA_PACKED_GDN_DECODE` combines the adjacent Gated DeltaNet Q5_K
  QKV/gate rows and Q8_0 beta/alpha rows into two products. It applies only where
  a file stores each pair in that order. The UD GGUFs order their tensors
  alphabetically, so it binds none of them.
- `TS_Q4E_CUDA_GDN_Q5_MATVEC` lets those two packed products share one Q8_1
  activation. The kernel serves SM120 (Blackwell) only; elsewhere the two
  products run as before.

Both packing options keep the original quantized bytes. Other step shapes
compute the separate products from the same weight binding. With UD-Q4_K_M and
every expert resident, the hyper-connection packing raised decode from
134.2–134.8 to 138.5–138.6 tok/s on an RTX 4090 (SM89) and from 97.1–98.3 to
98.7 on an RTX A5000 (SM86). Prefill, a 14,475-token prompt, four requests at
once and the greedy text of six 512-token answers were unchanged. Blackwell was
not re-measured with these defaults.

`TS_Q4E_CUDA_GDN_C1_BATCH=1` runs a lone request's Gated DeltaNet decode
convolutions and scans as one dispatch each, as several requests' steps already
do. It stays opt-in. On the RTX 4090 it added 5% decode (140.9–142.1 tok/s
alone, 145.1–145.6 with the packing), but with it on a 14,475-token prompt
prefilled 13% slower, and steps beside four requests at once were refused
compute memory on the 24 GB card. Each happened in 5 of 6 launches with it on
and in none without. On the RTX A5000 it raised decode to 104.7–105.1 with the
packing, with no refusal in the two launches that ran four requests at once. With
`TS_GGML_ROW_INVARIANT_DECODE=1` a decode row keeps the verify windows' kernels,
and the option has no effect.

`TS_GGML_CUDA_SHARED_EXPERT_OVERLAP=1` runs the Q8_0 shared expert alongside
routed expert work in single-row decode with resident experts on one GPU. It
and the options below stay opt-in: they were measured on a Blackwell CUDA
configuration, and several of their kernels serve SM120 only.

`TS_Q4E_CUDA_THIN_Q6_HC_UP=1` lets the GGML CUDA executor process two output
rows per warp in each qualifying single-row Q6_K hyper-connection up projection
on SM120. It uses the original Q8_1 activation quantization and Q6_K dot product.
`TS_Q4E_CUDA_THIN_Q6_HC_UP_BATCHED=1` selects the two- or four-row kernels
that reuse the same Q6_K weights across the decode rows.
`TS_GGML_CUDA_FUSED_Q4_EXPERT_DOWN=1` lets the executor fuse a resident Q4_K
routed-expert down projection with its ordered reduction on SM120 for one or two
decode rows. It preserves the original MMVQ quantization and expert sum order.

`TS_Q4E_CUDA_SHARE_GDN_ACTIVATION=1` lets a compatible packed Q5_K QKV/gate
projection and packed Q8_0 beta/alpha projection share one Q8_1 activation
without the specialized Q5_K matvec that `TS_Q4E_CUDA_GDN_Q5_MATVEC` (on by
default) adds. It requires packed recurrent projections and one decode row on
SM120. The shared activation is an independent option for measuring this
projection shape.
`TS_GGML_CUDA_CAPTURE_BATCHED_DECODE=1` requests whole-forward capture for
eligible one-token-per-request CUDA batches. Capture uses the warmed plan's
actual KV and recurrent-state bindings. It is independent of the decode overlay.

With UD-IQ4_XS on an RTX PRO 4000 Blackwell, switching the shared-expert and
hyper-connection options on and off
in both orders increased single-stream decode by 5.4–5.7% at 87 input tokens
and 4.9% at 4,119. The fixed output prefixes matched in all 12 pairs. The
[ordinary decode overlay](../../config/local/qwen4-35b-a3b-cuda-plain-decode.json)
enables the shared-expert overlap, the C1 batch and shape-specific kernels for
GGUF inference; the packed projections it used to set are now the default. The earlier single-row kernels and packing changes raised
decode from 105.9 to 116.3 tok/s at 4K input and from 102.3 to 110.4 tok/s at
64K input in paired F16 KV runs with 512 output tokens. Each pair produced
identical output bytes.
With 4K input and 128 output tokens, adding the C1/C2 routed-expert kernel and
the batch-specific Q6_K kernels raised C2 decode from 88.9 to 93.4 tok/s per
stream. The median four-request decode step fell from 15.5 to 14.9 ms.

Those figures are from builds before 2026-12-24. Since then the preset itself
decodes faster, and the ordinary decode overlay alone makes a single request
slightly slower. Together with the C1 overlay below it still helps. Measured on
2026-12-24 on an RTX PRO 4000 Blackwell with UD-IQ4_XS: short prompts, 384 greedy
output tokens, median of three runs, the same texts in every row.

| Decode, tok/s | Prose | Code |
|---|---|---|
| Preset | 134.5 | 134.2 |
| Preset + ordinary decode overlay | 132.1 | 132.5 |
| Preset + ordinary decode overlay + C1 overlay | 140.4 | 142.8 |

The build was made with CUDA 13.2, where ggml's kernels start while the one before
them finishes and the overlays' own kernels do not. The overlays were not measured
again with longer prompts, with several requests at once, or in a build that has
[this launch mode off](../../eng/validation/README-qwen-native-scales.md#programmatic-dependent-launch-pdl).
Which of their options still pay one by one is an open follow-up.

```bash
dotnet run --project TensorSharp.Server.Host -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b-cuda.json \
  --config config/local/qwen4-35b-a3b-cuda-plain-decode.json --no-spec --mmproj none
```

#### Single-stream GGUF CUDA decode

For greedy decoding on a single SM120 GPU, add the
[C1 overlay](../../config/local/qwen4-35b-a3b-cuda-plain-c1.json) after the
ordinary decode overlay. It fuses the shared-expert projection, sigmoid, scale,
and addition for eligible single-token rows. It also enables exact Q6_K output
screening with about 217 MiB of additional GPU weight memory. Scores that could
win are evaluated with the original Q6_K arithmetic and the usual lowest-token-ID
tie rule. With CCCL 3.2.0 and 1,025–4,096 pooled QSA keys, one kernel ranks the
scores with ggml's stable CUB ordering and compacts the selected cache rows.
Send a temperature of zero with each request.

```bash
TS_SCHED_MAX_RUNNING_SEQS=1 dotnet run --project TensorSharp.Server.Host -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b-cuda.json \
  --config config/local/qwen4-35b-a3b-cuda-plain-decode.json \
  --config config/local/qwen4-35b-a3b-cuda-plain-c1.json \
  --no-spec --mmproj none --sampling-precedence request
```

On an RTX PRO 4000 Blackwell with UD-IQ4_XS and F16 KV, two sweeps over three
10,047–10,048-token prompts ran with speculation and prefix caching disabled.
Median decode for 64 and 256 output tokens reached 154.13 and 155.09 tok/s,
up from 151.96 and 153.61 on the earlier tuned TensorSharp build. Strata 0.2.28
measured 152.39 and 150.80 tok/s in the same conditions. TensorSharp median
TTFT was 2.04 s for either length, and Strata took 2.89 s. All 14 TensorSharp
pairs, including two held-out prompts that ended naturally, matched byte for
byte and preserved every correct answer. Both TensorSharp builds peaked at
21,460 MiB of sampled VRAM. These runs predate the faster preset of 2026-12-24 and
were not repeated.

The CUDA DFlash2 preset can also use opt-in execution changes.
`TS_Q4E_CUDA_RESERVE_VERIFY_WINDOW=1` reserves the preferred short recurrent
window when verification first allocates its state buffers. When the first
five-row window arrives, the verifier keeps the existing buffers and previously
recorded graph widths. The measured benefit was in 64K single-stream decode with
`TS_SPEC_ADAPTIVE=0` used to hold the verification schedule fixed. Under
adaptive scheduling, shorter step times can change when the governor parks
speculation and therefore change the sequence of decode and verify kernels.
`TS_Q4E_CUDA_PACKED_HC_VERIFY=1` combines the adjacent Q8_0 hyper-connection
down and injection projections in two-sequence verify steps with four to eight
rows in total.

`TS_Q4E_DFLASH_SUFFIX_DRAFT=1` can replace a DFlash2 proposal with eight tokens
from an exact 16-token suffix match in the same request. It is off by
default and applies to single-stream greedy text on a single GGML CUDA or Metal
device. A complete
match uses a nine-row target verify. Other steps use the configured DFlash2
draft limit. On CUDA, `TS_Q4E_CUDA_REPLAY_VERIFY_PREFIX=1` can reduce GPU memory when
using the wider window by replaying the accepted recurrent prefix during commit.

`TS_PACKED_PROMPT_EMBEDDING=1` stages the selected token embedding rows
in their stored format for eligible single-device GGML prompt chunks. The
decoder graph expands them to F32 on the device. For the tested CUDA Q5_K and
Metal IQ4_NL embeddings, this uses the original weights and avoids an extra
device copy of the full embedding table.

TensorAgent offers **Qwen4 35B-A3B** from the 48 GB memory tier, using the Mac
preset's pinned files, optional image projector and optional DFlash2 companion.
For an already installed model, download the draft from the Models list and
load it there. The app uses DFlash2 when the companion attaches and speculative
decoding is enabled. It can use n-gram drafting without the companion. Like the Mac preset,
the app keeps the cache at F16 (whatever its KV cache setting says) and leaves the draft
limit to the engine. A draft model that an earlier version of the app installed keeps
working, and the Models list offers the newer one. See the
[app guide](../../TensorAgent/README.md).

For concurrent text serving on a 48 GB Apple Silicon Mac, add
`--config config/local/qwen4-35b-a3b-metal-concurrency.json --no-spec` after the model preset.
This measured profile uses F16 KV, a 16K per-request context limit, up to 16 running sequences and a shared 16K
token pool. It fits the tested 16-request batch of 534-token prompts without a second admission wave.
Long-context capacity uses a separate configuration. TensorAgent receives the shared Metal execution improvements
through its existing backend; its memory and cache preferences remain independent of this server profile.

The architecture registers `cpu`, `cuda`, `ggml_cpu`, `ggml_metal`, `ggml_cuda`
and `ggml_vulkan`; `mlx` is refused. Recorded Qwen4 model validation below
covers GGML Metal, GGML CUDA and Direct CUDA, rather than every registered backend.

### GPUs smaller than the model

When the routed experts do not fit on the GPU (UD-Q4_K_M with a 262K context
on a 16 GB card, for example), some of them run at host seams. The first launch
and later launches place them differently:

- **First launch.** With no routing profile for the model yet, whole layers keep
  their experts on the GPU, as many as fit, and the other layers' routed experts
  run on the host. A prompt step streams each host layer's routed experts to the
  GPU. The run records how often each expert is routed, in
  `~/.cache/tensorsharp/moe-routing` (`TENSORSHARP_MOE_PROFILE_DIR`).
- **Later launches.** Once the profile covers the model, every layer keeps its
  most-routed experts in GPU slots (the tiered plan), and at decode the host
  computes the rest. In a prompt step the GPU computes the routes outside the
  slots too. For each layer and step, `ggml_cuda` sends them through the
  whole-stack stream (the routed experts copied from page-locked host memory)
  or the prompt conveyor (each needed expert read from the file into pinned
  staging, then copied), by the rates it measures. The stream must also fit in
  GPU memory beside the slots at that moment; otherwise the conveyor takes the
  step. `TS_HOST_MOE_PROMPT_COLD=device` keeps the conveyor, and
  `TS_HOST_MOE_PROMPT_COLD=0` takes prompt steps off the slots (see the
  [environment variable matrix](../env_var_feature_matrix.md)).
- **Locking at load.** A later launch page-locks the tiered layers' expert
  stacks while it loads, before it serves, so the first request streams at full
  speed. It locks only the layers whose stream fits the room the serving
  allocations will leave: the device's free memory at load less a 3 GiB reserve
  for the step graphs and the KV cache's growth, the same reserve the placement
  plan keeps. It also stops at the host pinning budget (60% of the memory limit;
  `TS_HOST_MOE_PIN_MAX_MB`). The other layers' prompt steps take the conveyor
  unless a step finds room to stream. On the tested driver, which copies the
  locked pages of a read-only file mapping (about 0.5 s per GiB), locking took
  7.5–8.5 s for this model's 18.8 GiB of stacks (40 of 40 layers), so the server
  was ready 7–8 s later. With UD-Q4_K_XL and the 24 GB tiered plan on an A40,
  it locked 19.9 GiB in 8.8–9.0 s, and the server was ready in 22–23 s instead
  of 12–13 s. `TS_HOST_MOE_PROMPT_COLD=device` turns the choice and the locking
  off.

Measured on an RTX A5000 with 15,400 MiB left free (a 16 GB card, emulated by
holding the rest of its memory), `ggml_cuda`, UD-Q4_K_M, 262,144-token context,
`--cpu-moe-threads 7` on 8 CPUs, `--no-skills --no-multi-agent`. Each request
was a 1,885-token prompt with 512 output tokens at temperature 0. "Ready" is
the time from start to listening. The first request was the first after the
launch. Prefill and decode cover the three requests after it on each of four
launches (two for the whole-layer plan):

| Launch | Placement | Ready | First request TTFT | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|---|
| First | Whole layers | 11–12 s | 10.2–10.5 s | 1,311–1,346 | 41.5–42.4 |
| Later | Tiered, conveyor only (`TS_HOST_MOE_PROMPT_COLD=device`) | 11–13 s | 4.8–5.4 s | 478–534 | 51.9–54.0 |
| Later | Tiered, chosen per layer and step (default) | 19–20 s | 2.0–2.1 s | 1,238–1,328 | 53.2–54.9 |

The conveyor-only row was measured as the default before the choice existed
(main at 281aa0ed2). With the choice, the stream measured about 16 GB/s end to
end for a layer, from page-locked memory, and the conveyor about 5.4 GB/s:
22–28 ms against 62–87 ms for a layer's cold experts. Counted with
`TS_HOST_MOE_TIMING=1`, no layer locked at load found its stream without room at
run time. With the same profile and the full 24 GB, a later launch was ready in
20 s against 12 s; its first request took 2.1–2.2 s against 2.6–2.7 s, and it
prefilled 1,741–1,773 tok/s against 1,292–1,504 with the conveyor only. The
first launch's whole-layer plan locks each host layer's stacks during its first
request instead, which is why that request took about 10 s.

## Architecture and execution

The inspected main-model header contains:

| Component | Qwen4-35B-A3B |
|---|---|
| Decoder | 40 blocks, hidden width 2048 |
| Attention | 30 Gated DeltaNet blocks and 10 Qwen Sparse Attention blocks, every fourth block |
| QSA | 16 query heads, 2 KV heads, head width 256; indexer top-k 2048, compression ratio 4 |
| Experts | 256 routed, 8 selected per token, plus one shared expert; FFN width 512 |
| Hyper-connections | 4 residual streams, low rank 256 |
| PLE | Decoder block 1 (zero-based), n-gram size 3, 16 heads of width 128, convolution kernel 4 |
| Position encoding | RoPE base 10,000,000, 64 rotary dimensions, media sections `[11, 11, 10, 0]` |

The runtime reads these dimensions from GGUF rather than assuming Flash Next's
48 layers or 512 experts. Each decoder block mixes the hyper-connection streams,
runs GDN or gated QSA, applies its routed/shared experts and writes the results
back to the streams. PLE gathers n-gram rows from the mapped GGUF table and adds
its gated projection and convolution to the stream. QSA is dense through 2051
cached cells and selects complete blocks past that budget.

`TS_Q4E_PLE_COALESCE_PREFILL=1` enables an experimental host-side optimization for
prompts with repeated n-grams. For a prefill chunk with at least 1,024 PLE row
requests (64 tokens on this model), the runtime gathers each distinct row once
if at least one eighth of the requests repeat a row. It restores token and head
order before handing the input to the executor. This applies to GGUF and
Safetensors host gathers, including next-chunk prefetch. Decode and device-mapped
PLE lookups keep their existing paths. The option is off by default.

The shared runtime provides isolated request slots, continuous batching,
prefix reuse/checkpoints, host expert offload and accelerator tiers. It also
provides whole-layer placement (`--layer-split`) and per-rank tensor parallelism
(`--tp`, on `cuda` / `ggml_cuda`), including hybrid placement. Memory use and
speed depend on quantization, cache length, offload and hardware; Flash Next's
measurements do not establish Qwen4 performance. Implementation details are in
the [preview card](qwen38-flash-next.md#how-tensorsharp-runs-it),
[`Qwen4ExpArchitecture`](../../TensorSharp.Models/Models/Qwen4Exp/Qwen4ExpArchitecture.cs)
and [`Qwen4ExpRuntimeModel`](../../TensorSharp.Models/Models/Qwen4Exp/Runtime/Qwen4ExpRuntimeModel.cs).

Thinking and Qwen XML/JSON tool calls use the `qwen4exp` chat protocol, which
recognizes Qwen4's template separately from Flash Next's. It uses compact
`<think>` / `<think></think>` generation suffixes, renders tool results as
`role: "tool"` turns and preserves prior assistant reasoning as the template
specifies.

The template writes a scalar argument with Python's `str`, so the model writes
`<parameter=recursive>` `True` for a boolean. Arguments are typed by the tool's
declared schema: that call reaches the client as `"recursive": true`, and a
string parameter keeps text such as `2026` or `true` as a string
([rules](../../FEATURES.md#tool-calling--function-calling)).

On `/v1/chat/completions`, setting `tool_choice` to `"required"` or a named
function activates the [XML tool grammar](../../TensorSharp.Server/ProtocolAdapters/OpenAIChatAdapter.QwenXmlTools.cs).
It restricts calls to the client's declared functions from the first token with
thinking off, or after `</think>` with thinking on. Set `parallel_tool_calls: false`
to allow a single call. Required calls cannot be combined with `response_format`.
The adapter identifies Qwen4 by its template so Flash Next is unaffected.

With the default `auto`, on every route, a call the model opens is
[held to its close tag](../structured_output_grammar.md#calls-the-model-opens-itself).
Without that, Qwen4 ended some turns inside the call. A reply that never writes
`<tool_call>` is not held: no grammar starts, and llama.cpp's would not either.

Qwen4 sometimes writes a call in a form its template does not ask for:

```xml
<function_calls>
<invoke name="lookup_order">
<parameter name="order_id">ORD-162639</parameter>
</invoke>
</function_calls>
```

The parser reads this block as the call when it is complete and the request
declares every function it names. Values are typed by the schema as above. A
stream sends the call whole when the block closes, not its name first. Inside
reasoning, a Markdown code block or a code span, the block is text, and so is one
with a part missing or a tag with the function's name (`<lookup_order>`).

The API accepts `low`, `medium`, `high` and `xhigh` reasoning efforts. For
Qwen4, `medium` renders as `high`; `xhigh` remains a distinct level. An `off`
or `none` request asks for thinking off when no explicit thinking switch
supersedes it. Both the flat `reasoning_effort` field and
`chat_template_kwargs.reasoning_effort` are read (the flat field takes
precedence). With neither a switch nor an effort, TensorSharp's endpoints
start with thinking off, unlike the upstream template's thinking-on default.
The repository's [Qwen4 chat protocol tests](../../InferenceWeb.Tests/Qwen4ChatProtocolTests.cs)
compare the GGUF template with Hugging Face reference renders and check this
deliberate default difference.

### Speed on an M5-class Mac (`ggml_metal`)

On a Mac whose GPU has the Metal 4 tensor API (M5 and newer), with the F16
cache and the experts in GPU memory, nearly all of a step runs on kernels of
TensorSharp's own ([design](../design/unified-execution.md)). The shared
runtime places them, so other models take the ones that fit them.

- **Decode and verify steps of up to 16 rows.** An expert layer with its shared
  expert, a hyper-connection read or write, a delta-net layer, a layer's
  attention with its cell selection, and the drafter's attention, convolutions
  and candidate walk are one node each. A node serves every request of the step. A
  verify step of 8 rows takes 26 ms (35 before), one of 16 rows 34 ms (56), and one
  of four requests with 8 rows each 49 ms (149).
- **Between two steps.** The delta-net states move past the kept rows behind the
  next draft, the drafter scores
  [the part of the vocabulary the text is in](../speculative_decoding.md#the-part-of-the-vocabulary-a-block-is-drafted-from),
  and a step's n-gram rows are read while its first layer runs.
- **Prompt steps.** The routed experts run in tiles with the shared one beside
  them, the delta-net recurrence in blocks of 16 rows, the hyper-connection
  streams in blocks that stay in the GPU's cache, and the attention as described
  [below](#a-prompts-attention-on-ggml_metal). A sparse layer's choice of its
  cells is one node, and so is the n-gram layer. The hyper-connection streams go
  from one write to the next read as halves, and from 512 rows on the products
  with the file's dense Q8_0 matrices take their rows rounded to 8 bits, one
  scale for every 32 inputs; the routed experts keep F16 rows, and replies are
  never rounded. The step that ends a prompt runs
  its last layer's experts for the one row that the head reads, and the steps
  before it leave them out. A lone request's first tokens run ahead while the
  n-gram rows of the others are read from the file.
- **Requests that start together** compute the text they share once.

`TS_METAL_STEP_KERNELS` switches the parts
([switches](../env_var_feature_matrix.md)). A `q8_0` or `q4_0` cache keeps
ggml's attention kernels: decoding was 4–11% slower with `q8_0`.

`UD-Q4_K_XL` on the 48 GB M5 Pro, medians, temperature 0, thinking off, December 26 and 27, 2026. Each engine ran
alone. TensorSharp ran the [Metal preset](../../config/qwen4-35b-a3b.json) of each version, whose drafters
differ ([below](#speculative-decoding-and-validation-limits)); Splash ran in its exact mode with the same
GGUF file and incoai's drafter:

|  | `0e0c7deee` | This version | Splash 1.9.1 |
| --- | ---: | ---: | ---: |
| Prompts of 0.5K / 2K / 8K tokens (tok/s) | 1,472 / 1,913 / 2,014 | 2,626 / 3,265 / 3,331 | 2,805 / 3,378 / 3,453 |
| First token of a short prompt: code / prose / Chinese (ms) | 141 / 134 / 165 | 85 / 71 / 65 | 63 / 61 / 54 |
| Decode: code / prose / Chinese (tok/s) | 96 / 67 / 61 | 152 / 95 / 85 | 180 / 111 / 100 |
| Decode: an edit that repeats its input (tok/s) | 189 | 345 | 293 |
| Decode behind an 8K document (tok/s) | 74 | 117 | 152 |
| 4 / 8 / 16 requests at once, all together (tok/s) | 133 / 199 / 239 | 181 / 263 / 364 | 212 / 301 / 424 |
| Four 16K prompts at once: median first token (s) | 37.6 | 12.9 | 12.5 |
| 16 mixed requests at once: median time of one (s) | 20.2 | 5.11 | 5.03 |
| 31 agent tasks: median time of one (s) | 7.64 | 3.01 | 3.04 |

Seconds to the first token of one prompt of new English prose, December 27, 2026, one run of each:

| Prompt tokens | `0e0c7deee` | This version | Splash 1.9.1 |
| ---: | ---: | ---: | ---: |
| 3,952 | 2.91 | 1.27 | 1.23 |
| 14,119 | 7.51 | 4.24 | 4.14 |
| 29,534 | 15.6 | 8.87 | 8.88 |
| 67,751 | 40.4 | 20.9 | 21.1 |
| 121,004 | 81.7 | 39.0 | 39.4 |

What the prompt steps gained since, one request, December 30, 2026 (tok/s):

| Prompt tokens | The version above | `--prompt-products f16` | Default (`int8`) |
| ---: | ---: | ---: | ---: |
| 1,820 | 2,598 | 2,737 | 2,913 |
| 7,575 | 3,151 | 3,362 | 3,655 |
| 28,455 | 3,198 | 3,411 | 3,737 |

Rounding the dense products' rows costs nothing that shows: over 55,296 tokens of real text behind prompts of 2,303 tokens the
perplexity is 4.783 with `int8`, 4.783 with `f16` and 4.780 computed 8 rows at a time, and the same token is the likeliest one
at 96.1% and 96.8% of the positions. Of 60 questions about documents of 8,000 tokens and in conversations of up to 25,000, 51 were
answered right with `int8` and 50 with `f16`.

These kernels also follow the file's weights more closely: ggml-metal's matrix kernels decode its Q4_K experts
0.30% off (rms), TensorSharp's 0.02%. Greedy replies can therefore take another wording than those of earlier
builds. Of 99 tasks (50 of them from GSM8K) 96 were solved one at a time and 94 with four at once (`0e0c7deee`:
95 and 95, Splash: 94 and 95), and the perplexity over 73,728 tokens of real text is 6.164 (6.166 before).

### A prompt's attention on `ggml_metal`

On a Mac whose GPU has the Metal 4 tensor API (M5 and newer), with the F16
cache, a prompt's rows attend on a node of TensorSharp's own (`tsg_prompt_attn`).
It takes a QSA layer over all of its cells and over the ones that the layer
chose, at any window. Thirty-two rows of (token, query head) share a threadgroup
and the cells that any of them sees, so a key or a value is read once for all of
them; a cell that a row does not see has no weight in it. Neighbouring tokens
choose much the same blocks: four of them chose 1.1 to 1.7 times one token's
cells between them in an 11,000-token prompt. The node makes its lists from the
selection itself, and the selected mask is never written out.

Time to the first token of `UD-Q4_K_XL` with the
[Metal preset](../../config/qwen4-35b-a3b.json) on the 48 GB M5 Pro, one request
at a time, the attention's change alone:

| Prompt tokens | ggml's flash attention, or the kernel before | This node |
| ---: | ---: | ---: |
| 2,489 | 878 ms | 847 ms |
| 4,281 | 1,553 ms | 1,456 ms |
| 6,743 | 2,405 ms | 2,147 ms |
| 11,375 | 4,301 ms | 3,649 ms |

It keeps the softmax weights as halves, so a row is within about 1e-3 of the
exact one's typical size (5e-3 in a test with very sharp scores). Over 73,728 scored tokens of English and Chinese
documents and of code, in windows of 4K and 12K, perplexity was 6.1620 with it
and 6.1661 without; ggml's kernels alone gave 6.1655. The other models of the
shared runtime take it for their causal and sliding masks too: on the same Mac
their prompts became 0–5% faster. A `q8_0` or `q4_0` cache keeps ggml's flash
attention, and so does `TS_METAL_STEP_KERNELS` without its part `128`.

## Speculative decoding and validation limits

The Unsloth target contains an embedded NextN MTP draft block. When loading the
target directly, select it with `--spec --spec-type draft-head`. Use
`--spec --spec-type block --draft-model /path/to/Qwen4-35B-A3B-DFlash2-Q8_0.gguf` for the
[DFlash2 companion](https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF/tree/7be07e1b0043b6de7365249638ff8444041f6c9c)
that the presets use. Pass `--no-spec` to disable speculative decoding and skip
the preset's draft download. The DFlash2
graph uses causal attention within the block and reads the prepared mixer
inputs at zero-based target layers 20, 24, 28, 32 and 36. The shared
runtime verifies the draft tokens against the target. The companion proposes up
to seven tokens a step, and the runtime chooses each step's length from
[costs that it measures once](../speculative_decoding.md#windows-and-drafts-from-measured-cost)
on the machine. Use `--spec-draft N` to set the proposal limit for a workload.
`--spec-pmin` turns that choice off: the drafter then proposes up to four tokens
behind the given confidence threshold.

The companion is [incoai's drafter](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2),
trained on from [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
with long contexts. The presets used
[RadixArk's](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) until
December 25, 2026, and its file still loads. On an M5 Pro (`ggml_metal`, UD-Q4_K_XL),
218 recorded turns of agent conversations were replayed with equal contexts: a
verify step made 5.62 tokens with the new drafter and 5.12 with the old one, and
decoding ran at 216 and 202 tokens a second. On short prompts the two were
equally fast.
Files that llama.cpp's converter writes for these drafters say which state of a
layer the drafter reads (`dflash.target_feature_tap`). TensorSharp reads the key,
and refuses a drafter whose state the target does not give.

Single-device loading skips the target's embedded MTP block when this companion
is selected. With `ggml_cuda` on one GPU of at most 24 GiB, the default
single-request prefill step is capped at 2,048 tokens with this drafter.

For exact greedy comparisons on single-device Qwen4-35B-A3B `ggml_cuda`, use
`TS_QWEN4_CUDA_GREEDY_PARITY=1` for ordinary decoding, MTP, and DFlash2. Start
each run with the same cache dtype and pass `--no-prefix-cache` for fresh-prompt
comparisons. Each request uses isolated prefill chunks of up to 1,024 tokens
and the target evaluates one row at a time. Drafts still use the selected
drafter and each accepted draft matches the target's one-row greedy choice.
This trades away multi-row target verification and batched target decoding.
The default fast paths can choose different greedy tokens as prefill chunk
boundaries and verify widths change.

**Opt in to embedded MTP with `--spec`.** Loading the Unsloth target directly or
using the CUDA base preset defaults to plain decoding. The Metal and agent
presets enable an external DFlash2 drafter when available. Add `--spec` for single-stream
decoding at low temperature when the GPU has room for the head. On an RTX A5000
with 24 GB, `ggml_cuda`, the Unsloth `UD-Q4_K_M` package (revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`) ran with every routed expert resident,
the default context and `--no-skills --no-multi-agent`. Each request had a
1,885-token prompt, 512 output tokens and temperature 0; each launch took the
median of three runs, over two launches.

| | decode tok/s | prefill tok/s |
| --- | --- | --- |
| `--spec` | 111.1 (108.9–114.3) and 112.5 (110.0–115.3) | 3,259–3,370 |
| without | 96.6–97.4 | 3,105–3,351 |

That is about +15% decode; prefill did not change beyond run-to-run noise.
Sampled requests at temperature 1.0 accept fewer drafts, so the gain there is
expected to be smaller; it was not measured.

The head is the package's block 40. In `UD-Q4_K_M` its tensors total about
0.59 GB (0.55 GB of them routed experts), and the head also keeps its own KV
cells and verify buffers while it runs. Its total device footprint was not
measured separately. The separately published `mtp-Qwen4-35B-A3B-Q8_0.gguf`
sidecar is a different, larger file (2.0 GB). These measurements cover one GPU
model and one quantization; they are not a default change.

With the DFlash2 companion, paired greedy text tests matched the plain-decoding
grades on both the M5 Pro (79 of 80 cases passed in each lane) and the RTX PRO
4000 Blackwell (80 of 80).

Earlier full-model checks on December 4, 2026 used plain decoding or embedded MTP:

- [Metal UD-Q4_K_XL](../../config/qwen4-35b-a3b.json), M5 Pro with 48 GB: text and MTP measurements with 512-, 4K- and 16K-token prompts; the projector answered three of four image questions correctly.
- [GGML CUDA UD-IQ4_XS](../../config/qwen4-35b-a3b-cuda.json), RTX A5000 with 24 GB: text, concurrent serving and single-stream MTP measurements; GSM8K scored 49 of the first 50 test questions.
- [TensorAgent catalog entry](../../TensorAgent/src/TensorAgent.Core/Catalog/ModelCatalog.Qwen4.cs): seven chat scenarios passed in the Debug Mac app on an M5 Pro, using the `q4_0` cache the app had then and the projector. This does not establish Windows or physical-iOS coverage.

The [validation harness](../../eng/validation/qwen4/README.md) provides repeatable
throughput, quality, multi-turn cache and tool-loop probes. The recorded checks
have specific quants, devices, prompt lengths and recipes; image accuracy is
not perfect, and they do not qualify every backend, multi-GPU/offload setup,
video input or the declared 1M context. Flash Next measurements and synthetic
runtime tests are separate evidence.

The subsequent shared-executor validation used Qwen4-35B-A3B at 64K, 128K
and 256K input tokens, with separate C1/C4/C8/C16 serving measurements:

- On a 32 GB RTX PRO 4500 Blackwell, `ggml_cuda` and Direct `cuda` used the
  same RadixArk NVFP4 Safetensors as vLLM and SGLang. The llama.cpp comparison
  used UD-IQ4_XS GGUF, so its different weight quantization limits quality comparisons.
- On the 48 GB M5 Pro, TensorSharp `ggml_metal` and llama.cpp used the same
  Qwen4 UD-Q4_K_XL GGUF and F16 KV. The initial TensorSharp 256K run exhausted
  Metal memory with a full-window idle primary cache. The current
  [256K capacity overlay](../../config/local/qwen4-35b-a3b-metal-256k.json)
  starts that cache at 512 tokens, uses 1,024-token prefill chunks and a 1 GB
  unwired host expert cache, and limits output to 128 tokens. Each request still
  reserves its prompt and output capacity within the unchanged 262,400-token
  window. This configuration completed both performance and long retrieval.
  The separate concurrent profile above was measured with 534 input tokens.
- MLX changes were checked with 28 native executor tests and real Qwen4 diagnostics
  through the shared runtime. The latest 64K/128K/256K internal runs completed
  128 output tokens and recovered all three retrieval codes at each length.
  The 64K retrieval still failed the strict three-line format check. These runs
  do not cover HTTP serving quality or concurrency. The public Qwen4 MLX loader
  remains disabled; this is not a supported MLX serving recipe.

These checks do not establish general quality equivalence or performance parity
with SGLang. Generated reports, traces and per-case outcomes stay in ignored
`docs/validation/`; the reusable comparison renderer lives in `eng/validation/qwen4/`.
Native validation used unchanged upstream ggml revision
`bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4`. Device/model cases that were unavailable
or skipped are not counted as passing.
