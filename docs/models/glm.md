# GLM-5.x (`glm-dsa`, `glm5next` / `glm5-next`)

> **Multi-GPU selection:** use `--layer-split N` for whole-layer placement or a supported `--tp N` tensor-parallel mode. With neither mode configured, the default is one device. GLM-5.3-Flash (`glm5next`) also runs the two together (`--tp T --layer-split P`) on the shared decoder runtime, and both modes across nodes on `ggml_cuda`: add `--tp-node-id` and `--tp-peers`, with N GPUs per node (multi-node loads run on the shared decoder runtime too since 2026-12-17; see [Across nodes](#across-nodes)). Older `glm-dsa` variants retain local execution. See the [multi-node guide](../multi-node-inference.md). Historical local measurements below do not qualify distributed performance.

[← back to model index](README.md) | [中文](glm_zh-cn.md)

GLM-5.2 is a 744B-parameter MoE (256 routed experts, top-8, plus one shared
expert) built on **DeepSeek Sparse Attention**: Multi-head Latent Attention with
weight absorption, and a "lightning indexer" that decides which cached tokens
each query may attend to. Advertised context: 1M tokens. The GGUF architecture
id is `glm-dsa` (the loader also accepts `glm_dsa`). **GLM-5.3** is the same block shape under a newer release and
shares this whole page - see [its section below](#glm-53-glm-dsa). **GLM-5.3-Flash**
(`glm5next`) runs only on the shared decoder runtime, on every backend and placement; its
previous engine (Flash code inside the `glm-dsa` implementations this page describes, plus a
direct-CUDA engine) was deleted in stage S11 on 2026-12-17 - see
[its section below](#glm-53-flash-glm5next).
The newer `glm5-next` GGUF architecture spelling is accepted and uses the same
GLM-5.3-Flash chat protocol; metadata is read using the file's actual prefix.

## The block

| Piece | Shape (GLM-5.2) | Notes |
|---|---|---|
| Attention | MLA, 64 query heads, 1 key head | `q_lora_rank` 2048, `kv_lora_rank` 512, `n_embd_head_k/v_mla` 256, `n_rot` 64 |
| KV cache | **one 576-wide row per token per layer** | `kv_lora_rank + n_rot`; the per-head K/V decompression is folded into the query (`attn_k_b`) and the output (`attn_v_b`) |
| DSA indexer | 32 heads x 128, top-k 2048 | scores every cached token; only the top-k survive into the attention mask |
| Indexer layers | 21 of 78 | layers 0,1,2 then every 4th from 6; the layers in between reuse the last full layer's selection |
| MoE | 256 experts, top-8, `n_ff_exp` 2048 | sigmoid gating, a routing bias for SELECTION only, weight renormalisation, x2.5 routed scale |
| Dense layers | first 3 | plain SwiGLU with `feed_forward_length` 12288 |
| NextN / MTP | 1 trailing block | `block_count` includes it; the trunk graph runs `block_count - nextn_predict_layers` layers. Drives [speculative decoding](#nextn--mtp-speculative-decoding) under `--spec`; unloaded otherwise |
| RoPE | NORM, base 8e6, no YaRN | applied to the 64-wide rope slice of Q and to the single K rope tail |

Attention softmax scale is `1/sqrt(n_embd_head_k_mla)` = 1/16 — the *decompressed*
head size, not the 576-wide cache row.

## How TensorSharp runs it

GLM-5.2 and GLM-5.3 (`glm-dsa`) run on two implementations, both reproducing
llama.cpp's `src/models/glm-dsa.cpp`:

- **GGML backends (`--backend ggml_cuda` / `ggml_vulkan` / `ggml_cpu` / `ggml_metal`)**
  run the **native whole-model executor**
  (`TensorSharp.GGML.Native/ggml_ops_glm_dsa.cpp`). It loads the split GGUF
  itself and, on CUDA or Vulkan, accepts `--layer-split N` to place whole
  layers across N local GPUs (226 GiB does not fit one card). With neither
  parallel mode configured, it uses one device. It owns the MLA and indexer
  caches on-device and submits ONE
  ggml graph per ubatch through `ggml_backend_sched`, with a shape-keyed LRU
  graph cache so steady-state decode replays one allocated (and, on CUDA,
  captured) graph.
- **`--backend cpu` (100% managed) and `--backend cuda`** run the per-op path in
  `TensorSharp.Models/Models/GlmDsa/*`, built on the shared `Ops` /
  `ManagedQuantizedOps` / `CudaQuantizedOps` stack. This is also the reference
  implementation the native executor is checked against; `TS_GLM_NATIVE=0`
  selects it on a GGML backend for an A/B.

Until 2026-12-15 GLM-5.3-Flash (`glm5next`) ran on these two implementations
as well, plus a direct-CUDA engine on `--backend cuda` (kept there until stage S6c). It now runs on the shared
decoder runtime on every backend and placement, `--backend cpu`, `ggml_vulkan` and
multi-node `ggml_cuda` included (see [GLM-5.3-Flash](#glm-53-flash-glm5next)). Stage S11
(2026-12-17) deleted the Flash code of both implementations and the direct-CUDA engine:
`GlmDsaModel` and the native executor serve `glm-dsa` only, and both refuse a `glm5next`
file. The rest of this section, through [Environment knobs](#environment-knobs), describes the
`glm-dsa` engines, apart from the GLM-5.3-Flash record below.

### GLM-5.3-Flash on `--backend cpu`

> History. This subsection records how GLM-5.3-Flash first ran on the previous
> engine's managed per-op path (2026-09). Stage S11 deleted that path's Flash code,
> the NoPE MLA branch and the scoped layout check below included: `GlmDsaModel`
> now refuses a `glm5next` file, and a `glm-dsa` file whose
> `rope.dimension_count` is 0. `--backend cpu` runs the shared runtime family for
> GLM-5.3-Flash (see [GLM-5.3-Flash](#glm-53-flash-glm5next)), which, unlike this
> path, pools the indexer past the sparse budget as every other backend does. The
> loader fixes below (the `IQ2_XS` / `IQ4_XS` support and the file-backed quantized
> weights) are backend-wide and still apply.

Getting `glm5next` onto the pure-C# backend took four fixes, all of which were
silent or fatal rather than merely slow:

- **NoPE MLA.** GLM-5.3-Flash sets `rope.dimension_count = 0`: there is no rope
  half anywhere (plain GLM-5.3 keeps RoPE NORM at base 8e6 with `n_rot` 64),
  `n_nope == n_embd_head_k`, and the compressed latent IS the whole cache row.
  The GLM-5.2 path splits every head into a NoPE and a RoPE part, so it narrowed
  a zero-width slice and threw. `GlmDsaModel.Attention` then mirrored the
  `hp.n_rot == 0` branches of the native executor: no pe half on the query or
  the key, no `_kPeCache` row, no rope on either the attention or the DSA
  indexer, and the score was the absorbed term alone.
- **The MLA-absorbed layout check** demanded `attn_k_b` / `attn_v_b` on every
  trunk layer. `glm5next` is KDA-recurrent on most of its trunk and carries them
  on only 12 of 45 layers, starting at layer 3, so a valid checkpoint was
  rejected at layer 0. The requirement was scoped to the full-attention
  layers.
- **`IQ2_XS` and `IQ4_XS` had no managed support**, so the loader expanded them
  to F32 -- 765 GB for this model. Loading never finished; it just grew. Both now
  have managed dequantizers (checked against ggml's own) and direct
  `x Q8_K` dot kernels.
- **`BackendType.Cpu` was the only backend missing from
  `CanUseFileMappedQuantizedWeights`**, so it alone copied every quantized tensor
  into fresh anonymous memory.

Load now reports `Quantized: 103255 MB (103255 MB file-backed), F32: 983 MB` and
finishes in ~48 s, most of it the page-cache prefault.

**Performance.** Measured on the 122-CPU box, 22-token prompt, 16 tokens out:

| | prefill | decode |
|---|---|---|
| `cpu`, scalar i-quant dots | 0.9 | 0.4 |
| `cpu`, AVX2 i-quant dots | **3.1** | **1.6** |
| `ggml_cpu`, same file and box | 17.7 | 3.9 |

Roughly 89% of the time is the MoE expert path -- 8 experts x 3 matrices x 45
layers of small matmuls per token -- and it sits outside the `Linear` timing
bucket, so the built-in breakdown makes it look like "Other". The direct
`IQ2_XS` / `IQ3_XXS` dots removed the F32 expansion; vectorizing them
(`VecDotIq2XsQ8KAvx2`, `VecDotIq3XxsQ8KAvx2`, one ib32 per 256-bit lane, signs
applied to the ACTIVATION with VPSIGNB) is what closed most of the remaining gap.
It stayed ~5.7x off `ggml_cpu` on prefill and ~2.4x on decode.

**Quality: close, and the token difference is a near-tie rather than a defect.**
Comparing the PREFILL logits directly (`TS_DUMP_LOGITS`, which never dumps the
warmup forwards -- comparing those instead measures two executors on a throwaway
token and is meaningless; measured when it held the first non-warmup forward, it
now holds the logits that choose the first generated token, the last prompt row):

- cosine **0.9567** over the 154880-wide vocabulary;
- native argmax `1986` at 18.71 with `16360` at 18.60 -- 0.11 apart;
- the managed path ranks them the other way and puts native's pick at **rank 2**.

That is why the greedy text differs (`Simple arithmetic question, user wants a
brief answer.</think>2+2 = ` against `This is a simple arithmetic question. The
user wants a brief answer. 2`) while the reasoning is the same. At 2 bits the
per-op and fused executors pick different experts from small numerical
differences, the same effect that makes batched fused decode differ from serial
decode (see [Serving concurrent requests](#serving-concurrent-requests)).
A cosine of 0.96 is consistent with that but does not prove it: it is lower than
the ~0.999 a higher-precision checkpoint would be expected to give, and no
higher-precision GLM-5.3-Flash GGUF was available to use as a control. The
managed path was a reference implementation to A/B against, not bit-parity.

Split GGUFs are handled by `GgufFile` itself (`split.count` / `-00001-of-000NN`),
so every model in the repo can now be stored across several files.

### Tensor parallelism

**Use `--layer-split N` for whole-layer placement across N local GPUs.**
The loader measures device VRAM and assigns layers to balance their memory
footprints. With no placement setting the default is one device. If the
selected devices cannot hold the model, loading
is refused with the `--n-cpu-moe N` needed to fit it.

`--tp N` (or `TENSORSHARP_TP_DEGREE`) is the other mode: it runs every layer on
every one of N GPUs and splits the weights *inside* each layer, so decode reads
1/N of the weights per device instead of walking all of them in sequence. The split follows the
Megatron column/row pattern used by the rest of the repo:

| Piece | Split | Collective |
|---|---|---|
| Attention heads | column-parallel `attn_q_b` / `attn_k_b` / `attn_v_b`, row-parallel `attn_output` | one all-reduce per layer |
| Routed experts | column-parallel `ffn_gate_exps` / `ffn_up_exps`, row-parallel `ffn_down_exps` — **every expert is split row-wise, the experts are not divided between ranks** | one all-reduce per layer |
| Router, norms, indexer, shared expert, dense layers | replicated | none |
| MLA + indexer caches | **replicated — every rank keeps its own full-length copy.** The 576-wide MLA row is shared by all heads, so there is nothing head-shaped to shard; this is why `--tp N` multiplies the KV footprint by N and drops the fitted context | none |

Splitting the expert *hidden* dimension rather than the expert *ids* is what
makes this work at all: `ggml_mul_mat_id` needs a token's selected expert ids to
be distinct, so an id-space split would have to invent a duplicate id for every
expert a rank does not own. Row-splitting keeps the router's global top-8 valid
on every rank, gives every rank an equal 1/N of the work no matter how the
routing skews, and cuts each rank's expert FLOPs by N as well as its memory.

A rank's strip of the down-projection cuts each ROW, so it is measured in whole
quantization blocks; a model whose expert hidden size is not N whole blocks
keeps its experts intact and splits only the heads (still exact, just slower).
`TS_GLM_TP_SHARD` selects the halves independently (1 = heads, 2 = experts,
3 = both) and `TS_GLM_TP_OVERSUBSCRIBE=1` lets several ranks share one GPU,
which is how the split is checked for correctness on a single-GPU machine.

GLM-5.2 and GLM-5.3 (`glm-dsa`) retain a **local, single-process** native TP
executor and reject `--tp-node-id` / `--tp-peers`. GLM-5.3-Flash (`glm5next`)
runs `--tp N` as the shared runtime's per-rank graphs (see
[Placements](#placements)), and both modes across nodes on the same runtime (see
[Across nodes](#across-nodes)).

### Serving concurrent requests

The native executor keeps every cache on the device, so a request's state is a
native **slot** — a full set of per-layer MLA and indexer caches plus its own
`n_past` — and binding a request to one is an active-slot switch that moves no
KV bytes (`GlmDsaModel.PerSeqCache.cs`, the same contract DeepSeek V4.1 uses).
Each slot's graphs are cached and captured independently, so concurrent
requests replay their own captured CUDA graphs instead of rebuilding or
replaying another request's baked cache addresses.

Every slot holds a whole context. Without `MAX_CONTEXT` the loader sizes that
context for one slot (`TS_GLM_PLAN_SLOTS`, default 1) and leaves the rest of the
device memory to the compute graphs, whose DSA masks grow with the context
(the previous GLM-5.3-Flash engine on six A40s: 1,034,240 tokens under
`--layer-split 6`, 143,872 under `--tp 6`). A slot beyond the planned ones is admitted only while every
device it lands on keeps room for another graph as large as the largest cached
one, plus 1 GiB (`TS_GLM_SLOT_HEADROOM_MB`). When none is admitted, a new
request takes the idle primary slot, then a retained conversation's slot, and
otherwise waits at the front of the queue until a running request finishes; the
server logs once that it is waiting. Before 2026-09-29 the third and fourth of
four concurrent requests failed with "GLM sequence-slot allocation failed
(device memory exhausted?)", and on the layer split the third extra slot left
device 0 116 MiB short of its own request's first prefill graph. The admission
protects the graphs requests use now, not their growth: to serve N requests at
full context, set `TS_GLM_PLAN_SLOTS=N` (the loader then sizes the context for N
slots) or a `MAX_CONTEXT` the conversations actually need.

The token-batched *paged* path is deliberately not implemented: MLA stores one
compressed row per token and the DSA indexer scores against that same
contiguous history, so there is no paged-KV layout to batch over. What is
implemented instead is a **batched fused decode**: one graph, one token from
each of N sequences, where every projection, the router, the experts and the LM
head run once over the batch and only the cache write, the indexer scoring and
the softmax are built per token — so N concurrent requests read the weights once
between them instead of N times. Measured on the 3-GPU box, four concurrent
200-token completions: **75.2 tok/s aggregate against 41.6 solo** (1.81x), each
stream at 18.8 tok/s.

It is on by default, as it is for the other families that implement it;
`TS_BATCHED_FUSED_DECODE=0` turns it off. The batched graph is single-rank, so under `--tp` it
declines and requests decode one sequence at a time. What it costs is exactness.
Batching changes the shape of every GEMM, so CUDA picks different kernels and the
result differs in the last bits: the first divergence against the one-at-a-time
path shows up at layer 1 at
2e-8 relative. In a dense model that would stay invisible, but 75 of these 78
layers pick 8 of 256 experts by a top-k over near-tied scores, so a last-bit
difference flips a marginal expert, and by the LM head the logits differ by
O(1) — on a 2-bit checkpoint that is a visibly different continuation, not a
rounding wobble. On the CPU backend, whose kernels do not switch on batch size,
batched and serial decode are bitwise identical.

With `TS_BATCHED_FUSED_DECODE=0`, concurrency still works and is exact: the
engine interleaves whole-graph per-sequence forwards, and four concurrent
completions come back byte-identical to running the same four prompts one after
another. It just re-reads the weights once per sequence.

Prefix reuse across requests goes through the Radix prefix cache. On the native
executor every finished request's slot stays behind as a retained entry, which a
later request that starts with the same tokens adopts instead of re-prefilling, so
each of N parallel conversations keeps its own for its next turn. Memory takes
retained slots back oldest first: a new request with no room for a slot, or a
graph that does not fit (a longer context, a larger batch), frees one instead of
failing. glm-dsa may rewind such a slot by up to 16 tokens. GLM-5.3-Flash on the shared runtime reuses prompts
through the runtime's prefix cache with prompt-end checkpoints instead (see
[Serving on the shared runtime](#serving-on-the-shared-runtime)).
`--no-prefix-cache` turns all of it off.

### The sparse-attention path

Below `attention.indexer.top_k` cached tokens the indexer cannot remove
anything — top-k over `n_kv <= k` keeps every cell — so TensorSharp skips the
scoring entirely and attends densely. That is the same function, computed
cheaply, and it is why short prompts pay nothing for DSA. The indexer KEYS are
still cached on those steps, because a later, longer step scores them.

Past top-k the graph builds the full indexer: rope, the Walsh-Hadamard rotation,
`ggml_lightning_indexer` (or an equivalent decomposition where the backend has
no kernel), `ggml_top_k`, and a mask that starts fully masked and is unmasked at
the selected positions before the causal mask is added back.

**The Hadamard rotation is reproduced deliberately.** It is an orthonormal
involution applied to both sides of a dot product, so in exact arithmetic it
cancels — but the indexer key cache is F16, and rotating before rounding spreads
the error evenly across the 128 dimensions. Skipping it changed which tokens the
top-k picked on a 2741-token prompt and broke token-for-token parity with
llama.cpp; reproducing it restored 6/6.

## NextN / MTP speculative decoding

GLM-5.2 ships a **NextN block** in the stock checkpoint — `block_count` is 79
and `nextn_predict_layers` is 1, so `blk.78` is a complete glm-dsa decoder block
(MLA attention, the 256-expert sigmoid-gated MoE with its shared expert) wrapped
in the deepseek-family NextN wiring:

```
h_mtp  = shared_head_norm( block( eh_proj( [ enorm(embed(t)) ; hnorm(h) ] ) ) )
logits = lm_head(h_mtp)
```

where `h` is the trunk's **post-`output_norm`** hidden state of the token before
`t`. The block predicts token *t+1* from token *t*, so chaining it drafts a
window that the trunk then verifies in a single batched forward. Enable it with
`--spec` on either host; there is nothing to download.

```bash
# CLI — single-shot, chat REPL, or a multi-turn JSONL run
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model models/GLM-5.2-UD-IQ2_XXS-00001-of-00006.gguf \
    --backend ggml_cuda --n-cpu-moe 20 --spec --chat

# Server
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model models/GLM-5.2-UD-IQ2_XXS-00001-of-00006.gguf \
    --backend ggml_cuda --n-cpu-moe 20 --spec
```

`--spec-draft N` and `--spec-pmin X` tune the window and the confidence gate on
both hosts (see [Measured](#measured)). Verification draws every emitted token
from a trunk row with whatever sampler the run configured — argmax under
`--temperature 0`, the chat sampler under `--chat` — so speculation never
changes which distribution a token comes from, only how many forward passes it
took to get there.

Three details are worth stating, because getting any of them wrong is silent:

- **The draft block attends densely.** It ships lightning-indexer weights
  (`blk.78.indexer.*`), but llama.cpp's `graph_mtp` builds the plain MLA
  attention input and never reads them — and the block has no indexer key cache
  to score against anyway. Running the indexer there would be a different model,
  not a faster one.
- **It borrows the trunk's embedding table and LM head.** GLM-5.2 ships neither
  `nextn.embed_tokens` nor `nextn.shared_head_head`. Both are optional in
  llama.cpp too, and both are honoured when present. The borrowed head is why
  drafting is refused under `--tp N > 1`: the trunk head is column-parallel
  there, so the draft would read one rank's strip of the vocabulary.
- **The draft block's KV cache never needs a rollback.** A catch-up always
  rewrites from the verified position forward, so rejected speculative rows are
  overwritten before anything reads them. And because glm-dsa has no recurrent
  state, a partially-rejected verify keeps the accepted prefix's KV in the trunk
  and only rewinds the position — no kept-prefix re-forward, which is the
  dominant rollback cost on a long context.

**Opt-in for a reason.** The block is a whole extra decoder layer — ~3 GiB at
IQ2_XXS — competing for the VRAM the loader sizes the context against, so the
native loader only pages it in when `--spec` (env `TS_SPEC`) was set before
the model loaded. That is why the flag has to be on the command line rather than
toggled later, and why adding it to a command that already just fit can shorten
the context the loader settles on. The loader reads `TS_SPEC` with
the scheduler's rule — only `1`, `true`, `yes` or `on` enable — so `TS_SPEC=false`
does not page the block in.

### Measured

2× RTX PRO 6000 Blackwell (97 GiB each), GLM-5.2-UD-IQ2_XXS, `--n-cpu-moe 20`,
21-token prompt, 160 tokens generated, greedy
(`InferenceWeb.Tests/GlmDsaSpeculativeModelTests.cs`). Each run takes the plain baseline
as the median of three, because the host-side expert matmul is the noisy half of
the comparison — and the whole benchmark was then repeated five times, because
one round is not enough to tell a 5% tuning effect from that noise.

| Configuration | Decode (5 runs) | vs plain | Draft acceptance | Drafted per verify |
|---|---|---|---|---|
| plain greedy | 17.96 / 18.33 / 20.42 / 20.37 / 18.56 tok/s | 1.00x | — | — |
| `--spec` (k=8, pMin 0.75 — the defaults when measured) | 20.50 / 25.68 / 25.83 / 25.85 / 23.52 tok/s | 1.14 / 1.40 / 1.27 / 1.27 / 1.27x — **median 1.27x** | 93.8% | 1.59 |
| `--spec --spec-draft 4 --spec-pmin 0.55` | 22.35 / 26.99 / 25.86 / 26.81 / 25.89 tok/s | 1.24 / 1.47 / 1.27 / 1.32 / 1.39x — median 1.32x | 75.0% | 2.04 |

**On tuning.** A narrower window with a lower gate was best or tied-best in
every run (and in a `--n-cpu-moe 34` variant), by ~4% on average — but never by
enough, and never consistently enough, to be worth hard-coding as a per-model
default: sweeping the gate alone at k=8 won three runs and lost three. The two
knobs interact, so sweep them together rather than one at a time. The runtime
cost governor in `SpeculativeExecution` measures the model/drafter pair
either way and parks drafting if it stops paying.

Why a narrower window helps at all: a verify amortizes unusually well here — the
trunk reads its routed experts once for the whole window —

| Verify rows | Cost | vs a 1-row decode | Per token |
|---|---|---|---|
| 1 | 95.6 ms | 1.00x | 1.00x |
| 2 | 121.4 ms | 1.27x | 0.64x |
| 3 | 147.5 ms | 1.54x | 0.51x |
| 5 | 190.8 ms | 2.00x | 0.40x |
| 9 | 285.2 ms | 2.98x | 0.33x |

so an extra speculative row costs about a quarter of a decode step and is worth
taking well below 50% expected acceptance. What the 0.75 gate does instead is
cut the chain after one token (1.59 drafted per verify); lowering it lengthens
the chain, and capping the window bounds what a chain that then gets rejected
costs. Neither alone is reliably better than the defaults — together they are.

The break-even also moves with how much of the MoE is offloaded, so it is worth
knowing which side of it your host is on. At `--n-cpu-moe 34` (84.4 GiB of
experts on the host):

| Configuration | Decode | vs plain |
|---|---|---|
| plain greedy | 12.57 tok/s | 1.00x |
| the defaults | 14.57 tok/s | 1.16x |
| `--spec-draft 4 --spec-pmin 0.55` | 14.78 tok/s | 1.18x |

Heavier offload slows the 1-row baseline more than it slows a wide verify, so
the curve flattens (a 2-row verify is 1.16x a 1-row decode there, not 1.27x) and
the configurations converge.

These runs predate the current per-token gate: `--spec-pmin` now defaults to
0.15 for a per-token draft head such as this NextN block (it was 0.75 when the
tables above were measured), and GLM-5.2 has not been re-measured at 0.15. The
"defaults" rows are the k=8, pMin 0.75 configuration.

### Greedy output and floating point

Every emitted token is drawn from a **trunk** row, so speculation cannot change
which distribution a token comes from — only how many forward passes it took to
get there. It does change the *arithmetic*: a K+1-row verify runs the trunk's
matmuls at a different batch size than a 1-row decode, which selects different
kernels and reduction orders.

On GLM-5.2 that is not invisible. At 2-bit with 256 experts at top-8, a last-bit
difference in a router logit changes *which experts run*, and 78 layers amplify
it. Measured over 140 verify rows against per-token decode: the top token
differs on **2.9%** of rows (max |Δlogit| 2.6), so a long greedy run eventually
takes a different — equally valid — branch. This is the same effect the
[tensor-parallelism section](#tensor-parallelism) describes for `--tp`, and the
tests pin down where it does *not* come from:

- capturing the hidden state is free: an h-capturing forward at one token is
  **bit-identical** to a plain forward (max |Δ| exactly 0);
- driving the whole speculative loop with drafting suppressed — same cache
  bookkeeping, same catch-up calls, same rewinds — reproduces greedy **exactly**.

So the effect is the batch size, not the speculation. If you need a run to match
non-speculative greedy token for token, leave `--spec` off.

## Numerical parity

Measured on GLM-5.2-UD-IQ2_XXS (226 GiB) against `llama.cpp b200-9731ad3` on the
same machine, feeding the RECORDED prompt token ids so the comparison isolates
the forward pass from tokenization (`.parity/gen_ref_glm.py`,
`InferenceWeb.Tests/GlmDsaParityTests.cs`):

| backend | prompts reproducing llama.cpp token-for-token |
|---|---|
| `ggml_cuda`, 3 GPUs | **6/6** against llama.cpp on the same backend (5 short + one 2741-token prompt through the sparse path) |
| `ggml_cpu` | 3/3 |
| `cpu` (100% managed) | 1/1 |

**On the same backend** is the bar, and it has to be: on the 2741-token prompt
llama.cpp's own CPU and CUDA builds disagree at the fifth generated token
(`1467` vs `8543`, "The ... is a summary" either way), and TensorSharp
reproduces whichever one it is running on — CPU's answer on `ggml_cpu`, CUDA's
on `ggml_cuda`. The recorded golden was captured from a CPU llama-server, so
that one record reads as a mismatch when the check runs on GPU. The DSA
selection is what makes the prompt this sensitive: the indexer key cache is F16,
and at 2741 tokens two candidates in the top-2048 are close enough that a
last-bit difference in the score reorders them.

The tensor-parallel and batched-decode splits are checked the same way but on
the synthetic model, where they can be held to a much harder standard: on the
CPU backend `--tp 1..4` and batched decode are **bitwise identical** to the
single-rank, one-at-a-time path, and on CUDA all seven head/expert split
combinations reproduce the golden continuation token for token
(`--batched` and `TS_GLM_TP_SHARD` in the parity harness).

`InferenceWeb.Tests/GlmDsaTinyModelTests.cs` covers the architecture without the
226 GiB download: it builds a deterministic 1.9 MB `glm-dsa` GGUF with the same
block shape (and `top_k` 8, so a 24-token prompt is already sparse) and checks
the greedy continuation against goldens captured from llama.cpp on that file.

## Performance

3x RTX PRO 6000 Blackwell (97 GiB each), GLM-5.2-UD-IQ2_XXS, layer split, both
engines measured back to back in one session (`llama-bench` for llama.cpp, and
the parity harness's `--bench`, which reports the best of two repetitions the
same way):

| test | llama.cpp | TensorSharp (default `n_ubatch` 1024) | TensorSharp (`TS_GLM_UBATCH=2048`) |
|---|---:|---:|---:|
| pp128 | **276.5 t/s** | 254.8 t/s | 264.4 t/s |
| pp512 | **695.4 t/s** | 666.9 t/s | 659.6 t/s |
| pp2048 | 763.1 t/s | **918.9 t/s** | **1145.8 t/s** |
| pp4096 | 715.8 t/s | **864.7 t/s** | **1048.7 t/s** |
| tg64 | 42.2 t/s | **43.7 t/s** | **43.9 t/s** |

The crossover sits around a thousand prompt tokens, and the micro-batch is why:
with 256 experts at top-8, a 512-token chunk routes only ~16 rows to each
expert, so most of every expert-GEMM tile is padding and a bigger chunk buys
more than anything else on the graph. Below that, a whole prefill is one small
graph and the fixed cost per call — the managed hop, the input uploads, the
154880-wide logits copy back — is a visible fraction of it, which is where
llama.cpp's few percent come from. Decode is memory-bound and lands a few
percent ahead either way. Run-to-run spread on these numbers is about 4%.

Weight load is 218 GiB in ~37 s (5.9 GiB/s) from a warm page cache, using 16
reader threads across the six shards.

### Tensor parallelism, measured

Same 3 GPUs, GLM-5.2-UD-IQ2_XXS, `--tp 3` (heads + expert rows) against the
layer-split mode:

| test | layer split | `--tp 3` |
|---|---:|---:|
| pp2048 | **896.8 t/s** | 502.8 t/s |
| tg64 | **43.9 t/s** | 16.2 t/s |

Two things to know before reaching for it. The first is exactness: splitting the
attention turns one GEMM into a sum of per-rank partials, so the residual differs
in the last bits, and — exactly as for batched decode above — 75 layers of
top-8-of-256 routing amplify that into a different continuation on a 2-bit
checkpoint. Against the recorded llama.cpp goldens the layer split reproduces
5 of the 6 recorded prompts and `--tp 3` reproduces 3 of 6; the tokens that differ are the
near-tied ones. The second is speed, and the reason is the interconnect. Each
layer needs two all-reduces of the `[6144, n_tokens]` hidden state, and these
cards are PCIe-attached with no
NVLink: a 1024-token prefill chunk moves ~25 MB per crossing, 78 layers x 2
reductions deep, which is more time on the bus than the split saves in
arithmetic. Layer splitting moves the hidden state exactly twice per token, so
on this machine it wins on both counts. On an NVLink/NVSwitch host — where an
all-reduce is roughly an order of magnitude cheaper — the balance reverses; the
split itself is the same either way.

## Running it

```bash
# 3 GPUs, explicit whole-layer placement; --input reads the prompt from a file
echo "Explain MLA in one paragraph." > prompt.txt
dotnet run --project TensorSharp.Cli -- --model GLM-5.2-UD-IQ2_XXS-00001-of-00006.gguf \
    --backend ggml_cuda --layer-split 3 --input prompt.txt

# A specific count
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --layer-split 2

# Tensor parallel across 3 GPUs instead of splitting the layers
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --tp 3

# Low VRAM: keep the routed experts (92% of the checkpoint) in system RAM
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --cpu-moe
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --n-cpu-moe 30
```

Offload is a way to fit a checkpoint that does not fit, not a speed knob — when
the model already fits, moving experts to the host only adds bus round trips.
Same 3 GPUs, same run: layer-split mode pp2048 **915.9** / tg64 **43.9** tok/s,
`--n-cpu-moe 30` **94.7** / **16.4**, `--tp 3` **505.6** / **17.6**. Reach for
`--n-cpu-moe` when the alternative is not running at all.

Offload composes with tensor parallelism: `--n-cpu-moe 30 --tp 2` loads, and the
host-resident layers keep their experts whole (splitting them would save no host
RAM and no host time, and a strided strip cannot be served in place from the GGUF
mapping — it would turn a mapped file into a 200 GiB private copy), so rank 0
evaluates those layers while the GPU-resident ones stay split. `--n-cpu-moe 30`
on its own reproduces llama.cpp 3/3.

The host-side expert matmuls run on the executor's CPU worker pool. Its size is
`TS_GLM_THREADS` (or min(cores, 32)) by default, and every usable CPU once
`--n-cpu-moe` / `--cpu-moe` is on or no GPU is present; `--cpu-moe-threads N` then
replaces it, on Linux as well, and a `TS_CPU_MOE_THREADS` exported before the
process starts still wins over the flag — the same precedence as the DeepSeek V4.1
executor. The load log prints the result as `[glm] CPU worker pool: threads=N,
persistent=yes`. GLM-5.3-Flash on the shared runtime does not read
`TS_GLM_THREADS`: its host experts run on the shared expert pool that
`--cpu-moe-threads` / `TS_CPU_MOE_THREADS` size.

### Context length

The GGUF advertises 1,048,576 tokens. That is not a promise the caches fit: at
78 layers a 576-wide MLA row plus the indexer's is ~93 KiB per token, so a 1M
context is ~93 GiB of KV — a whole card's worth on top of the weights — before the graphs are
counted. So the advertised number is treated as a **ceiling**, not a request:
the loader sizes the context from the VRAM actually left after the weights land
(minus what the DSA masks and the LM head need for one `n_ubatch` graph) and
says what it picked. On the layer-split mode across the three cards above that
pick is 342,272 tokens, and `--n-cpu-moe 30` raises it to 646,400. The line below
comes from a `--tp 3` run, where every rank holds a full-length cache and the
pick therefore drops much further:

```
[glm] context 91136 tokens (the GGUF advertises 1048576): 18.3 GiB free per rank
      after the weights, and the caches and graphs have to live in it.
```

`MAX_CONTEXT` turns that around: a context you name is a requirement, honoured
if it fits and refused with the numbers if it does not, rather than quietly
shrunk under you.

Under `--tp N` the refusal names only remedies that would actually make the load
fit on that rank count: a `MAX_CONTEXT` that fits, the `--n-cpu-moe` value that
fits the context you asked for, or, when even every routed expert in system RAM
leaves the replicated weights too large for one rank, running without `--tp`.
Measured on 2x A40 with GLM-5.3-Flash UD-Q2_K_XL on its previous engine, which
shared this loader with glm-dsa until stage S11 (lines shortened):

```
[glm] not enough VRAM for --tp 2: 52.5 GiB per rank of weights plus 5.5 GiB of KV and graphs
      for a 65536-token context, against 41.2 GiB usable on the smallest rank. Re-run with
      --n-cpu-moe 19 (keeps the routed experts of the first 19 layer(s) in system RAM).
[glm] not enough VRAM for --tp 2: 6.4 GiB per rank of weights plus 62.3 GiB of KV and graphs
      for a 1048576-token context, against 41.2 GiB usable on the smallest rank. Set
      MAX_CONTEXT to 571904 or less.
```

It used to end every such refusal with "Lower MAX_CONTEXT (N tokens would fit) or
add --n-cpu-moe N", including "0 tokens would fit" when the weights alone were
the problem. Like every refused load, the host then prints the reason once more
as its last stderr line and exits with code 2 (USAGE.md, "Exit codes").

### Environment knobs

These are read by the native whole-model executor and the managed per-op path,
so they apply to GLM-5.2 and GLM-5.3 (`glm-dsa`) only. GLM-5.3-Flash ignores every
`TS_GLM_*` variable: it uses the shared runtime's settings instead, the
`TS_SCHED_*` budgets, the runtime's prompt step width, `TS_CPU_THREADS` for the
managed `cpu` backend, `--cpu-moe-threads` / `TS_CPU_MOE_THREADS` for host experts,
`MAX_CONTEXT`, `KV_CACHE_DTYPE` and the runtime's device-memory budget, and the
diagnostics `TS_GGML_NODE_PROFILE` (the GGML graph profiler) or `TS_CUDA_PROFILE`
(`--backend cuda`'s fallback and sync counters).

| Variable | Default | Meaning |
|---|---|---|
| `TS_GLM_UBATCH` | 1024 | prefill micro-batch; 2048 is faster on long prompts if VRAM allows |
| `TS_GLM_THREADS` | min(cores, 32) | CPU-backend threads; every usable CPU instead with `--n-cpu-moe` / `--cpu-moe` or no GPU, and `--cpu-moe-threads` (then an inherited `TS_CPU_MOE_THREADS`) overrides either |
| `TS_GLM_NATIVE` | 1 | 0 runs the managed per-op path on a GGML backend |
| `TS_GLM_OP_OFFLOAD` | auto | scheduler op-offload; off by default once any layer's experts are host-resident |
| `TS_GLM_VRAM_RESERVE_MB` | 3072 | per-device headroom the layer split leaves for compute buffers |
| `TS_GLM_GRAPH_CACHE` | 8 | cached built+allocated graphs |
| `TS_GLM_MOE_MMAP` | 1 | 0 copies host-resident experts instead of mapping the GGUF |
| `TS_GLM_TP_SHARD` | 3 | tensor-parallel split: 1 heads, 2 routed experts, 3 both |
| `TS_GLM_TP_OVERSUBSCRIBE` | 0 | 1 lets tensor-parallel ranks share a GPU (correctness testing only) |
| `TS_GLM_TRACE` | — | layer list (or `all`) to dump per-layer activation sums, matching `llama-eval-callback`'s layout |
| `TS_GLM_BD_DEBUG` | 0 | 1 narrates each batched decode step (which slots, graph reused or rebuilt, how far it got) |
| `TS_GLM_NODES_PER_LAYER` | 256 | graph node budget per layer per rank |
| `TS_GLM_LOAD_THREADS` / `TS_GLM_LOAD_CHUNK_MB` | 16 / 64 | weight-load parallelism and chunk size |

The table omits the diagnostics `TS_GLM_DEBUG` / `TS_GLM_DEBUG_LAYERS` (the managed
per-op path's per-layer trace) and the slot knobs `TS_GLM_PLAN_SLOTS` /
`TS_GLM_SLOT_HEADROOM_MB` (see [Serving concurrent requests](#serving-concurrent-requests));
they are `glm-dsa` only as well.

Four names were removed with GLM-5.3-Flash's previous engine in stage S11. Each
is now a startup error on the CLI and the server that names what to use instead
(`TensorSharp.Runtime/RemovedCliFlags.cs`):

| Removed | What it did | Use instead |
|---|---|---|
| `TS_GLM_PERF` | stage timer of the direct-CUDA GLM-5.3-Flash engine | `TS_CUDA_PROFILE` on `--backend cuda`, `TS_GGML_NODE_PROFILE` on the GGML backends |
| `TS_GLM_GRAPHS` | that engine's decode-step graph capture | nothing: the runtime's executors capture and cache their own graphs |
| `TS_KDA_SCAN_R4` | that engine's KDA scan variant | nothing: the executors run the KDA scan measured fastest on the device |
| `TS_GLM_TP_GRAPH_OPTIMIZE` | the graph optimizer pass of GLM-5.3-Flash's segmented tensor-parallel graphs in the native executor | nothing: GLM-5.3-Flash's `--tp` runs on the shared runtime, and `glm-dsa`'s `--tp` never used those graphs |

## Chat format

```
[gMASK]<sop>[<|system|>Reasoning Effort: Max][tools]<|user|>...<|assistant|><think>
```

Thinking is opt-in (`--think`, `/think on` in the REPL, `"think": true` in an API
request), as on every other family here. Turning it on adds the
`<|system|>Reasoning Effort: Max` line and leaves the generation prompt's
`<think>` block open for the model to close; left off, the prompt emits
`<think></think>` so the model answers directly. Past turns' reasoning is always
dropped from the prompt, matching the template's `clear_thinking` default. A
reasoning block that reaches `TS_THINKING_BUDGET` (default 75% of `max_tokens`
from 512 up) is closed and the answer follows inside `max_tokens`, in the server
and in the interactive CLI: `</think>` is one trained token (154842 in
GLM-5.3-Flash), and ahead of it the host writes Qwen's hand-over sentence
("Considering the limited time by the user, I have to give the solution based on
the thinking directly now."). Before 2026-09-29 the family had no closing token,
so such a turn was stopped with an EMPTY answer (`finish_reason`
`thinking_budget`); with `max_tokens` 2000, one or two of four concurrent
GLM-5.3-Flash conversations failed that way on every six-GPU run. Tool calls come back as
`<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>`,
one XML element per argument (values that were rendered with `tojson` are parsed
back into numbers / arrays / objects). Because the family renders tool
declarations and has this parser, GLM 5.x (GLM-5.3-Flash included) is eligible
for skills, the code tools (`--code-exec`) and, on the server, [sub-agent
delegation](../multi_agent.md), which is on by default in the Web UI's chat (an API
request asks for it with `multi_agent: true`). No delegation results are published for
this family.

Generation also stops on `<|observation|>` (the GGUF's
`tokenizer.ggml.eom_token_id`, which llama.cpp folds into its end-of-generation
set): the model writes it right after a tool call, and without the stop it went
on to invent the tool result. Prompts are split with the `glm4` / `chatglm-bpe`
pre-tokenizer, which keeps digit runs of up to three; splitting every digit
instead fed numbers to the model in a shape it was never trained on, and it
quoted `INV-472` back as `INV-4472`. The split and the token ids are checked
against the reference `tokenizer.json` (`Glm4TokenizerParityTests`).

## GLM-5.3 (`glm-dsa`)

GLM-5.3 (not Flash) is the same architecture as GLM-5.2, so everything above
applies to it unchanged: `general.architecture` is `glm-dsa`, `block_count` is
79 (78 trunk + one NextN), 256 routed experts top-8 with one shared expert,
MLA with the lightning indexer, `rope.freq_base` 8e6, `context_length` 1M - the
same advertised ceiling, sized down to whatever the devices actually have (see
[Context length](#context-length)). It needs no new code path and no new flag -
it is the GLM-5.2 loader. What carries over is the architecture, not the
numbers: every measured block above was taken on a GLM-5.2 checkpoint, and the
`--backend cpu` subsection - its four fixes, its 0.9567 prefill cosine, its
tok/s table - is GLM-5.3-**Flash** (`glm5next`), with no managed-path
measurement for plain GLM-5.3 anywhere.

Two differences matter in practice, both read off the published GGUF:

- **Text only.** [unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF)
  publishes no mmproj of any kind at any quant, so there is no vision tower to
  point `--mmproj` at. GLM-5.3-**Flash** is the one that takes images.
- **`--spec` only without `--tp`.** The NextN block at `blk.78` is complete
  (`nextn.eh_proj` / `enorm` / `hnorm` / `shared_head_norm`, plus a full MLA +
  256-expert layer), but it ships no `nextn.shared_head_head.weight`, so it
  borrows the trunk's LM head. Under tensor parallelism that head is
  column-parallel, and the loader refuses rather than drafting from one rank's
  strip of the vocabulary:

  ```
  [glm] the NextN block has no LM head of its own and the trunk head is
        column-parallel under --tp 8; serving standard decode
  ```

  So speculation is engaged with **single-device or layer-split placement**
  (`--layer-split N` for N local GPUs, with no active tensor parallelism).
  Check the load banner before believing a `--spec` run drafted
  anything, and check the one the executor you are actually running prints: on
  the GGML backends that is the native executor, whose banner reads

  ```
  [glm] glm-dsa: 78 trunk layers +1 NextN/MTP draft block, n_embd=6144, ...
  ```

  and, when the block was declared but not loaded,
  `78 trunk layers (NextN block present but not loaded; --spec loads it)`.
  The `NextN/MTP draft head ready (block 78, ...)` line belongs to the managed
  per-op path (`TS_GLM_NATIVE=0`) and is not printed on a GPU run.

`--tp N` itself is accepted on GLM-5.3 under exactly the same constraint as the
rest of the family - local and single-process - but it is an accepted mode rather
than a validated one: nothing at `--tp N > 1` has ever been run on a GLM-5.3
checkpoint, and the only recorded arithmetic is a non-fit, `--tp 8` wanting
41.7 GiB per rank against 46 GB cards, because every rank keeps its own
full-length MLA and indexer caches.

At UD-Q2_K_XL the checkpoint is 236.4 GiB across seven shards, so it wants a
box whose *combined* VRAM clears that with room for the KV cache - six of the
eight 45 GiB A40s by weight alone, eight in practice.

### Measured

8x A40 46 GB (no NVLink, CUDA 12.8), GLM-5.3 UD-Q2_K_XL, a 10,531-token prompt
and 300 decode tokens, median of three repeats with a fresh prompt body each
time, whole-layer placement on both engines:

| test | llama.cpp | TensorSharp |
|---|---:|---:|
| prefill tok/s | not recorded | 251.6 t/s |
| decode tok/s | 20.28 t/s | **20.48 t/s** |
| load | 753 s | **264 s** |

**Decode is a tie** - 20.48 against 20.28, inside a percent - and TensorSharp
loads the 236.4 GiB checkpoint **2.9x faster**. Prefill is where it is behind,
and the honest comparison is time to first token rather than tokens per second,
because that llama.cpp cell ran before the client asked for usage in the stream
and so has no prompt-token count of its own: TensorSharp reaches first token in
**41.9 s** (41.85 / 41.86 / 42.07) against llama.cpp's **29.0 s** (29.01 /
29.05 / 31.23), about **1.4x slower**. Full record and method in the
cross-engine report, `docs/validation/cross-engine-2026-09/README.md`
(local validation evidence, not committed).

## GLM-5.3-Flash (`glm5next`)

GLM-5.3-Flash is the hybrid successor: 320B parameters, 288 routed experts
(top-8, one shared, ×2.5 routed scale), 46 blocks = 45 trunk + 1 NextN. The
GGUF architecture id is `glm5next` (alias `glm5-next`). It keeps GLM-5.2's MLA
attention and sigmoid-gated MoE and layers four architectural changes on top:

| Piece | Shape (GLM-5.3-Flash) | Notes |
|---|---|---|
| KDA linear attention | 34 of 45 trunk layers; 64 heads × 128 | `attention.head_count_kv` is a per-layer array: 0 = KDA, 1 = MLA. Short conv (kernel 4, persistent per-sequence tail), l2-normed q/k, per-CHANNEL decay gate bounded below multiplicatively (`kda.gate_lower_bound` −5), gated delta rule recurrence |
| MLA + DSA layers | 11 of 45 (layers 3, 7, …, 43), **NoPE** | `rope.dimension_count` 0: no rope anywhere in the text tower, the 512-wide latent IS the cache row, softmax scale 1/√256 |
| Pooled indexer | every MLA layer, 4-cell pools, top-k 2048 | key + compressor gate cached as `[key\|gate]` per cell; a softmax over the gates (plus a per-slot position embedding) compresses each pool; **top-k over POOLS then expand to members**, with the query's own trailing pool always attended. Dense below `top_k + kpool − 1` = 2051 cached tokens |
| Sinkhorn hyper-connections | every layer, ×4 streams | the DeepSeek-V4 mHC recipe (20 Sinkhorn iterations), embedding replicated ×4, head = UNWEIGHTED stream mean |
| SwiGLU clamp | all FFNs, limit 10 | `up ∈ [−L, L]`, `gate ∈ (−∞, L]`, before the activation — dense layers, shared expert and routed experts alike |
| Vision | `mmproj-BF16.gguf` (GLM-OCR ViT) | see [Vision](#vision) |

Since 2026-12-15 (stage S10 of the [migration design](../design/glm53flash-unified.md))
the `glm5next` descriptor builds `Glm5NextRuntimeModel`, a family on the shared
decoder runtime ([unified execution](../design/unified-execution.md): the graph
IR and the tensor executors), with the shared runtime's serving contract on every
backend: `cpu`, `ggml_cpu`, `ggml_metal`, `ggml_cuda`, `ggml_vulkan`, `cuda` and,
new for this model, `mlx`, and across nodes on `ggml_cuda`. It is the only
GLM-5.3-Flash implementation: stage S11 (2026-12-17) deleted the previous engine
once the three lanes held on it at the switch had been released (see
[The previous engine](#the-previous-engine-history)).
GLM-5.2 and GLM-5.3 (`glm-dsa`) are unchanged: they keep `GlmDsaModel` and the
native whole-model executor described above, both of which refuse a `glm5next` file.

### How the runtime family runs it

- **KDA** runs the shared gated delta rule (`GatedDeltaNet`) with a per-channel
  decay vector on every executor: ggml takes KDA's vector gate on CPU, CUDA,
  Metal and Vulkan, and MLX has its own vector-gate kernel. Each sequence's conv
  tail and delta-net state live in its slot.
- **NoPE MLA** stores one 512-wide latent row per token per MLA layer, read as
  both K and V (the absorbed form, scale 1/16).
- **The pooled indexer** is a shared runtime piece that selects at selection
  time: 4-cell pools, top-k 2,048 cells taken as 512 pools and expanded to their
  cells, dense while a row sees at most 2,051 cached tokens.
- **Sinkhorn hyper-connections** (4 streams, 20 iterations) are a shared helper;
  the head reads the unweighted stream mean.
- **The MoE** is clamped and sigmoid-gated: 288 experts at top-8, SwiGLU limit 10
  on every FFN.
- **Prompts** run in the runtime's per-backend pipelined chunks (on `ggml_cuda`:
  none below 640 rows, 512-row chunks up to 3,072 rows, 1,024 from there), not in
  `TS_GLM_UBATCH` micro-batches.

### Placements

- **One device** by default. **`--layer-split N`** places whole-layer stages over
  N GPUs.
- **`--tp N`** runs per-rank graphs: KDA heads sharded in contiguous blocks (each
  rank keeps its heads' conv and delta-net states), MLA query heads split, the
  routed experts and the dense and shared FFNs split by width; the pooled
  indexer, the hyper-connection mixes, the latent row and the router are
  replicated on every rank. It runs on `ggml_cuda` and, new for this model, on
  `--backend cuda` (the previous direct-CUDA engine placed whole layers only).
- **`--tp T --layer-split P`** (the hybrid) runs every stage's layers as per-rank
  graphs over its T GPUs. The previous engine refused every hybrid.
- **Host experts** (`--n-cpu-moe N`, `--cpu-moe`) also run beside `--tp`, where
  rank 0 carries the host result, and on `--backend cuda`. Their worker pool is
  `--cpu-moe-threads` / `TS_CPU_MOE_THREADS`.
- **Loading** goes through the shared loader: every rank's shards and expert
  stacks are read from the files in one call and the embedding is uploaded from
  the file; when the run drafts with the NextN head, its experts load with the
  trunk's.
- **Across nodes** (`--tp-node-id` / `--tp-peers`) on `ggml_cuda`: see
  [Across nodes](#across-nodes).

### Across nodes

Since 2026-12-17 (stages S10b and S10c) multi-node layer split and tensor parallelism run on
the shared runtime ([multi-node guide](../multi-node-inference.md)); before, they
ran on the previous engine's distributed adapter
([history](#multi-node-ggml_cuda)).

- **Layer split** (`--layer-split P` on every node): each node runs the whole-layer
  stages of its own layers as graphs, its first stage taking the previous node's
  hand-off (every hyper-connection stream, F32) and its last stage handing its rows
  to the next. A long prompt pipelines over every node's stages in chunks (the
  same chunks one process takes: 512 rows up to 3,072-row prompts, 1,024 above):
  each node works on its own chunk while the next node works on the one before,
  where a prompt step used to run through one node and then the other. Each node
  uploads the routed experts of its own layers at load, read straight from the
  model files.
- **Tensor parallelism** (`--tp T` on every node, `T x nodes` global ranks): each
  node's ranks run their shards as per-rank graphs, every partial summed over the
  node's ranks and then the nodes.
- **Serving** goes through the shared runtime's multi-node slot API: the driver
  mirrors each request's slot, steps and release to every node, and the nodes
  vote on the slots they hold after each change.

Two local nodes of two A40s each on one host (loopback peers; UD-Q3_K_XL; the
server; two ABBA rounds for the layer split, one for TP), against the
previous engine:

| Placement | Prefill ~512 | Prefill ~2K | Decode | Probe NLL ratio | Notes |
|---|---:|---:|---:|---:|---|
| `--layer-split 2` a node | 541 vs 550 tok/s (0.985x) | 1,140 vs 970 (1.18x) | 33.4 vs 32.3 (1.03x) | 1.0016 | greedy streams equal one process's `--layer-split 4`; ready in 13 s against 18; peak RSS 1.85 against 1.83 GB |
| `--tp 2` a node | 347 vs 170 (2.04x) | 394 vs 180 (2.18x) | 40.6 vs 19.8 (2.04x) | 0.986 | at `MAX_CONTEXT=4096`: the previous engine refuses `--tp` over these nodes at 20,480 (40.1 GiB of weights a rank) |

The time to the first token over the layer split (two ABBA rounds, 400 ms
between requests, against a bound of the previous engine's x 1.02 + 5 ms) is
957 against 982 ms for ~512-token prompts (0.97x) and 250 against 245 ms for
short ones (1.02x). Stage S10b left it at 1.03x and 1.10x: each node waited for
every stage's device work before it launched the next stage, and the node that
receives a hand-off traced its first stage only after the rows arrived, at the
clock of a core that had idled while the other node computed (stage S10c).

### Serving on the shared runtime

Each request owns a slot in the runtime's unified step: decode rows of any batch
width run in one step, and new prompts' chunks run beside them. This is
continuous batching on every switched backend, `cpu` included, where the previous
engine served one request at a time. C concurrent requests answer as each would
alone, up to near-ties on the GPU lanes. Memory is bounded by the runtime's
settings (`TS_SCHED_*`, `MAX_CONTEXT`, `KV_CACHE_DTYPE`, the device-memory
budget); `TS_GLM_PLAN_SLOTS` and `TS_GLM_SLOT_HEADROOM_MB` do not apply.

The KDA state cannot be rewound by position, so the prefix cache treats the
family as recurrent (class R): the radix tree keeps donated end states and
**prompt-end checkpoints**, which hold the state and the prompt's last logits.
An identical resend, and a turn whose client dropped the previous reply's
reasoning, reuse the previous prompt instead of prefilling it again; the previous
engine reused only the exact previous conversation state. Saved prefix-cache
files carry these checkpoints (format 5).

### Speculative decoding on GLM-5.3-Flash

Both drafters run through the runtime's shared speculative layer: the weight-free
n-gram drafter (`--spec --spec-type ngram`) and the checkpoint's own NextN (MTP)
head (`--spec`, with `--spec-type auto` or `draft-head`). The previous engine
built no NextN head (llama.cpp leaves it unimplemented too).

- **The NextN block loads only when the run drafts with it.** It is one MLA +
  288-expert layer: about 2-3% more weight memory, plus its own K = V latent and
  indexer rows in every slot (+9.1% KV a token). A load whose speculation does not
  use a per-token head skips its tensors and allocates none of its rows, so pass
  `--spec` on the command line before the model loads.
- **Verify and rejection.** The trunk verifies `[last, d1..dK]` in one batched
  step. The window keeps its rows' KDA inputs, and on a partial rejection the
  commit steps the kept rows again on the live state (the saved-input KDA
  commit), instead of snapshotting the ~150 MB of KDA state: 39 MiB a speculating
  slot on the real model, within 0.6-2.1% of the previous engine's memory at
  C = 4 from 512 to 32K tokens.
- **Window.** 3 rows by default, the runtime's rule for a recurrent trunk with a
  per-token drafter; `--spec-draft N` overrides it.
- **Exactness.** Speculative greedy equals plain greedy token for token on every
  Mac lane (`cpu`, `ggml_cpu`, `ggml_metal`, MLX; synthetic fixtures). On
  `ggml_cuda` a multi-row verify runs other kernels than a one-row decode, so a
  greedy stream can part at a near-tie; those streams are held to the previous
  engine's second arithmetic on the same lane, as frozen records (design decisions
  D33 and D40).
- **Prefix reuse.** Speculating requests go through the prefix cache: the NextN
  head's rows are part of the slot and its checkpoints, so a resent prompt resumes
  at its end.

### Vision

`--image`, multi-image prompts and multi-turn image sessions run the GLM-OCR ViT
from `mmproj-BF16.gguf` (projector type `glm5v`) as a variant of the Qwen-VL graph
tower (`QwenVLVisionTower.FromGlmOcr`) on every executor, `cpu` included (the
previous engine's managed path dropped images). The projected rows replace the
`<|image|>` placeholder rows; the text tower is NoPE, so image tokens need no
MRoPE bookkeeping. On four A40s the runtime's image answers equal the previous
engine's (4 of 4).

### MLX

`--backend mlx` is a new lane for this model (the previous engine refused it).
KDA runs on MLX's own vector-gate gated delta kernel. The lane is covered by
synthetic fixtures only: no published checkpoint fits a 48 GB Mac (UD-Q2_K_XL is
101 GiB). On M5, MLX's F32 products round to TF32, so its synthetic gates carry a
measured allowance (design §6.1).

### The previous engine (history)

Stage S11 (2026-12-17) deleted GLM-5.3-Flash's previous engine:

- the managed Flash path inside `GlmDsaModel` (KDA, the Sinkhorn
  hyper-connections, NoPE MLA, KDA snapshots, vision rows) and the legacy vision
  encoder `GlmNextVisionEncoder`;
- the Flash code and exports of the native whole-model executor
  (`ggml_ops_glm_dsa.cpp`): KDA, the hyper-connections, the pooled indexer,
  segmented tensor parallelism and its NCCL setup, the GLM multi-node pipeline,
  the KDA snapshot arena and the vision row override;
- the direct-CUDA engine (`GlmCudaEngine`, its kernels and their PTX);
- the hold list and the tests and validation tools that measured only that engine.

The native executor and `GlmDsaModel` stay for `glm-dsa`, and both refuse a
`glm5next` file. Nothing selects the previous engine any more: no option, switch
or environment variable, and the four variables only it read are startup errors
(see [Environment knobs](#environment-knobs)).

At the switch (stage S10, 2026-12-15) three lanes stayed on the previous engine
until the shared runtime passed their remaining checks. All three were released
before S11:

- **`--backend cuda`**, on the direct-CUDA engine, until its last check, the cold
  load, passed in stage S6c (D72: 1.038x the previous engine's, 16.63 s against
  16.02 s, within the 1.05x band, with a faster first request).
- **`--backend ggml_vulkan`**, on the native whole-model executor, for its greedy
  streams: the widest first parting from the previous engine's own record was
  0.5724 nat against 0.448, from router top-8 near-ties at layers 19-23 (gaps down
  to 5e-5; design D48, D69). On 2026-12-16 the user waived that difference and
  released the lane. Its other checks had passed: quality (NLL ratio 0.99934),
  decode, prefill at 2K and 8K, four concurrent requests, load time and VRAM, and
  the time to first token (0.955x the previous engine's at ~512 tokens, 1.000x on
  short prompts).
- **Multi-node `ggml_cuda`** (`--tp-node-id` / `--tp-peers`, layer split and
  tensor parallelism), until it had run on the runtime (design D56, D81). Its
  first run left the layer split's prompts 0.78-0.90x the previous engine's: a
  prompt step ran through one node and then the other. Stage S10b pipelined the
  prompt over the nodes' stages and had each node upload its experts at load;
  stage S10c stopped a step's host work waiting for each stage's device work and
  had a receiving node build its first stage before the hand-off arrived. Its
  checks, the time to the first token over the nodes included, passed on
  2026-12-17 (see [Across nodes](#across-nodes)).

The subsections below record how that engine worked.

#### The previous native executor on `ggml_vulkan` (history)

Until 2026-12-16 `--backend ggml_vulkan` ran GLM-5.3-Flash on the native
whole-model executor (`ggml_ops_glm_dsa.cpp`), which glm-dsa still runs on every
GGML backend. It ran GLM-5.3-Flash with GLM-5.2's plumbing: per-sequence native
slots, a shape-keyed graph cache, `--layer-split N`, `--n-cpu-moe`, image rows
from `GlmNextVisionEncoder` (one device-resident GGML graph) written into the
`<|image|>` rows, and a **fused batched decode**: one graph decoded one token for
each of 2-16 sequences, with per-token KDA recurrence, indexer scoring and
attention, while the projections, hyper-connections, router, experts and LM head
ran once over the batch (checked token for token against serial decode with
`benchmarks/ParityHarness --batched`, 3 sequences). Under `--tp` the batched
graph declined and concurrent requests decoded in turn.

Its local `--tp N` (1-8 GPUs) column-sharded KDA heads (each rank kept its own
conv tail and delta-net state) and MLA heads with a row-parallel `attn_output`,
split every routed expert's hidden rows (the router replicated), and left the
hyper-connections, pooled indexer, norms, dense layers, shared expert and
embedding unsharded; attention partials reduced before the nonlinear Sinkhorn
crossing. With the default full sharding, one rank per GPU, no CPU MoE or
tracing and native hyper-connection kernels, the ranks ran as concurrent
segmented graphs (routed-MoE partials reduced first, then every rank added its
replicated shared expert); CPU MoE, tracing, a partial shard mask, oversubscribed
ranks or a backend without native hyper-connection kernels used the combined
scheduler fallback, which added the shared expert once on rank 0. Stage S11
deleted the segmented graphs; `glm-dsa`'s `--tp` always ran on the combined
scheduler and is unchanged.

#### Multi-node `ggml_cuda`

Until 2026-12-17 GLM-5.3-Flash's multi-node loads ran on the previous engine (now
[across nodes](#across-nodes) on the shared runtime); glm-dsa never ran across
nodes and still refuses `--tp-node-id` / `--tp-peers`. On that engine
`--tp-node-id` and `--tp-peers` extended either mode across nodes on `ggml_cuda`.
Routed-expert shards used the global rank count, and cross-node reductions
completed before nonlinear hyper-connection operations. Distributed TP
replicated attention and its caches to preserve the complete head geometry and
avoid the numerical drift observed with sharded attention. Each rank graph ran
the CUDA backend's graph optimizer before allocation, as the layer-split
scheduler does: it registered the allocation dependencies of the fused MoE
weighted-sum, top-k router and shared-expert kernels. Without it the allocator
could alias those buffers, the fusions were skipped at run time, and ranks
computed slightly different arithmetic that top-8-of-288 routing amplified over
42 layers. On the UD-IQ3_XXS checkpoint across two nodes with two A40s each,
distributed TP reproduced distributed layer split bit for bit on all 521
full-vocabulary vectors of a 3,366-token prefill, 512-token chunked prefill, 256
decodes and refills. (`TS_GLM_TP_GRAPH_OPTIMIZE=0` turned that optimizer pass off
for comparison; it was removed in S11, see [Environment knobs](#environment-knobs).)
Distributed `--layer-split N` assigned whole layers to each node and transferred
the F32 hyper-connection residual between stages; KDA and pooled-DSA caches
stayed with their owning layers. Distributed serving used one mirrored text
sequence: media, speculation and sequence slots were unavailable, and
distributed TP refused the combined-scheduler configurations (CPU MoE, a
partial shard mask, tracing). The shared runtime has none of these limits; see
the [multi-node guide](../multi-node-inference.md).

#### The previous direct-CUDA engine (history)

Until stage S6c, `--backend cuda` ran GLM-5.3-Flash on `GlmCudaEngine`, which ran
`glm5next` without ggml inference: local whole-layer placement, sequence slots,
batched decode, CUDA graph capture and retained conversation state, with every
routed expert in VRAM. After S6c no host loaded it, and stage S11 deleted it with
its kernels (`tensorsharp_glm_kernels.cu` and its PTX) and its test suite. That
suite defined its numerical scope: a four-layer synthetic fixture with
production kernel widths, a 40-token prefill and six forced decode rows compared
with `ggml_cuda`, matching argmax and a normalized maximum error no greater than
2e-2. Those targeted contracts did not establish full-checkpoint parity, quality
or a speedup.

#### Speculation and rewinds on the previous engine

The previous engine drafted with n-gram only. Before a verify it copied every KDA
layer's conv tail and delta-net state into a device snapshot arena (~150 MB, one
arena per model), verified `[last, d1..dK]` with single-token arithmetic per row
(captured windows wider than eight rows split into bounded graphs), and on a
partial rejection restored the snapshot, rewound the slot and re-forwarded the
accepted prefix. The managed `cpu` path did the same with host arrays. A failed
capture left the live state untouched; a restore that failed partway marked only
that slot unusable until a checked reset succeeded. The runtime replaced the
snapshots with the saved-input KDA commit (see
[Speculative decoding on GLM-5.3-Flash](#speculative-decoding-on-glm-53-flash)).

A rewind that cannot be honoured still reaches the caller as a refusal:
`TryTruncateKVCache` returns false and the engine re-prefills instead of
reusing. `glm-dsa`'s native executor refuses a rewind past a slot's head, and
the runtime refuses a GLM-5.3-Flash rewind to anywhere but 0 or the head
(`GlmTruncateRefusalTests` covers both).

Dated records of this engine: the synthetic rollback and snapshot-boundary suites
(`Glm5NextSpeculativeRollbackTests`, `Glm5NextNativeSnapshotBoundaryTests`) ran
22/22 and then 26/26 on one A40 without skips,
`docs/validation/qualification-2026-09-16/glm5next-cuda-r4/README.md` (local
validation evidence, not committed); S11 deleted the snapshot-boundary suite and
ported the rollback suite to the runtime. On the IQ1_S checkpoint the corrected
verification width matched all 72 teacher-forced logit vectors, four rollbacks
included (two RTX PRO 4000 Blackwell, 29 CPU expert layers), and n-gram and plain
decoding agreed on text and image answers under `--layer-split 2` and `--tp 2`
(12/12 text requests, 6/6 image scenarios); matched CLI runs decoded at 4.14
tok/s with layer split and 3.90 with TP (context 2048, 28 CPU expert layers),
`docs/validation/model-matrix-20260927/glm53/SUMMARY.md` (local validation
evidence, not committed). These targeted checks did not establish a general
quality or throughput advantage.

### Measured

**The shared runtime against the previous engine (stages S3-S10, 2026-12).**
4x A40 (49,140 MiB each, ECC off, driver 595.112.07, CUDA 13.2), GLM-5.3-Flash
UD-Q3_K_XL (137.4 GiB), ggml `bb877c0c` unchanged, both arms on the same box in
ABBA order; the previous engine is `main` at 94e7ffdc.

Quality is the paired teacher-forced NLL over 4,608-token chunks; a lane passes
with |t| < 2 and |perplexity ratio − 1| <= 0.3%:

| Lane | Chunks | Runtime | Previous engine | Ratio | t | Result |
|---|---:|---:|---:|---:|---:|---|
| `ggml_cuda --layer-split 4` | 20 | 8.5798 | 8.5751 | 1.00055 | 0.39 | pass |
| `ggml_cuda --tp 4` | 20 | 8.578640 | 8.588917 | 0.998804 | −1.12 | pass |
| `ggml_cuda --tp 4 --n-cpu-moe 4` | 10 | 9.065288 | 9.048034 | 1.0019 | 0.68 | pass |
| `cuda --layer-split 4` | 20 | 8.6009 | 8.5868 | 1.00165 | 0.97 | pass |
| `ggml_vulkan --layer-split 4` | 5 | 8.1451 | 8.1506 | 0.99934 | −0.85 | pass (the lane's greedy streams waived by the user, 2026-12-16) |

Speed on `ggml_cuda --layer-split 4`, re-measured at S10 through the shipped server (`glm53flash-serving-bench.py`, one round,
the previous engine then the runtime) on a second 4x A40 box (46,068 MiB each, ECC on, the same driver and CUDA), tok/s unless
noted; S6's ABBA x 3 on the first box gave the same picture (prefill ~512 642 against 641, decode 36.45 against 35.28):

| Test | Runtime | Previous engine |
|---|---:|---:|
| decode, short prompt | 34.18 | 32.87 |
| time to first token, short prompt | 263 ms | 261 ms |
| prefill ~512 / 2K / 4K / 16K tokens | 591 / 1,149 / 1,441 / 1,595 | 604 / 758 / 750 / 649 |
| time to first token ~512 / 2K / 4K / 16K | 970 / 1,835 / 2,894 / 10,279 ms | 961 / 2,736 / 5,501 / 25,263 ms |
| decode after a 16K prompt | 23.72 | 22.03 |
| aggregate decode, C = 4 | 65.8 | 37.5 |
| n-gram (`--spec --spec-type ngram`), prompts that quote their input | 66.9 (98.6% accepted) | 38.6 (98.6% accepted) |
| NextN (`--spec`), free text / prompts that quote their input | 42.5 (56.6% accepted) / 61.3 (98.0%) | no NextN head |
| images answered correctly (of 4), time to first token | 4, 698 ms | 4, 3,040 ms |
| multi-turn reuse, turns 2 and 3 (tokens from the cache) | 2,176 / 2,192, 2,302 / 2,319 | 2,126 / 2,142, 0 / 2,248 |
| cold load, ready | 17.4 s | 26.8 s |

Speed with tensor parallelism (S8 records), tok/s, runtime against the previous
engine:

| Test | `--tp 4` | `--tp 4 --n-cpu-moe 4` |
|---|---:|---:|
| decode | 57.8 / 38.8 | 43.7 / 12.3 |
| prefill 2K tokens | 981 / 792 | 766 / 312 |
| prefill 16K tokens | 911 / 741 | 727 / 273 |
| aggregate decode, C = 4 | 86.6 / 32.2 | 64.6 / 10.7 |
| aggregate decode, C = 8 | 115.5 / 32.0 | not recorded |
| cold load | 28.8 s / 28.8 s | not recorded |

Host memory: under `--layer-split 4` the peak resident set is 2.60 GiB at load
against the previous engine's 2.05 (within the runtime's 1.5 GiB fixed-overhead
allowance) and 2.75 GiB while serving; under `--tp 4` it is 5.04 GiB while
serving, against a bound of 5.20. Open items: with host experts the serving
resident set is 14.6 GiB against 7.2, not yet attributed (stage S6c); multi-node
placements and `--tp 2 --n-cpu-moe 24` were not run. The Mac lanes (`cpu`,
`ggml_cpu`, `ggml_metal`, MLX) are covered by synthetic fixtures only.

**The previous engine against llama.cpp (2026-09 record).** 2× RTX PRO 6000
Blackwell (96 GB), GLM-5.3-Flash-UD-Q2_K_XL (101 GiB), layer split, flash
attention on, both engines at `n_ubatch` 2048, back to back in one session
(llama.cpp build 2e0e57f / PR #27754 via `llama-bench`; TensorSharp's native
executor via the parity harness `--bench`). The shared runtime has not been
measured on this box.

| test | llama.cpp | TensorSharp (previous engine) |
|---|---:|---:|
| pp2048 | **2070 t/s** | 2014 t/s |
| pp16384 | 1690 t/s | **1692 t/s** |
| pp32768 | **1483 t/s** | 1446 t/s |
| tg64 | 36.6 t/s | **73.5 t/s** |

Decode ran at **2.0× llama.cpp**; prefill was within a few percent either way
(the same MoE tile-padding economics as GLM-5.2 apply, so `TS_GLM_UBATCH=2048`
was the setting to keep for long prompts on that engine). Greedy replay of
llama.cpp goldens reproduced the 2741-token long-context record — the pooled
sparse-selection path — token for token; short records flip on Q2-quant
near-ties (llama.cpp's own top-2 margin at a flip point is ~0.13 logits with the
same candidate set).

### Chat format

GLM-5.3-Flash's template always reasons. Its system preamble accepts
`reasoning_effort: "low"` or `"high"` as `Reasoning Effort: Low` or `High`;
omitted effort and `"medium"` use `Max`, matching the published template.
The generation prompt always opens `<think>`, and past
turns keep their reasoning (`clear_thinking` defaults to false). Because the
prompt cannot turn reasoning off, `"think": false` only decides what the client
sees: the reply is parsed as reasoning up to `</think>` and only what follows is
the answer. Streaming clients still receive that reasoning as it is generated
(`reasoning_content` / `thinking` deltas, as for other always-reasoning
families). Because the block is always open, the thinking budget applies with
`"think": false` too (`PromptAlwaysOpensThinking`): at 75% of `max_tokens` the
host writes the hand-over sentence and `</think>`, and the answer follows. Before
2026-09-29 a `max_tokens` budget spent entirely inside the block ended with an
empty answer. A reply that starts as JSON and never closes the block (a
`response_format` grammar enforced from the first token) is the answer itself.
`response_format` with `"think": true` arms the JSON grammar after `</think>`.
Tool calls use the same XML element form as GLM-5.2. Images render as
`<|begin_of_image|><|image|><|end_of_image|>`, and the host expands
`<|image|>` to the merged-patch token count.

## Benchmark matrix

[`benchmark_config_glm53_qwen38.json`](../../benchmarks/engine_comparison/benchmark_config_glm53_qwen38.json)
registers `glm53` and `glm53-flash` (alongside Qwen3.8-Flash-Next) against
pinned Hugging Face revisions, with the observed shard sizes and the modality /
MTP facts above recorded per entry. All three models run on its `ggml_cuda_split`
backend, which passes `--layer-split N` (eight on that box) and pins that many
GPUs: whole-layer placement is the only placement in which a 236 GiB checkpoint
loads, and the only one in which GLM-5.3's NextN block loads. The llama.cpp column is
available for `glm53` only: the llama.cpp build on that host (ggml 0.23.0) has
`glm-dsa` in its arch table and `src/models/glm-dsa.cpp`, but the string
`glm5next` appears nowhere in its sources - so check for it before assuming a
reference column.
