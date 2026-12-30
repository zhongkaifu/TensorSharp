# Multi-node layer splitting and tensor parallelism

Both execution modes use the same peer configuration. `--layer-split N` assigns
whole layers to N local GPUs on each node; `--tp N` shards supported weights
across N local ranks on each node. Node 0 owns tokenization, sampling and output.
Other nodes run `TensorSharp.Cli` as workers. Every node must use the same build,
model bytes, backend, mode, local degree and execution settings.

## Launch a layer pipeline

Start workers and then the driver. Replace the addresses with endpoints reachable
between every pair of nodes. These are TensorSharp peer ports, not the VMs'
SSH login ports. With SSH forwarding, use the corresponding forwarded peer
addresses and keep the tunnels alive until both processes exit. IPv6 endpoints
use `[address]:port`.

```bash
# Set the same context budget on every node; increase after checking GPU headroom.
export MAX_CONTEXT=2048

# Node 1: two local GPUs, worker
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
  --model /models/model.gguf --backend ggml_cuda --layer-split 2 \
  --tp-node-id 1 --tp-peers 10.0.0.10:9500,10.0.0.11:9500

# Node 0: two local GPUs, driver
printf '%s\n' 'Explain why the sky is blue.' > prompt.txt
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
  --model /models/model.gguf --backend ggml_cuda --layer-split 2 \
  --tp-node-id 0 --tp-peers 10.0.0.10:9500,10.0.0.11:9500 \
  --input prompt.txt --chat --max-tokens 128
```

For HTTP serving, replace the driver executable with
`TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll` and omit `--input` and `--chat`.
Workers still use the CLI. The server accepts only node 0 and requires a startup
model; changing a running distributed cluster's model/backend is refused.

Use `--layer-split 1` for one GPU on each of several nodes. With neither placement
mode configured, the default is one local GPU. `--tp-node-id` and `--tp-peers`
without an explicit layer selection retain their tensor-parallel meaning (one
tensor-parallel group spanning the nodes). With an explicit `--layer-split`, `--tp T`
makes each of the node's stages a T-GPU tensor-parallel group; see
[nodes with different GPU counts](#nodes-with-different-gpu-counts). Environment
equivalents are `TENSORSHARP_LAYER_SPLIT_DEGREE`, `TENSORSHARP_TP_DEGREE`,
`TENSORSHARP_TP_NODE_ID` and `TENSORSHARP_TP_PEERS`.

For DeepSeek V4.1, Qwen and GLM, select physical CUDA devices with `CUDA_VISIBLE_DEVICES`
before launching each process. The managed dense layer executor also supports
`TENSORSHARP_LAYER_SPLIT_DEVICES` for multi-GPU device ordinals. Model files and
all shards must be available on every node; each stage loads its owned weights.

## Nodes with different GPU counts

On the shared decoder runtime (Qwen 3.5 / 3.6 on cuda, ggml_cuda and ggml_vulkan;
Mistral 3 on ggml_cuda and ggml_vulkan), each node of a layer pipeline chooses its
own shape: `--layer-split P` local stages, each a tensor-parallel group of `--tp T`
GPUs (one GPU without `--tp`). A node with two GPUs can run one two-GPU stage next to
a node with one GPU:

```bash
# Node 1: one GPU, worker
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
  --model /models/model.gguf --backend cuda --layer-split 1 \
  --tp-node-id 1 --tp-peers 10.0.0.10:9500,10.0.0.11:9500

# Node 0: two GPUs as one tensor-parallel stage, driver
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
  --model /models/model.gguf --backend cuda --tp 2 --layer-split 1 \
  --tp-node-id 0 --tp-peers 10.0.0.10:9500,10.0.0.11:9500 \
  --input prompt.txt --chat --max-tokens 128
```

At startup the nodes exchange their shapes and the total memory of their CUDA GPUs
(in whole GiB; on ggml_vulkan every GPU counts alike), and every node derives the
same plan: each node owns layers in proportion to its capacity, every stage at least
one layer, and a node splits its share evenly over its own stages. Each node prints
the layers it owns. Nodes of the same shape but different memory are also weighted.
Tensor-parallel stages reduce within their node; only the activation crosses the
network, as in any layer pipeline. Every stage's `--tp` must divide the model's
attention, KV and recurrent head counts and FFN width.

Other stage executors (Qwen 3.8 Flash Next) need the same
`--layer-split` and no `--tp` on every node, and refuse other shapes at load.

## Launch tensor parallelism

Use the same worker/driver commands and peer list, replacing `--layer-split 2`
with `--tp 2` on every node. Two nodes then provide four global TP ranks.
Restart both processes when changing modes. The local GPU count must match on
every node; the model's quantization layout must support the global rank count.
For example, Qwen checks complete output-row tiles, while distributed GLM checks
expert quantization-block boundaries before execution.

For Qwen3.8-Flash-Next, point `--model` at the first GGUF shard, for example
`Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`. For GLM-5.3-Flash use the
matching first shard, for example
`GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf`. These filenames identify formats,
not a guarantee that a particular device or context has enough memory. Keep all
sibling shards together on both nodes. DeepSeek V4.1 Flash 1017 uses the same
commands with its first shard, on `ggml_cuda`; see the [DeepSeek settings](models/deepseek41.md#multi-gpu-and-multi-node).

Use the same explicit `--kv-cache-dtype f16 --n-cpu-moe 0` on both nodes for a
matched GPU comparison. Sparse host-mapped tables such as Qwen PLE and DeepSeek
Engram remain host-backed with zero CPU expert offload. GLM-5.3-Flash's
distributed TP (on the shared decoder runtime since 2026-12-17) runs each node's
ranks as per-rank graphs, its shards those of the global rank count, every
partial summed over the node's ranks and then over the nodes. Its previous engine
replicated attention on every rank, so with `UD-Q3_K_XL` it refused `--tp 2` on
each of two 46 GB A40 nodes at a 20,480-token context, where the runtime loads.
Qwen distributed TP retains attention and recurrence on each rank and shards
the FFN output rows. It exchanges larger exact F32 activation gathers to retain
the local arithmetic, so network costs can dominate decode.

## Supported stage executors

| Family | Multi-node layer backend | State and limits |
| --- | --- | --- |
| DeepSeek V4.1 Flash, including 1017 | `ggml_cuda` | The shared decoder runtime (`DeepSeek41RuntimeModel`), each node's stages as whole-forward graphs ([graph families](#graph-families-on-the-shared-decoder-runtime)): stages transfer every hyper-connection stream, the delayed gate, a crossing index group's queries and the newly written rows of shared KV sources. Layer split, tensor parallelism and the hybrid; YOCO, vision and DSpark work across a layer split, and DSpark is refused across multi-node tensor parallelism ([card](models/deepseek41.md#multi-gpu-and-multi-node)). |
| Qwen3.8 Flash Next (`qwen4exp`) | `ggml_cuda` | The shared decoder runtime (`Qwen4ExpRuntimeModel`), each node's stages as whole-forward graphs ([graph families](#graph-families-on-the-shared-decoder-runtime)): stages transfer the complete hyper-connection residual (every stream). GDN recurrence, convolution, PLE and QSA state stay with their owning layers. The same `--layer-split` on every node and no `--tp` within a stage (the local hybrid is `--tp T --layer-split P` on one machine). Its MTP head is refused across nodes ([graph families](#graph-families-on-the-shared-decoder-runtime)). |
| GLM-5.3-Flash (`glm5next` / `glm5-next`) | `ggml_cuda` | The shared decoder runtime (`Glm5NextRuntimeModel`, since 2026-12-17; before, the previous engine's native stages, deleted in stage S11), each node's stages as whole-forward graphs ([graph families](#graph-families-on-the-shared-decoder-runtime)): stages transfer every hyper-connection stream; KDA recurrence and pooled DSA/MLA caches stay with their owning layers. A long prompt pipelines over every node's stages in chunks, and each node uploads its own layers' routed experts at load. Layer split and tensor parallelism; older `glm-dsa` variants remain local ([card](models/glm.md#across-nodes)). |
| Mistral 5 (`nemochonk`) | `ggml_cuda` | The shared decoder runtime (`NemoChonkRuntimeModel`), each node's stages as whole-forward graphs ([graph families](#graph-families-on-the-shared-decoder-runtime)): stages transfer the three residual streams; delta-product states, conv windows, K/V and indexer rows stay with their owning layers. Layer split and tensor parallelism (two ranks a node or more). Tested between processes of one machine on synthetic checkpoints, not over a network ([card](models/mistral5.md#not-tested)). |
| Mistral 3 dense text tower | `ggml_cuda`, `ggml_vulkan` | Shared dense pipeline transfers F32 hidden activations. Each node loads only its layer weights/KV state; the first stage embeds and the last stage computes logits. Nodes may differ in GPU count and `--tp`. |
| Qwen 3.5 / 3.6 (`qwen35`, `qwen35moe`) | `cuda`, `ggml_cuda`, `ggml_vulkan` | The shared decoder runtime: F32 hidden activations cross nodes; GDN recurrent and convolution state and the KV cache stay with their owning layers. Nodes may differ in GPU count and `--tp`. Requests run one at a time (no batched forward across nodes). Speculative decoding (the checkpoint's MTP head, a `--draft-model` DFlash/DFlash2 drafter, n-gram) drafts on node 0; see [speculative decoding across nodes](#speculative-decoding-across-nodes). |

The transport, ownership plan and dense-stage execution are independent of model
names. Architecture descriptors explicitly opt in after implementing their full
boundary state. Other families are refused before GPU allocation or network
connection; support for a local layer split alone does not imply cross-node
support. Backend availability is distinct from measured device/model coverage.

By default node 0, which tokenizes and samples, runs the **last** pipeline
stage and node 1 the first; with more nodes the order continues 1, 2, ..., N-1, 0.
Every worker receives each forward's tokens with its control message, so the
first stage can embed them, while the output projection runs where its logits
are consumed. A full-vocabulary F32 vector (about 1 MB for Qwen3.8 Flash Next)
therefore never crosses the network; only the stage boundary state does. Set
`TENSORSHARP_LAYER_SPLIT_DRIVER_STAGE=first` on every node for the previous
order, in which the last node returns logits to node 0. Nodes must agree; the
setting is part of the startup configuration check.

Placement balances estimated resident bytes while keeping each node's layers
contiguous and assigning at least one layer to every selected GPU. The dense
pipeline accounts for layer weights and embedding/output endpoints; the shared
decoder runtime balances whole layers by resident weight bytes, where a host-only
weight (host-served experts, DeepSeek V4.1's host-gathered Engram table) weighs
nothing. This avoids the large memory imbalance that equal layer counts can
produce in models with differently sized layers. Estimates do not guarantee a
fit on heterogeneous GPUs: runtime buffers and other device allocations still
require headroom. New architecture adapters must account for their own replicated
weights and boundary state.

Distributed requests of per-op stage executors use serialized forward/refill/reset/truncate
controls. Paged multi-sequence batching and KV snapshots that bypass those
controls are disabled for these stage executors (graph families mirror their
per-request slot operations instead; see [graph families](#graph-families-on-the-shared-decoder-runtime)). Layer splitting increases
aggregate model capacity. Each token still traverses the stages in order, so
more devices need not make single-request decode faster.

### Graph families on the shared decoder runtime

A family that runs only as whole-forward graphs on the shared decoder runtime (DeepSeek V4.1 Flash's runtime family,
gpt-oss, Qwen3.8 Flash Next) runs each node's stages as graphs. The launch is the same: `--layer-split` (and
`--tp` for nodes whose stages are tensor-parallel groups) with `--tp-node-id` and `--tp-peers` on every node, workers
first. Every node runs the driver's forward calls, so it takes the steps one process takes; a node boundary carries what a
stage boundary carries on one machine: the residual stream (every hyper-connection stream), the family's stage carry
(DeepSeek V4.1: the delayed gate and a crossing index group's queries) and its stage extra (DeepSeek V4.1: the newly written
rows of shared KV sources for the later nodes' copies). DeepSeek V4.1's bounded replay (YOCO) cuts on the node that holds
its replay layer. Images: the driver encodes them and the node that embeds receives the rows; give every node
`--mmproj` where a family reads the companion on its own layers (DeepSeek V4.1's visual router biases).

Such a node also serves the server's concurrent requests and its prefix cache: node 0 mirrors every per-request slot
operation (slots, batched steps, releases, the prefix cache's retentions and adoptions) to the other nodes, and the nodes
check after each structural one that they hold the same slots; a node whose own memory forced an eviction stops the group
with that reason. Checkpoint files and greedy-id heads are off across nodes.

Speculative decoding runs across the nodes of such a layer split: the drafter (DeepSeek V4.1's DSpark, a DFlash drafter)
attaches on node 0 from its `--draft-model`, and node 0 runs the last stage, which must hold every layer the drafter reads.
Before the layer plan the nodes agree on what node 0 was given (the drafter's target layers and its bytes), so every node
places the layers alike: no stage starts after the drafter's first target, and the drafter's weights count on the head's
stage. Each verify window and each speculating prompt runs as graphs on every node, the drafter's features and its ring on
node 0; the server's batched verify and its commit are mirrored to the nodes as slot operations. Greedy speculation matches
plain greedy decoding (the synthetic DeepSeek V4.1 checkpoints on the managed executor, over single-rank nodes and the
multi-node hybrid, alone and three requests at once). A
trunk draft layer (an MTP head) is refused across graph nodes, as is speculation across multi-node tensor parallelism.

Multi-node tensor parallelism (`--tp T` with `--tp-node-id`/`--tp-peers`, no `--layer-split`) runs such a family as per-rank
graphs: each node's ranks hold their shards of the global degree, and every reduction sums the node's ranks, then the
nodes in node order. On `ggml_cuda` the ranked run sums its local ranks' exchange, hands that sum to the nodes' reduction
and writes the result back before any rank reads it (TensorSharp's own native entry point; ggml is unchanged); the managed
executor (`--backend cpu`, a correctness path) reduces through the distributed group. Every node needs at least two ranks.

### Speculative decoding across nodes

On the shared decoder runtime (Qwen 3.5 / 3.6, Qwen3.8 dense) a pipeline speculates
as one device does: `--spec` uses the checkpoint's MTP head, `--draft-model` attaches a
DFlash / DFlash2 drafter, and `--spec-type ngram` drafts from the context. The drafter,
the head and the sampler run on node 0, which runs the last stage (the default order;
`TENSORSHARP_LAYER_SPLIT_DRIVER_STAGE=first` refuses speculation with that reason):
the MTP layer is placed with the last decoder layer, and only node 0 needs the
`--draft-model` file. Each verify window is mirrored to every node, which runs its
layers over the window's rows while its recurrent states keep the state before the
window; the accepted count and the cache rewind are mirrored after it, and a node
whose window was cut runs its recurrence again over the accepted rows. A DFlash
drafter's target-layer rows come to node 0 from the nodes that run those layers
(for the prompt too, so a long prompt moves several hundred MB of features).
Streams match plain greedy decoding on one device, up to the near-ties a stage's
`--tp` rounding can flip.

Measured with Qwen3.8-27B UD-IQ3_XXS over two nodes (an RTX A5000 driver and an RTX
2000 Ada worker, peers relayed through SSH, so each token pays a network round trip),
32 greedy tokens: plain decode 12.8 s after a short prompt and 15.7 s after a 3.6K-token
one; MTP 9.3 s and 14.4 s (55% / 33% accepted); DFlash2 9.2 s and 8.3 s (52% / 84%).

## Adding a model family

`ILayerSplitGroup` supplies ordered, lossless point-to-point transfers independently
of tensor sharding. `LayerSplitPlan` supplies contiguous ownership and weighted
partitioning. Dense adapters can use `ModelBase.ConfigureLayerPlacement` and
`ForwardLayerPipeline`, route weights and KV allocations through the selected
layer allocator, and leave embedding/output work at the endpoints. Mistral 3 is
the complete managed example. On the shared runtime, DeepSeek V4.1's stage carry
and stage extra show a boundary containing more than hidden activations.

An adapter must transfer every state value needed by later stages, retain cache
ownership across refill/reset/truncate, and agree on numerical settings before
loading stage weights. Enable the architecture descriptor only after testing
those operations against an unsplit control. In particular, a family with
cross-layer attention, recurrent state or delayed residuals cannot safely reuse
a hidden-activation-only boundary without accounting for that extra state.

## Transport and tuning

TP and layer splitting share persistent TCP connections with `TCP_NODELAY`,
keepalive, a versioned mesh handshake and mode/degree agreement. Tensor frames
transfer lossless 32-bit words directly into destination buffers; frames up to
64 KiB are written with their header in one write. Stage transfers perform no
floating-point reduction or compression.

Cross-node all-reduce defaults to a **symmetric** exchange: every node sends its
contribution to every peer and sums in node order, `((v0 + v1) + v2) + ...`. Each
node therefore waits one one-way latency instead of the round trip through
node 0 that the `star` algorithm needs, and every node computes bit-identical
results, equal to the star's. Payloads up to `TENSORSHARP_TP_SYMMETRIC_INLINE_BYTES`
are written before receiving; larger ones are written on a separate thread so
that two nodes writing large frames at the same time cannot deadlock. Wire
protocol 3 carries the algorithm and limit in the handshake, so a mismatched
node is refused at connection time.

Incorrect frame lengths/types, incomplete reads, timeouts and configuration
mismatches fail the operation. Transport failures close the mesh so peers cannot
continue consuming a partially read tensor. Every node must run the same wire
protocol version; restart the whole cluster when updating binaries.
Startup also checks the model's execution settings and the resolved warmup
schedule. Use the same `TS_PREFILL_WARMUP` and `TS_PREFILL_WARMUP_LEN` settings on
every node. Mistral selects its default KV precision from the entire checkpoint
before filtering stage weights, so mixed-precision layers keep the same cache
precision on every node.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS` | `120` | Bound connection setup, inbound accepts and handshakes. |
| `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS` | `300` | Bound socket reads and writes. Include the time a peer spends computing before its next transfer. |
| `TENSORSHARP_TP_OPERATION_TIMEOUT_SECONDS` | Receive timeout (`300` by default) | Deadline for one complete activation, broadcast-data or reduction frame, including heartbeats and partial transfers. Increase for long forwards. Idle worker controls and load barriers are exempt; their socket inactivity timeout still applies. |
| `TENSORSHARP_TP_SOCKET_BUFFER_BYTES` | OS default | Optional send/receive buffer budget, minimum 4096 bytes. Measure the route before overriding OS tuning. |
| `TENSORSHARP_TP_ALLREDUCE` | `symmetric` | Cross-node all-reduce: `symmetric` or `star`. Both give the same bits; every node must use the same value. |
| `TENSORSHARP_TP_SYMMETRIC_INLINE_BYTES` | `32768` | Largest symmetric payload written before receiving. Keep it below the socket buffering between the nodes; every node must use the same value. |
| `TENSORSHARP_LAYER_SPLIT_DRIVER_STAGE` | `last` | Pipeline stage node 0 runs: `last` keeps logits local, `first` restores the previous order. |

### Measured on two SSH-connected nodes (2026-10-28)

The Qwen3.8 Flash Next rows below were measured on the removed `Qwen4ExpModel` and its native spans;
the shared runtime that replaced it has not been measured across nodes. The GLM-5.3-Flash rows were measured
on its previous engine's native stages, deleted in stage S11 (2026-12-17); its runtime figures across nodes are on
the [GLM card](models/glm.md#across-nodes).

Two RunPod pods with three A40s each, reachable only through SSH (about 0.5 ms
TCP round trip), F16 KV, no CPU expert offload, 512-token random prefill and
128 decoded tokens, medians of runs 2-4. "Previous" is the earlier transport
(star all-reduce, logits returned from the last node) over an `ssh -N` chacha20
forward; "current" is the symmetric all-reduce, driver-last stage order and the
interactive aes128-gcm forward. Same-day runs on the same pods and weights:

| Model, mode (2 nodes x 2 GPUs) | Prefill tok/s previous -> current | Decode tok/s previous -> current |
| --- | --- | --- |
| Qwen3.8 Flash Next UD-Q4_K_XL, layer split | 838 -> 834 | 26.8 -> 39.5 |
| Qwen3.8 Flash Next, layer split, 2048-token prefill | 1157 -> 1222 | 22.9 -> 33.4 |
| Qwen3.8 Flash Next, tensor parallel (median of 3 -> 7 sets) | 68.2 -> 107.3 | 3.7 -> 8.2 |
| GLM-5.3-Flash UD-IQ3_XXS, layer split | 398 -> 410 | 24.6 -> 33.1 |
| GLM-5.3-Flash, tensor parallel | 43.1 -> 71.5 | 2.7 -> 6.0 |

Tensor-parallel results over this tunnel vary from set to set (Qwen decode
7.9-10.5 tok/s across the seven current sets, 3.7-3.8 across the three previous
ones), so that row reports the median of the per-set medians. Layer split with
three GPUs per node (Qwen, 874 / 38.6 tok/s) adds capacity, not single-stream
speed. Tensor parallelism stays far below layer split on a
route like this: every decoded token still needs one cross-node collective per
sharded projection (96 for Qwen, 84 for GLM). Distributed layer split and tensor
parallelism produced bit-identical full-vocabulary logits for both models on a
3,400-token teacher-forced probe. These figures qualify this route only.

On the native engine removed in stage S11, DeepSeek V4.1 Flash 1017 (UD-IQ2_XXS, 300.5 GB) was measured on a second pair of
pods (two A40s each, 100 GB container limit, network model storage) with
`--n-cpu-moe 0`: layer split 163-179 prefill / 25.2-25.9 decode tok/s at 2,048
random tokens, TP 56-58 / 9.4-9.7 with exact prefill (139 / 9.2 with the default
YOCO replay). Cold host-mapped Engram reads, not the network, bound layer split
there. Both placements gave bit-identical logits, also on a 23,357-token probe. The shared runtime's multi-node
placements were validated as two processes on one four-GPU machine over loopback, bit for bit against one process; see
[DeepSeek V4.1](models/deepseek41.md#multi-gpu-and-multi-node).

Peer sockets have no built-in authentication or encryption. Use trusted private
networking or authenticated tunnels.

When only SSH reaches the peers, `eng/validation/multinode-ssh-tunnel.sh` opens the
forward from node 0. It runs the forward inside an interactive session
(`ssh -tt ... sleep infinity`) with `ObscureKeystrokeTiming=no`. OpenSSH sets
`TCP_NODELAY` on its own connection only for interactive sessions, at both
ends; a forward-only `ssh -N` session can hold small frames behind Nagle's
algorithm, and OpenSSH 9.5+ otherwise quantizes interactive traffic to 20 ms.
Every decode collective is a small frame, so this choice matters more than the
cipher for tensor parallelism; the cipher matters for large prefill transfers. A tunnel's latency and encryption cost are
part of the measured deployment; results on it do not qualify RDMA, GPUDirect or
a low-latency fabric. Compare small decode collectives and large prefill payloads
separately using `eng/validation/DistributedTransportProbe`.

## Reproducible validation

Keep ggml upstream unchanged. Record its commit and clean status, both nodes'
source/binary hashes, topology, RAM limits, model revision and full shard hashes,
route, execution settings and competing workloads. Verify weights before timing.
Use `eng/validation/capture-multinode-environment.py` for host evidence.

`eng/validation/DeepSeek41DistributedProbe` accepts either placement mode and
records complete finite logits for fixed-token full/chunked prefill, decode,
refill and resets. Compare local and distributed runs with
`eng/validation/compare-deepseek41-distributed.py`. Synthetic fixtures test numerical plumbing; they
do not establish checkpoint language quality.

The same managed probe accepts Qwen and GLM through the public model factory.
Generate deterministic mixed-attention fixtures with
[`QwenDistributedFixture`](../eng/validation/QwenDistributedFixture/README.md)
and [`GlmDistributedFixture`](../eng/validation/GlmDistributedFixture/README.md).
Their instructions cover unsplit controls, stage ownership and global TP ranks.
For real sparse-attention checkpoints, also compare a sufficiently long token
stream to activate sparse selection; a short prompt does not exercise that path.

Tools for running such a campaign live in `eng/validation/`:

- `run-multinode-case.py` drives one case (CLI benchmark, numeric probe or HTTP
  server) over SSH: workers first, then the driver, with runtime hashes, exit
  codes and parsed metrics in `summary.json`. `--collect-exclude '*.f32'` leaves
  large probe vectors on the nodes and records their hashes.
- `compare-distributed-quality.py` scores two probe runs by next-token
  perplexity, KL divergence and top-1 agreement, and flags a run that disagrees
  with itself across its prefill/chunk/refill phases. Use it where two placements
  are not expected to be bit-identical; compare bit-identical ones exactly.
- `run-http-quality-suite.sh` runs the answer, structured-output and tool-call
  HTTP checks; pass it as the orchestrator's `--server-command`.
- `stage-gguf-local.py` copies only the tensors a node reads (`--layers` for a
  layer-split stage, `--rows` for tensor-parallel expert slices) from the pinned
  Hugging Face files into same-size sparse local files, verifying every shard's
  SHA-256 while streaming. Use it when model storage is a slow network
  filesystem; `--plan` previews the selection.
- `warm-gguf-tensors.py` reads host-mapped tables (Qwen PLE, DeepSeek per-layer
  embeddings) into the page cache before timing.

For the full 1017 checkpoint, also run text/JSON/tool workflows and sustained
decode with matched prompts, contexts, precision and token budgets. Exclude
warmup, retain at least three measured repetitions and compare matched local
controls. Report failures, skipped configurations, host paging and short-output
limits. Generated logs/reports belong in ignored `artifacts/` or
`docs/validation/`; reusable tools belong in `eng/`.
