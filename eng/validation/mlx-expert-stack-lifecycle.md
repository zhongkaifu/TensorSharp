# MLX expert stack lifetime validation

PR #437 made the shared runtime preload repacked expert stacks as one device
copy per stack. The model owns these resident copies; a retained/shared
`BackendSession` owns the allocator. A model must retire its own cache keys
without clearing another model's weights or KV state. MLX keys the resident
copies by device, and every backend session's allocator shares them, so a
session's allocator clears the device only when it is the device's last live
one. A standalone `MlxAllocator` (a tool's, a test's) still clears the device.

`StackedExpertWeights.CacheKey` is independent of its host `Data` address:
the loader can release a copied stack's GGUF mapping while that model still
runs, allowing another model to reuse the address. Both eager and lazy stack
paths must use the same stable key for registration, execution, and retirement.

## Managed regression lane

The regular PR CPU correctness lane includes `ModelWeightLifetimeTests`.
These tests exercise the real `ModelBase.Dispose` with an observable resident
cache and the actual offload registry. They cover owner-only eviction, stable
identity, lazy stacks, primary-allocator TP shards, aliases, partial-load cleanup, synchronization failure
and retry, and exactly one session-reference release. One test loads real
synthetic CPU decoders, prefills a conversation, and continues eight one-token
decode steps across a peer's disposal without resetting the survivor's KV.

These tests do not establish MLX hardware correctness or throughput.

## Required Apple Silicon run

Use a real Apple Silicon machine with the repository's pinned native
dependencies available. Start a fresh test process with expert offload disabled:
the Gemma test specifically exercises the eager stack path, and the offload
setting is latched once per process.

Run from the repository root in Bash. Use a new evidence directory for every
invocation, record the tested revision and environment, and stop if the test
process fails before inspecting its TRX:

```bash
set -euo pipefail
mkdir -p artifacts
mlx_evidence_dir=$(mktemp -d artifacts/mlx-stack-lifetime.XXXXXX)
git rev-parse HEAD > "$mlx_evidence_dir/commit.txt"
git status --porcelain > "$mlx_evidence_dir/worktree.txt"
git diff HEAD > "$mlx_evidence_dir/working-tree.patch"
uname -sm > "$mlx_evidence_dir/platform.txt"
dotnet --info > "$mlx_evidence_dir/dotnet.txt"
cp TensorSharp.Backends.MLX/Native/MLX_C_VERSION "$mlx_evidence_dir/MLX_C_VERSION"
TS_MLX_EXPERT_OFFLOAD_MB=0 dotnet test \
  InferenceWeb.Tests/InferenceWeb.Tests.csproj \
  --filter 'FullyQualifiedName~MlxExpertStackLifetimeTests' \
  --logger 'trx;LogFileName=mlx-stack-lifetime.trx' \
  --results-directory "$mlx_evidence_dir" \
  2>&1 | tee "$mlx_evidence_dir/test.log"

python3 eng/validation/verify-mlx-stack-lifetime.py \
  "$mlx_evidence_dir/mlx-stack-lifetime.trx"
```

The verifier requires all five native tests to be present exactly once and
pass. Missing tests, skipped tests, duplicate results, failures, or incomplete
TRX counters fail the gate. A successful `dotnet test` exit code alone is not
hardware evidence: the native attributes skip when MLX is unavailable.

The five tests cover:

- **Real Gemma MoE loader and decoder:** compare a four-token prefill and eight
  one-token decode steps with an independent baseline. Unload its peer after
  KV state exists, then load/unload three more peers while the survivor keeps
  decoding without a reset. Check that its stacks remain resident before each
  subsequent forward, so an accidental global flush cannot hide behind reloads.
- **Deterministic address reuse:** two live stacks with the same address and
  shape but different Q4_0 contents must produce different products. Unloading
  the first must preserve the second's existing resident copy.
- **Lazy IQ4_NL stacks (enabled by PR #439):** the first batched product uploads
  the raw stack. Warm products use `hostData=0`, proving the cache is reused
  without another upload. Retiring a model makes its key miss while the peer's
  key still works. Aligned host blocks outlive retirement and synchronization.
- **Models on sessions of their own (as the hosts load them):** every MLX
  session allocator of a device shares the device's resident weights. A Gemma MoE
  conversation keeps decoding, bit for bit, while another model on its own
  session is loaded, run and disposed twice; its stacks stay resident and the
  other model's are gone before its next step. Retiring a session used to
  clear the whole device, and the kept model's next step then failed: its
  preloaded weights had given their host bytes back.
- **The device's last session allocator clears it:** a copy survives the
  first of two session allocators' disposal (twice) and still computes; the
  second one, when no other session allocator of the process is live, drops it.

The regular PR workflow currently excludes `Requires=Mlx`. Keep the native
validation status explicitly pending until the commands above pass on actual
hardware. A hosted macOS build or a managed provider substitute is insufficient.

## Performance check on the same machine

The fix retains the one-copy expert-stack preload and existing gathered/kernel
paths. It adds no synchronization or cache scan to a token step: the new stream
barrier runs at model retirement. The native regressions also check that warm
resident entries survive peer unloads and can be reused without host data.

To measure throughput, use separate base/head builds on the same Apple Silicon
machine and the same GGUF. Keep offload settings, context, precision, and power
conditions identical. Warm up each build, alternate repeated base/head runs,
and retain all samples rather than comparing a single run. For example, use
the existing CLI benchmark with the same arguments on each build:

```bash
dotnet run --project TensorSharp.Cli -c Release -- \
  --model /path/to/model.gguf --backend mlx \
  --benchmark --bench-prefill 512 --bench-decode 128 \
  --bench-runs 3 --bench-fixed-tokens
```

Report prefill throughput, decode throughput, and load/unload latency separately.
Retirement can wait for previously submitted stream work; token throughput
must not be inferred from unload duration. Compare synchronized active memory
and retained cache identities across repeated load/unload cycles. Allocator
cache bytes and process RSS alone do not measure live model-owned weights.

This gate covers models sharing one session, and models on sessions of their
own, on the current single MLX device. Actual expert-offload LRU behavior and
CUDA tensor/pipeline parallel ownership need their own hardware validation.

For real models, `eng/lfm3/MultiModelUnload` runs the same check end to end
(`MultiModelUnload KEPT OTHER mlx`): KEPT's every step must equal an
uninterrupted run while OTHER, on its own session, is loaded and disposed.
