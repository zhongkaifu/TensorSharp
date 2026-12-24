# Qwen native scale and graph-replay checks

The fixtures in `TensorSharp.GGML.Native/tests` use small deterministic F32
weights to test graph behavior without downloading a model. They run the real
native operators. They are correctness checks, not model-quality or performance
benchmarks.

Enable `TENSORSHARP_GGML_NATIVE_BUILD_TESTS` in the native CMake build, along with
the intended CUDA or Metal backend, then build `GgmlOpsDFlashScaleTest`. Run:

```sh
ctest --test-dir TensorSharp.GGML.Native/build --output-on-failure -R 'dflash-sidecar-scales'
```

The Qwen 3.5 slot-stable arena and its fixture (`GgmlOpsQwen35ArenaScaleTest`) were
removed with `Qwen35Model`. The shared decoder runtime's sidecar scales and batch-width
transitions are covered by the managed `Qwen35RuntimeTests` and
`SharedRuntimeConformanceTests` lanes on each GPU backend.

The DFlash fixture covers both DFlash versions, injection and eight-row draft
blocks, borrowed embedding/head scales, layer projections, dynamic convolution,
selector codebooks, ring-cache bytes, confidence, sampled IDs and replay. It also
warms an unscaled graph before the scaled call using the same weight pointers.
This verifies that scale values participate in graph-cache identity. Managed
`DFlashSidecarRowsTests` covers the per-op embedding and selector gather fallback
with actual Q8 blocks and non-unit sidecar scales.

The fixtures were developed against unchanged ggml revision
`da8e2a54b919557b816b1c2beb432ccb766f7ce0`. The CUDA matrix must pass with graph
capture enabled; disabling capture is a diagnostic control, not a passing
production validation.

## Programmatic dependent launch (PDL)

On Hopper and later (compute capability 9.0 and up) ggml-cuda starts a kernel while
the one before it still runs; the kernel waits on the device for that one's results.
TensorSharp leaves this on, as ggml does (`GGML_CUDA_PDL=0` turns it off).

From 2026-10-26 to 2026-12-24 TensorSharp set `GGML_CUDA_PDL=0` itself on compute
capability 12 devices: on an RTX 5090, with ggml `da8e2a54`, the captured 4-lane F32
case of the (since removed) Qwen 3.5 arena fixture gave wrong logits and recurrent
state, and turning PDL off restored exact results. The cause was not established. On an
RTX PRO 4000 Blackwell the same TensorSharp and ggml, built with CUDA 13.2, pass that
fixture in 5 of 5 runs with PDL on and in 5 of 5 with it off. ggml did have races of
this kind then: helpers of its vector flash-attention kernel (`flash_attn_ext_vec`) took
`__restrict__` pointers, and the compiler moved their loads of the query above the
kernel's wait, so the kernel could read a query its producer had not written yet
(ggml-org/llama.cpp#33384, fixed on 2026-12-02, in ggml v1.3.0). An RTX 5090 has not run
the fixture or a current build with PDL on; do so when one is available.

`eng/validation/cuda-pdl-scan.py LIBRARY` checks the machine code of a build: it lists
every kernel that can reach a load, store or atomic before its dependency wait. With
`--capture` it also checks Nsight Systems captures of a run: every kernel that started
before the one ahead of it had ended must be one that waits. The compiler decides which
loads move, so a pass holds for that build only: run both on `libGgmlOps.so` after a ggml
or CUDA toolkit update, and on the release build, whose toolkit (`release-binaries.yml`)
may differ from the one the tests ran with. Device qualification also runs
`GgmlCudaDependentLaunchTests` and the runtime's batched ggml_cuda lanes
(`SlotBatchesMatchEachSequenceAlone`, `ConcurrentRequestsAreBatched`).

Keep logs in ignored `artifacts/` or `docs/validation/`. A skipped backend (exit
77) is unavailable coverage, not a passing device test. Record the actual ggml
revision and device with each validation run.

The NVFP4 microbenchmarks alongside this file are independent experiments. Their
source headers contain build commands. They compare narrow MMVQ against padded
Q8 MMQ and a BF16 Tensor Core prototype, optionally linking an unmodified Velox
skinny-kernel object. Their synthetic matrices omit some production fused
projections, and BF16 changes activation rounding. They do not enable any
production kernel or establish end-to-end parity. In particular, the measured
Qwen3.8 GGUF artifacts had no sidecar scale tensors; the scale compatibility
changes cannot explain an improvement on those files.
