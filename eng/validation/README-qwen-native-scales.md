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
That is right only if no kernel reads such a result above its wait, and which loads end
up there is the CUDA compiler's choice. On compute capability 12 the compiler that built
the library therefore decides (`keeps_cuda_dependent_launch` in
`TensorSharp.GGML.Native/ggml_ops_cuda_launch_policy.h`); no TensorSharp option changes it:

| Kernels | PDL | Checked |
|---|---|---|
| sm_120 (compute capability 12.0) built with CUDA 13.0, 13.2 or 13.4 | on, ggml's default | yes, with ggml v1.3.0 on an RTX PRO 4000 Blackwell: the machine code and `GgmlCudaDependentLaunchTests` for nvcc 13.0.88, 13.2.86 and 13.4.92 (CUDA 13.4.3, which builds the release packages), the runtime's lanes for the last two, the captures for 13.2.86. With ggml v1.4.0: the machine code for the same three compilers, no device run |
| sm_120 built with any other version, or compiled by the driver because the library has no sm_120 machine code | off: the library sets `GGML_CUDA_PDL=0` and says so in a startup line | **no** |
| sm_121 (compute capability 12.1, GB10), any version | off, likewise | **no** |

ggml's own `GGML_CUDA_PDL`, when it is set before the start, still wins; that is how a
build that is not checked gets tested. Other architectures keep ggml's default: on for
sm_90 (Hopper), whose machine code from nvcc 13.4.92 passes step 1 below too (no Hopper
device was tested), and never on for kernels compiled for less than compute capability 9.0.

To check another compiler, for every library it builds that will be used (the release has
one for Linux and one for Windows; `release-binaries.yml` runs step 1 on both and stops if
a kernel fails it):

1. `eng/validation/cuda-pdl-scan.py libGgmlOps.so --arch sm_120 --allow mul_mat_q_few` reads
   the machine code (it needs `cuobjdump` and `nvdisasm`, about five minutes) and lists every
   kernel that can reach a load, store or atomic before its wait.
   (`mul_mat_q_few` loads its weights early on purpose; no kernel writes them.)
2. On a device of that compute capability, run `GgmlCudaDependentLaunchTests` and the runtime's
   batched ggml_cuda lanes (`SlotBatchesMatchEachSequenceAlone`, `ConcurrentRequestsAreBatched`)
   with `GGML_CUDA_PDL=1`.
3. Optional: `cuda-pdl-scan.py --capture` on Nsight Systems captures of a run. Every kernel
   that started before the one ahead of it had ended must be one that waits.
4. Add the version to `keeps_cuda_dependent_launch` and to the table in
   `tests/cuda_launch_policy_test.cpp`.

A pass holds for that compiler and that ggml: repeat the check after an update of either.
For ggml v1.4.0 (`f60c9ab3`) only step 1 has been repeated. It lists 44 kernels for each of the
three compilers, all of them `mul_mat_q_few`, among 7,609 (nvcc 13.0.88), 7,607 (13.2.86) and
7,609 (13.4.92) sm_120 kernels, of which 4,082, 4,082 and 4,084 wait. Steps 2 and 3 are still to
be done on a Blackwell GPU.
The `cuda-launch-policy-*` CTests pin the version table and need no GPU;
`cuda-launch-policy-device-*` check what the real backend starts with.

Why the policy exists: on an RTX 5090, a build with CUDA 13.4 and ggml `da8e2a54`
(2026-10-26) gave wrong logits and recurrent state in the captured 4-lane F32 case of the
(since removed) Qwen 3.5 arena fixture, and turning PDL off restored exact results. The
cause was not established. The same TensorSharp and ggml, built with CUDA 13.0, 13.2 or 13.4,
pass that fixture on an RTX PRO 4000 Blackwell in 5 of 5 runs with PDL on and in 5 of 5 with it off.
ggml did have races of this kind then: helpers of its vector flash-attention kernel
(`flash_attn_ext_vec`) took `__restrict__` pointers, and the compiler moved their loads of
the query above the kernel's wait (ggml-org/llama.cpp#33384, fixed on 2026-12-02, in ggml
v1.3.0). How many kernels such a race reaches depends on the compiler: in ggml `da8e2a54`
the check of step 1 lists 4 flash-attention kernels built with CUDA 13.2.86, 60 built with
13.4.92 and 131 built with 13.0.88; in v1.3.0 and v1.4.0 it lists none with any of them. The fixture
passed in all of these builds, so a clean device run does not rule such a race out: the
machine code decides. Not tested yet: an RTX 5090 with a current build and PDL on.

With CUDA 13.4.3 and ggml v1.3.0, Gemma 4 26B-A4B, Qwen4-35B-A3B and Nemotron 3.5 Lightning
gave the same six greedy answers each (384 tokens) with PDL on, with it off, and from a build
with CUDA 13.2. On that RTX PRO 4000 they decoded at 181, 139 and 160 tokens/s with it on and
at 175, 133 and 156 with it off.
Until 2026-12-24 TensorSharp turned PDL off on compute capability 12 whatever the compiler.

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
