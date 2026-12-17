# GLM-5.3 Flash (`glm5next`) fixtures

> **Frozen record.** The code that produced these files was deleted at stage S11 (managed Flash path and legacy vision encoder 668b0a788, the native executor's Flash code 917298bca, the direct-CUDA engine 505e7d988); the files are frozen and no writer remains.

## Frozen legacy outputs (`LegacyGoldens/<lane>.json`)

Stage S0 of the unified-runtime migration (`docs/design/glm53flash-unified.md`) froze the legacy model's outputs
(`GlmDsaModel`: the managed per-op path on `--backend cpu`, the native whole-model executor `ggml_ops_glm_dsa.cpp` on the GGML
backends) before any stage changed shared code, so the runtime family can be held to them after the legacy code is deleted.
`Glm5NextGoldens.cs` reads them and `Glm5NextFrozenGoldensTests` checks them.

* **Fixtures**, written in process at test time (`GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path, 2048, 64)`) and
  held to the SHA-256 the outputs were frozen from:
  * `g5n`: GLM-5.3 Flash's production widths where kernels specialize - KDA heads of 128 (2 heads), a 512-wide NoPE MLA latent
    (2 heads, key/value 128), a pooled indexer of 16 heads x 128 in pools of 4 with top-k 64 (so the selection starts past 67
    cached cells), 4 Sinkhorn hyper-connection streams (20 iterations), hidden 256, 8 sigmoid-routed experts top 2 with a
    selection bias, a shared expert, a routed scale of 2.5 and a SwiGLU clamp of 10; layers KDA + dense FFN, MLA, KDA, MLA;
    vocabulary 256; context 2,048. Matrices Q8_0 as the published checkpoints (the router, conv kernels, indexer head weights
    and position embedding F32).
  * `g5n-f32`: the same values with every matrix F32 (`float32Matrices: true`), where engines that agree in arithmetic agree
    to float rounding.
* **Cases** (`Glm5NextGoldens.Cases`, both fixtures): `decode` (48 tokens then 8 decode steps, all dense), `sparse` (1,100 tokens
  in one call, past the native 1,024-row micro-batch, then 8 decode steps over the selecting caches), `steps-uneven` (calls of 37,
  300 and the rest), `steps-aligned` (calls of 1,024 and the rest), `greedy` (48 tokens, 40 greedy steps; tokens frozen) and
  `spec-rollback` (a 100-token prompt, then six rounds of the speculative protocol by hand - snapshot the KDA state, verify
  `[anchor, 3 drafts]` with every row's logits, accept by the rows' argmax, restore + rewind + re-forward the accepted prefix on
  a partial rejection; drafts are the plain greedy stream's next 0, 1, 2, 3 tokens then wrong ones - then 4 decode steps).
  glm5next refuses KV truncation other than to 0 or to the head, so there is no plain rewind case. Every output is kept whole
  (base64 of the float bits) with its SHA-256.
* **Lanes** frozen on 2026-12-13 on the M5 Pro (48 GB, macOS 27.2), ggml bb877c0c (v1.1.1, unchanged), from
  `feature/glm53flash-unified` on main 94e7ffdc: `cpu` (managed; F32 cache rows), `ggml_cpu` (18-thread pool, F16 cache rows) and
  `ggml_metal` (MTL0, native hyper-connection ops, flash attention and the fused indexer on; F16 cache rows), each from a
  process pinned to its GGML backend, with every `TS_GLM_*`, `MAX_CONTEXT`, `TS_PREFILL_CHUNK` and `TS_CPU_MOE_THREADS` unset
  (the loader picked n_ctx 2,048, n_ubatch 1,024). Every case ran twice in the writer's process and again in a second process
  (`Legacy*ReproducesItsFrozenOutputs`, Bench): byte for byte on every lane.
* **VM lanes** frozen on 2026-12-13 on the campaign's 4x A40 (46,068 MiB each, driver 595.112.07, CUDA 13.2, Linux 6.8), ggml
  bb877c0c unchanged, from `wip/glm53-s0vm` 742de61e (the legacy GLM code is main 94e7ffdc's), with the same defaults (n_ctx
  2,048, n_ubatch 1,024): `ggml_cuda` (device 0 of four visible; F16 cache rows), `ggml_vulkan` (NVIDIA's Vulkan ICD, device 0
  of four; F16 cache rows) and `cuda` (the direct-CUDA engine `GlmCudaEngine`; F16 cache rows; **the Q8_0 fixture only**: its
  expert kernels decode no F32 and it refuses `g5n-f32` by name, so the runtime's CUDA lane has no legacy reference on the F32
  fixture). Every case ran twice in each writer process; each lane came from two writer processes with byte-identical cases, and
  the second-process self-checks reproduced every output byte for byte (12/12, 12/12, 6/6).

Spreads measured at the freeze (relative L2 of the logits, worst output; `TheChunkingSpreadsOfEachLane`,
`TheFrozenLanesSpread`):

| lane | uneven calls vs one call: Q8_0 / F32 | 1,024-row aligned calls vs one call |
|---|---|---|
| `cpu` | 0 (bit-equal) / 1.6e-7 | Q8_0 4.2e-3 (8 of 9 outputs bit-equal); F32 1.9e-7 |
| `ggml_cpu` | 7.4e-3 / 0 (bit-equal) | bit-equal (both fixtures) |
| `ggml_metal` | 8.8e-5 / 8.9e-5 | bit-equal (both fixtures) |
| `ggml_cuda` | 3.8e-2 / 5.5e-4 | bit-equal (both fixtures) |
| `ggml_vulkan` | 4.7e-4 / 1.5e-4 | bit-equal (both fixtures) |
| `cuda` (direct) | 4.0e-2 / - (no F32 lane) | bit-equal (Q8_0) |

Cross-lane (recorded, never gated): in the dense regime (`decode`) Q8_0 medians 7.9e-3 to 8.7e-3, F32 `cpu`~`ggml_cpu` 4.9e-5
(worst 5.8e-5) and Metal~CPU lanes 1.3-1.6e-4 (worst 3.2e-4). Past the sparse budget the native lanes stay close (F32
`ggml_cpu`~`ggml_metal` medians 3.2-4.2e-4, single outputs to 4.5e-2 and 1.6e-1 where a near-tied pool flips) but **the managed
lane is a different algorithm**: its relative L2 to either native lane is 0.34-0.36 median on both fixtures, its greedy stream parts
from the native lanes' at step 28 (cell 76; the selection starts at cell 68) and its `spec-rollback` stream from the first
verify. The legacy managed path runs glm-dsa's per-cell indexer (no pooling, no compressor gate or position embedding) and no
SwiGLU clamp (design §2.1, D1). The native lanes' greedy tokens agree with each other on both fixtures; the Q8_0 and F32
fixtures part at step 29 on the native lanes.

VM lanes against the rest (recorded, never gated): dense-regime Q8_0 medians 6.4e-3 to 9.0e-3 between any two lanes except
`ggml_metal`~`ggml_vulkan` (2.5e-4); F32 `ggml_cuda` sits 5.3e-4 (median; worst 7.4e-4) from the CPU lanes and `ggml_vulkan`
1.3e-4 (worst 1.6e-4). The four native GGML lanes' F32 greedy tokens are equal (40 of 40). On Q8_0 `ggml_cuda` parts from the
other native lanes at greedy step 36 and the direct-CUDA engine at step 4, at a near-tie (top-2 logits 0.52119 / 0.51998 there,
0.5204 / 0.51875 on `ggml_cuda`). The speculative script accepts 0, 1, 2, 3, 0, 1 drafts on every native lane and on `cuda`.

The writer (`Glm5NextGoldenWriterTests`, Bench, `TS_TEST_FREEZE_GLM5NEXT_GOLDENS`) and `eng/validation/freeze-glm5next-goldens.sh`
go with the legacy code in the deletion stage; these files are then the record and cannot be regenerated.

## The legacy's second arithmetic on real weights (`LegacyRealWeights/second-arithmetic.json`)

Decision D33 (design §8): on a lane with a record (where the legacy has two arithmetics, its native ggml_cuda executor and its
direct-CUDA engine, and ggml_vulkan by D48), real-weight greedy streams are held to how far the legacy's other arithmetic parts from the lane's own greedy streams,
not to a fixed 0.05-nat near-tie bound, which the legacy fails there. `Glm5NextSecondArithmetic` reads the file;
`Glm5NextSecondArithmeticTests` checks it on every pin; the real-weight tests (`Glm5NextRuntimeRealWeight*Tests`) assert the rule
(hard first partings no more a stream than the record's, the widest no wider than its widest); `eng/validation/tfnll-cases-compare.py
--second FILE --lane LANE` adds the position-by-position part (hard partings not more frequent at p < 0.01, an exact one-sided sign
test) for a run on the same cases. `eng/validation/glm53flash-freeze-second-arithmetic.py` wrote each lane from a
`tfnll-cases-compare.py` report; gaps are in nats below the reference's token by the reference's own top-10 margins, a parting
being hard past 0.05 nat.

* **`ggml_cuda`** (layer split 4): the reference is the legacy native executor's 8 greedy streams (S0-VM, `glm53flash-greedy-cases.py`,
  think:false, up to 256 tokens: 1,237 positions); the second arithmetic is the legacy direct-CUDA engine teacher-forced on them
  (S3, 2026-12-14). 1 stream identical, first partings 3 near-tie and 4 hard (the widest 1.03919 nat), 9 near-tie and 21 hard
  partings of 1,237 positions. Recorded on the campaign's 4x A40 (driver 595.112.07, CUDA 13.2), UD-Q3_K_XL (unsloth a38483c8),
  legacy = main 94e7ffdc, ggml bb877c0c unchanged, `MAX_CONTEXT=20480`. S6 re-forced both on glm-b, the campaign's second 4x A40
  (ECC off): every count and parting the same.
* **`cuda`** (layer split 4): the reference is the legacy direct-CUDA engine's 8 greedy streams (S0-VM, the same prompts: 1,285
  positions), re-forced by that engine on glm-b; the second arithmetic is the legacy native ggml_cuda executor teacher-forced on
  them (S6, 2026-12-14, glm-b). 1 stream identical, first partings 0 near-tie and 7 hard (the widest 0.80974 nat), 2 near-tie and
  33 hard partings of 1,285 positions. Recorded on glm-b (driver 595.112.07, CUDA 13.2, ECC off), the same weights, legacy and
  ggml.
* **`ggml_vulkan`** (layer split 4; D48): the legacy has one arithmetic on this lane, so the coordinator applied D33's principle with
  the legacy's ggml_cuda executor as the second: the reference is the legacy native Vulkan executor's 8 greedy streams (S0-VM, the
  same prompts: 1,236 positions), re-forced by that executor on glm-b (1,236 of 1,236 reproduced); the second arithmetic is the
  legacy native ggml_cuda executor teacher-forced on them (S6, 2026-12-14, glm-b). 1 stream identical, first partings 1 near-tie
  and 6 hard (the widest 0.44783 nat), 5 near-tie and 25 hard partings of 1,236 positions. The same box, weights, legacy and ggml.
