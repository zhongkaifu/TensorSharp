# GLM-5.3 Flash (`glm5next`) fixtures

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
  (`Legacy*ReproducesItsFrozenOutputs`, Bench): byte for byte on every lane. The VM adds `ggml_cuda`, `ggml_vulkan` and `cuda`
  with the same script.

Spreads measured at the freeze (relative L2 of the logits, worst output; `TheChunkingSpreadsOfEachLane`,
`TheFrozenLanesSpread`):

| lane | uneven calls vs one call: Q8_0 / F32 | 1,024-row aligned calls vs one call |
|---|---|---|
| `cpu` | 0 (bit-equal) / 1.6e-7 | Q8_0 4.2e-3 (8 of 9 outputs bit-equal); F32 1.9e-7 |
| `ggml_cpu` | 7.4e-3 / 0 (bit-equal) | bit-equal (both fixtures) |
| `ggml_metal` | 8.8e-5 / 8.9e-5 | bit-equal (both fixtures) |

Cross-lane (recorded, never gated): in the dense regime (`decode`) Q8_0 medians 7.9e-3 to 8.7e-3, F32 `cpu`~`ggml_cpu` 4.9e-5
(worst 5.8e-5) and Metal~CPU lanes 1.3-1.6e-4 (worst 3.2e-4). Past the sparse budget the native lanes stay close (F32
`ggml_cpu`~`ggml_metal` medians 3.2-4.2e-4, single outputs to 4.5e-2 and 1.6e-1 where a near-tied pool flips) but **the managed
lane is a different algorithm**: its relative L2 to either native lane is 0.34-0.36 median on both fixtures, its greedy stream parts
from the native lanes' at step 28 (cell 76; the selection starts at cell 68) and its `spec-rollback` stream from the first
verify. The legacy managed path runs glm-dsa's per-cell indexer (no pooling, no compressor gate or position embedding) and no
SwiGLU clamp (design §2.1, D1). The native lanes' greedy tokens agree with each other on both fixtures; the Q8_0 and F32
fixtures part at step 29 on the native lanes.

The writer (`Glm5NextGoldenWriterTests`, Bench, `TS_TEST_FREEZE_GLM5NEXT_GOLDENS`) and `eng/validation/freeze-glm5next-goldens.sh`
go with the legacy code in the deletion stage; these files are then the record and cannot be regenerated.
