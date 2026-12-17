# GLM-5.3 Flash (`glm5next`) legacy image-path goldens

> **Frozen record.** The code that produced these files was deleted at stage S11 (managed Flash path and legacy vision encoder 668b0a788, the native executor's Flash code 917298bca, the direct-CUDA engine 505e7d988); the files are frozen and no writer remains.

Stage S7 of the unified-runtime migration (`docs/design/glm53flash-unified.md` §7.4) froze the legacy image path's outputs on
synthetic fixtures before the runtime family took images, so the graph tower and the runtime's media path can be held to them
after the legacy code is deleted. `Glm5NextVisionGoldens.cs` reads them, `Glm5NextVisionFrozenGoldensTests` checks them,
`Glm5NextRuntimeVisionTests` holds the runtime to them.

* **Fixtures**, written in process at test time and held to the SHA-256 the outputs were frozen from:
  * mmprojs (`QwenVLSyntheticMmprojBuilder.WriteGlmOcr`, `clip.projector_type` `glm5next`): 2 blocks of 256 wide, four 64-wide
    heads (the real tower's head width), RMS norms, fused biased qkv, per-head q/k RMS norms, a clamped SwiGLU of 512 with biases
    (clamp 3, which a tenth of the gate and up values pass), no position table; `v.post_ln`, the 2 x 2 patch-merger conv to 256,
    `mm.model.fc`, LayerNorm, exact GELU, a clamped SwiGLU of 512 to rows of 256 (the text fixture's width). `glmocr` stores every
    matrix and conv kernel BF16 (as the published `mmproj-BF16.gguf`), `glmocr-f32` the same values F32.
  * text models: S0's fixtures (`GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path, 2048, 64)`, the same weights) with
    GLM-5.3 Flash's image tokens in the vocabulary (`imageTokens: true`: ids 253-255 are `<|begin_of_image|>`, `<|image|>`,
    `<|end_of_image|>`): `g5n-vis` (Q8_0) and `g5n-vis-f32` (F32).
* **Images**: deterministic channel-first normalized pixels (the processor's output; `GlmNextImageProcessor` is shared host code
  that stays): 112 x 168 (24 merged rows) and 196 x 84 (21 rows).
* **Cases**: `{tower}/tower` (both images' rows, the tower loaded by the legacy model: its managed per-block loop on `cpu`, its
  one-graph blocks `TSGgml_GlmVisionEncoderF32` and op-by-op merger on the GGML lanes) and, per text fixture with its tower
  (F32 with F32, Q8_0 with BF16), `image` (one span inside a 56-token prompt, then 8 greedy steps: dense), `two-images` (two spans,
  72 rows: the last rows select past the 67-cell budget) and `later-call` (a 40-token call, then a call carrying a span at its
  sixth row). Answers record the logits of every call and the greedy tokens.
* **Lanes**: `cpu` (towers only: the legacy's managed text path drops image rows, "glm5next vision requires the native executor",
  bit for bit its text-only answer: `LegacyManagedTextPathDropsImages`), `ggml_cpu`, `ggml_metal` (M5 Pro), each from a process
  pinned to its GGML backend with every `TS_GLM_*`, `MAX_CONTEXT`, `TS_PREFILL_CHUNK` and `TS_CPU_MOE_THREADS` unset. Every case
  ran twice in the writer's process and again in a second process (`Legacy*ReproducesItsFrozenVisionOutputs`, Bench): byte for
  byte. The VM adds `ggml_cuda` and `cuda` with `eng/validation/freeze-glm5next-vision-goldens.sh ggml_cuda cuda`.

Frozen on 2026-12-13 on the M5 Pro (macOS 27.2), ggml bb877c0c (v1.1.1, unchanged), from `wip/glm53-s7` on b42531d5 with the
stage's test code (the legacy encoder, model and native executor are b42531d5's, untouched). Spreads at the freeze
(`TheFrozenLanesSpread`):

| case | cpu~ggml_cpu | ggml_cpu~ggml_metal (= cpu~ggml_metal) |
|---|---|---|
| `glmocr/tower` (BF16) | summed 1-cos 3.9e-11, min cos 1.0, relL2 1.4e-6 | summed 1-cos 2.84e-5, min cos 0.9999987, relL2 1.5e-3 |
| `glmocr-f32/tower` | 4.0e-11, 1.0, 1.4e-6 | 4.63e-5, 0.9999981, 1.8e-3 |
| `g5n-vis-f32` answers | (no managed answers) | medians 1.5-3.0e-4, worst 4.0e-4 |
| `g5n-vis` answers (Q8_0) | (no managed answers) | medians 8.0-8.4e-3, worst 3.6e-2 (`two-images`, a decode output past the budget) |

ggml-metal's matrix kernels round the F32 operands (1.5-1.8e-3 relative L2 a tower); the two CPU lanes agree to float rounding.

The writer (`Glm5NextVisionGoldenWriterTests`, Bench, `TS_TEST_FREEZE_GLM5NEXT_VISION_GOLDENS`) and the freeze script go with the
legacy code in the deletion stage; these files are then the record and cannot be regenerated.

**VM lanes** (2026-12-14, the 4x A40 of the migration, NVIDIA A40 driver 595.112.07, CUDA 13.2, ggml bb877c0c unchanged, frozen by
`eng/validation/freeze-glm5next-vision-goldens.sh ggml_cuda cuda` from `wip/glm53-s3` with the legacy code untouched): `ggml_cuda` (8
cases) and `cuda` (4: the direct-CUDA engine refuses the F32 text fixture's F32 experts, so `glmocr-f32/tower` and the
`g5n-vis-f32` answers have no case there; the runtime's direct-CUDA lane is held to the frozen `ggml_cpu` lane for them). Each case
ran twice in the writer's process, byte for byte; no second-process self-check was written for these lanes.

