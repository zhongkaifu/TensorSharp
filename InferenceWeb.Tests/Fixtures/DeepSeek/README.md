# DeepSeek V4 / V4.1 fixtures

## Frozen legacy outputs (`LegacyGoldens/<lane>.json`)

Stage S0 of the unified-runtime migration (`docs/design/deepseek-unified.md`) froze the legacy models'
(`DeepSeek4Model` for `deepseek4`, `DeepSeek41Model` for `deepseek41`) outputs before any stage changed shared code, so the
runtime family can be held to them after the legacy code is deleted. `DeepSeekGoldens.cs` reads them and
`DeepSeekFrozenGoldensTests` checks them.

* **Fixtures**, written in process at test time and held to the SHA-256 the outputs were frozen from:
  * `v4`: `Dsv4SyntheticFixture` (5 layers, compress ratios `[0, 4, 128, 4, 0]`: two CSA layers with the lightning indexer,
    one HCA layer, a hash-routed MoE layer, the hyper-connection head mixer);
  * `v41`: `Dsv41PrefillSplitFixture` with block outputs scaled by 0.25 (the released Flash attention geometry: a 512-wide
    K=V head, a 128-token window, top-k 512, the candidate filter of 65 blocks of 8, Engram on layer 1, ratios `[0,2,2,1,1]`);
  * `v4-f32`, `v41-f32`: the same values with F32 projections instead of Q8_0, where engines that agree in arithmetic agree
    to float rounding;
  * the V4.1 DSpark drafter `Dsv41DsparkFixture` (`deepseek41-dspark`, 3 stages, block 5, targets 1/3/4).
* **Cases** (`DeepSeekGoldens.Cases`): a prompt past the window and decode; the long prompt past every sparse budget in one
  call, in uneven calls and in micro-batch-aligned calls; a rewind (GGML lanes); 40 greedy steps; DSpark by hand (drafts,
  confidences, verify rows, acceptance) and the shared block speculator (ggml_cpu only: legacy refuses DSpark on the managed
  executor and on Metal). Every output is kept whole (base64 of the float bits) with its SHA-256.
* **Variants**: legacy V4.1 runs YOCO bounded replay by default on the GGML executor (keep 140, approximate), so every V4.1
  case on a GGML lane is frozen twice: exact (`TS_DSV41_YOCO_KEEP=0`, the case's name) and as served (`name@yoco`).
* **Lanes** frozen on 2026-12-02 on the M5 Pro (48 GB, macOS 27.2), ggml bb877c0c (v1.1.1, unchanged), from
  `feature/deepseek-unified` at b3eff80e plus these fixtures: `cpu` (the managed executor), `ggml_cpu` and `ggml_metal`
  (behind `TS_DSV41_ALLOW_NON_CUDA_GPU=1` for V4.1; legacy keeps its managed side on a ggml_cpu context there, so the lane is
  written from a process pinned to ggml_cpu). The GPU VM adds `ggml_cuda`, `ggml_vulkan` and `cuda` lanes (and the linux-x64
  `cpu`/`ggml_cpu` lanes CI compares with) with the same script.

Every case was run twice in the writer's process and again in a second process, byte for byte on every lane. The spreads
measured at the freeze (relative L2 of the logits; `TheChunkingAndYocoSpreadsOfEachLane`, `TheFrozenLanesSpread`):

| lane | uneven calls vs one call, Q8_0 (v4 / v41) | same, F32 (v4 / v41) | aligned calls | YOCO default vs exact (v41 Q8_0 / F32) |
|---|---|---|---|---|
| `cpu` | 0 / 0 | 6.5e-6 / 4.4e-7 | bit-equal | (no YOCO) |
| `ggml_cpu` | 2.2e-2 / 2.6e-2 | 6.4e-6 / 2.6e-5 | bit-equal | 0.9-1.1e-2 / 1.0-4.4e-3 |
| `ggml_metal` | 7.8e-4 / 6.5e-3 | 4.6e-4 / 5.4e-3 | bit-equal | 1.0-4.6e-3 / 1.1-4.4e-3 |
| `ggml_cuda` (A40) | 2.4e-2 / 2.8e-2 | 2.6e-3 / 2.3e-4 | NOT bit-equal: v41 2.9e-2 (F32 2.3e-3) | 0.9-1.05e-2 / 1.0-4.4e-3 |
| `ggml_vulkan` (A40) | 8.2e-3 / 1.6e-2 | 9.7e-3 / 7.7e-3 | NOT bit-equal: v41 1.25e-2 (F32 8.0e-3) | 1.0e-3-2.2e-2 |
| `cuda` (A40, Q8_0 fixtures only) | 3.1e-2 / 0 | (refused) | v41 bit-equal | (no YOCO) |

Micro-batch-aligned calls leave one call's logits bit for bit on the CPU lanes, Metal and the direct-CUDA engine (V4.1),
not on ggml_cuda or ggml_vulkan. The VM lanes were frozen on 2026-12-03 from `feature/deepseek-unified` 6c043f16 on an
A40 (ggml bb877c0c; second process byte-identical): the legacy direct-CUDA engine refuses F32 routed experts, so the `cuda`
lane holds the Q8_0 fixtures only (`DeepSeekGoldens.Cases`), and it has no YOCO (exact runs only, as `cpu`).

Lanes are not held to each other. For the record, typical cross-backend medians are 1.7-2.7e-2 (Q8_0), 1.3e-5 to 2.7e-4
(`cpu` vs `ggml_cpu`, F32) and 3e-4 to 6e-3 (Metal vs the CPU lanes, F32), with single outputs up to 0.53 where a router or
indexer near-tie picks differently.

Regenerate (seconds per lane; build the test project first):

```bash
TENSORSHARP_GGML_NO_UPDATE=1 dotnet build InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release -nodeReuse:false
TS_TEST_FREEZE_PROVENANCE="<commit>, ggml <rev>" eng/validation/freeze-deepseek-goldens.sh            # Mac: cpu ggml_cpu ggml_metal
TS_TEST_FREEZE_PROVENANCE="<commit>, ggml <rev>" eng/validation/freeze-deepseek-goldens.sh ggml_cuda  # a CUDA box
```

The writer (`DeepSeekGoldenWriterTests`, a Bench test that runs only with `TS_TEST_FREEZE_DEEPSEEK_GOLDENS`) goes with the
legacy code; after that these files are the record.
