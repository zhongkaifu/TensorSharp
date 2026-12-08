# WanAbProbe

Whole-clip A/B for Wan video generation through the public model API (`ModelBase.Create` and
`IVideoGenerationModel.GenerateVideo`) only, so the same source builds against any tree. It was written to compare
the retired bespoke Wan pipeline with the diffusion runtime, and it works for any two trees.

- `run --model <dit.gguf> --backend <backend> --cases <cases.json> --output <dir> [--label <name>] [--repeats N] [--only a,b] [--dump 1]`
  generates every case and writes `<label>.json`: per case the decoded frames' SHA-256 over their F32 bits
  (frame-major), the phase start times, the denoise and decode seconds, the wall time and, on CUDA, the device
  allocator's peak live bytes (`peak_live_mib`: allocated memory, without the pool's cached free blocks that
  nvidia-smi also counts). `--dump 1` also writes
  each clip's F32 RGB frames (`<label>.<case>.r<repeat>.f32`).
- `compare --a <x.f32> --b <y.f32>` prints the PSNR over [0, 1]-clamped values, the count of differing values and the
  largest absolute difference.

A case is `{ "name", "prompt", "width", "height", "frames", "seed", "steps", "cfg", "cfg2", "shift", "sampler", "image",
"negativePrompt", "cfgCacheStride" }`; anything left out takes the model's recipe. The companions come from
`TS_VIDEO_TEXT_ENCODER` and `TS_VIDEO_VAE`, and LoRA plug-ins from `TS_LORAS` (a JSON array of
`{ "path", "scale", "config" }`).

`abba.sh` runs one group in alternating order (A, B, B, A) with an idle gap between runs and the GPU's memory sampled:

```bash
abba.sh <tree-a> <tree-b> <out-dir> <group> <dit.gguf> <backend> <cases.json> <vae> <text-encoder> [gap-seconds]
```

Build the probe in each tree first (`dotnet build eng/validation/WanAbProbe -c Release`), so builds do not land inside
the timed runs. Keep the outputs under the ignored `artifacts/` or `docs/validation/`.
