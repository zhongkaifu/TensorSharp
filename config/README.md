# Configuration files

For local regression planning and config coverage, see
[`docs/local-regression-coverage.md`](../docs/local-regression-coverage.md) and
the machine-readable [`regression/catalog.json`](regression/catalog.json).
The catalog records each preset, companion overlay and LoRA plugin separately,
with backend restrictions and explicit scenario/config gaps. Metadata files in
`regression/` are for the test runner, not `--config` input to an inference host.

Both `TensorSharp.Cli` and the server, `TensorSharp.Server.Host`, can read their
startup options from a JSON file passed with `--config`, in addition to the
command line:

```bash
TensorSharp.Server.Host --config config/server-basic.json
TensorSharp.Cli         --config config/cli-basic.json
```

These are the executables in the release archives (`tensorsharp-server-*` and
`tensorsharp-cli-*`). From a source build, run
`dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll` and
`dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll` in their place; the examples
below use the short names.

**Command-line option values always win.** When the command line sets a single-valued
option itself, that option's entry in the file is dropped before it is resolved:
it is not emitted, its `${variables}` are not substituted and its download is never
attempted — so one config file can be reused across machines while you override
just what differs:

```bash
# Use the file, but force the CPU backend for this run:
TensorSharp.Server.Host --config config/server-basic.json --backend ggml_cpu
```

Each override prints one line to standard error:

```text
[config] --X is set on the command line, so the value from '<file>' is ignored and the command-line value is used instead[; its download entry is skipped, so nothing is fetched for it]
```

So passing `--model` or `--mmproj` yourself skips the file's own
[download entry](#auto-download) for that option, and `--mmproj none` runs a
multimodal config text-only without fetching its projector.

You can pass `--config` more than once; a later file's entry replaces an earlier
one's the same way (and the command line still wins over all of them).
`--skills-dir` follows this precedence for its full list of roots: command-line
roots replace all configured roots, or the last file that sets `skills-dir`
replaces earlier files' roots. Repeated command-line flags or an array within
the winning config file retain all their values in order. The other
repeatable options — `--stop`, `--skill`, `--lora`,
`--lora-scale`, `--lora-config`, `--image`, `--ref-image`, `--ref-video`,
`--ref-audio` and `--ref-video-audio` — keep every file's values and add the
command line's after them instead, and a download entry under one of them still
runs.

An off switch and the options that only mean something with that feature on
follow the same rule, although they are different options. For Agent Skills
that is `no-skills` against `--skills-dir`, `--skill`, `--skills-allow-exec`
and `--skills-allow-network`: whichever side the command
line (else the later file) sets wins, and the other side's file entries are
dropped with a notice such as

```text
[config] --skills-dir is set on the command line, so --no-skills from 'qwen3.8-27b-metal-dflash2.json' is ignored.
```

So `--skills-dir` turns skills on for a preset that has them off, and
`--no-skills` turns them off for an agent preset. Both sides in one source (on
the command line, or in one file) is refused at startup.

## File format

The file is a JSON object whose keys are the same long option names each host
already accepts (listed in `--help`), with or without the leading `--`. Comments
(`//`, `/* */`) and trailing commas are allowed.

| JSON value          | Becomes                          | Example |
|---------------------|----------------------------------|---------|
| string / number     | `--key value`                    | `"max-tokens": 4096` → `--max-tokens 4096` |
| `true`              | the bare switch `--key`          | `"continuous-batching": true` → `--continuous-batching` |
| `false` / `null`    | nothing (omit the option)        | to turn something off, use its negation key, e.g. `"no-continuous-batching": true` |
| array               | a repeated flag                  | `"stop": ["</s>", "<\|eot\|>"]` → `--stop </s> --stop <\|eot\|>` |
| object              | a downloadable file (see below)  | `{ "path": "...", "urls": ["..."] }` |

`"variables"` (see below), its alias `"vars"`, `"environment"`, `"$schema"`, and `"$unavailable"` are
reserved and never become options. A key that names a removed option is refused with a message
saying what to use instead, and `lora-scale` / `lora-config` cannot be arrays,
because each binds to the one `--lora` before it.

`"$unavailable": "reason"` marks a preset whose required implementation is missing.
Both hosts stop with that reason before expanding options or downloading any
files from any supplied config. The reason must be a nonempty string. Command-line
overrides and later configs cannot bypass this marker; use a supported preset to
run inference. `"$schema"` remains an informational schema hint.

**The two hosts treat an unknown key differently.** The server refuses to start
on an option it does not recognise (suggesting a near match when there is one); the CLI
silently ignores it. A file meant for both hosts should use only keys both
accept. The differences that come up in practice are server-only options such as
`host`, `port`, `embeddings`, `embedding-threads` and `no-webui`. The
repeat-penalty window is `repeat-last-n` on both hosts; the CLI's former
`penalty-last-n` is a removed option, refused as a key like any other.

## Variables

Define shared values once under `"variables"` and reference them with `${name}`
in any string value. A `${name}` that is not defined there falls back to an
environment variable of the same name (an empty one counts as unset), and variables may reference other
variables. `${name:-fallback}` supplies a value for when the name is defined
nowhere. See [`variables.json`](variables.json).

`${appBaseDirectory}` is a reserved built-in: it resolves to the directory of
the running CLI or Server.Host application, independently of the config file
and working directory. A config cannot redefine it under `variables`. This
lets one shared config name each application's own deployed native assets.

```json
{
  "variables": { "modelRoot": "${TENSORSHARP_MODELS:-../models}" },
  "model": "${modelRoot}/gemma-4-E4B-it-Q8_0.gguf",
  "mmproj": "${modelRoot}/mmproj-gemma-4-E4B-it-Q8_0.gguf"
}
```

### Where the models go (and why no config here has a drive letter)

Downloadable model presets generally resolve their model root this way:

```json
"modelRoot": "${TENSORSHARP_MODELS:-../models}"
```

- Set **`TENSORSHARP_MODELS`** to keep your models wherever you like — a Windows
  path, `/mnt/data/models`, `~/models`. One variable covers every config here.
- Leave it unset and the models land in the `models/` folder at the repository
  root (gitignored): a relative `path` is resolved against the **config file**, not
  the working directory, so `../models` from `config/` is `<repo>/models`.

This is not a style preference. A hard-coded `"C:/models/x.gguf"` is **not an
absolute path on Linux or macOS** — .NET's `Path.IsPathRooted` knows nothing about
drive letters there — so it would be treated as *relative* and silently glued onto
the config's own directory. Written the way above, one file works unmodified on
Windows, Linux and macOS.

The [`agent-*.json`](#agent-configs) files are the one deliberate exception: their
fallbacks are absolute POSIX paths on a specific Mac, because they also pin a
`skills-dir` that has to exist or the host refuses to start. `TENSORSHARP_MODELS`
and `TENSORSHARP_SKILLS` still override both, which is how you move them.

You can declare **as many variables (and root paths) as you need** — models that
live in different folders each get their own root:

```json
{
  "variables": {
    "ditRoot": "${TENSORSHARP_MODELS:-../models}/qwen-image-2.1",
    "encoderRoot": "${TENSORSHARP_MODELS:-../models}/qwen3-vl"
  },
  "model": { "path": "${ditRoot}/qwen_image_2.1_Q4_K_M.gguf", "urls": ["..."] },
  "qwen-image-vae": "${ditRoot}/qwen_image_2.1_vae_bf16.safetensors",
  "qwen-image-vl": "${encoderRoot}/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
}
```

## Environment defaults

The reserved `environment` object maps environment-variable names to **strings**:

```json
{
  "environment": {
    "MAX_CONTEXT": "40960",
    "TS_Q4E_HC_Q8": "1"
  }
}
```

The context window also has an option of its own: `"max-context": 40960` is the
`--max-context 40960` flag, which wins over a `MAX_CONTEXT` set anywhere.

Existing process environment values win over file defaults. If multiple config
files set a default, the later file wins. Values use the same variable expansion
as option strings. All maps are validated before preflight/downloads, and no
defaults are applied until all config expansion, host preflight and required
downloads succeed. The preview/preflight remains free of environment mutations.
Names cannot be empty, contain `=` or control characters; values cannot contain
NUL. A map does not download files and never becomes an `--environment` argument.
Normal command-line option precedence is unchanged.

### Qwen4 GGUF single-stream decode on CUDA

For greedy text decoding on a single SM120 GPU, layer the [ordinary decode settings](local/qwen4-35b-a3b-cuda-plain-decode.json)
and then the [C1 settings](local/qwen4-35b-a3b-cuda-plain-c1.json) over the
[Qwen4 GGUF CUDA preset](qwen4-35b-a3b-cuda.json). The last layer enables the
fused shared-expert gate, stable QSA selection and exact Q6_K output screening.
Screening uses about 217 MiB of additional GPU weight memory.
Use both layers: on an RTX PRO 4000 Blackwell (2026-12-24, short prompts) the preset
decodes at 134 tok/s, the ordinary settings alone at 132, and both at 140-143.
See the [launch command and measured cases](../docs/models/qwen4.md#single-stream-gguf-cuda-decode).

### Qwen4 ModelOpt NVFP4 on Blackwell

Use [qwen4-35b-a3b-blackwell-nvfp4.json](local/qwen4-35b-a3b-blackwell-nvfp4.json)
with a local RadixArk Qwen4-35B-A3B-NVFP4 snapshot and one NVIDIA Blackwell GPU
on Linux. The preset uses `ggml_cuda`, F16 KV and the short-concurrency CUDA
settings. The KV cache starts at 2,048 tokens per sequence and grows on demand.
The preset reads an existing snapshot. From the repository root:

```bash
TENSORSHARP_QWEN4_SNAPSHOT=/path/to/qwen4-nvfp4 \
  TensorSharp.Server.Host --config config/local/qwen4-35b-a3b-blackwell-nvfp4.json
````

If the variable is unset, the host looks for `models/qwen4-nvfp4` relative
to its working directory. Use `--model` to select a different local snapshot.
The environment and command-line precedence above still applies. Q8_0 recurrent
projections can change generated tokens. Set `TS_Q4E_CUDA_Q8_RECURRENT=0` to
keep those projections at BF16. For the derived-weight cache and optional GGUF
projector, see the [Qwen4 model card](../docs/models/qwen4.md#hugging-face-safetensors).

When comparing engines with client-controlled sampling, add `--sampling-precedence request`.
The serving preset otherwise pins its sampling values even when the request provides them.

For a single stream with prompts up to 256K tokens, load the
[long-context settings](local/qwen4-35b-a3b-blackwell-long-context.json) after
the checkpoint preset by passing a second `--config`. This Blackwell preset
targets GPUs with 32 GB or more and uses a 262,400-token context, 4,096-token
prefill chunks, fused GDN prompt convolution and Q/K normalization, paired CUDA
sparse prefill with exact fused TopK selection, and indexed decode. Wide
projections can share their BF16 activation conversion. The F16 KV cache starts
at 2,048 tokens and grows with the request.
When BF16 QSA scoring is requested, this preset also enables asynchronous key
tile staging on eligible RTX Blackwell devices.

The map can also turn on [OpenTelemetry export](../USAGE.md#telemetry-opentelemetry) for
either host. An `OTEL_EXPORTER_OTLP_ENDPOINT` already in the process environment still wins;
the `"otel-endpoint"` option (`--otel-endpoint`) wins over both:

```json
{
  "environment": {
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://localhost:4317"
  }
}
```

## Auto-download

Any file option can be an object with a local `path` and one or more `urls`
instead of a plain string. On startup:

- if `path` already exists, it is used as-is (no network access);
- otherwise the file is downloaded from the first working URL, saved to `path`,
  and reused on every later run.

List several mirrors under `urls` for automatic fallback — if the first URL
fails, the next is tried. A relative `path` resolves next to the config file. An
optional `sha256` (lowercase hex) verifies a freshly downloaded file. Download
progress is printed to standard error so you can see what is being fetched and
how far along it is. See [`auto-download.json`](auto-download.json).

```json
{
  "model": {
    "path": "C:/models/Qwen3.5-9B-Q8_0.gguf",
    "urls": [
      "https://primary-mirror.example.com/Qwen3.5-9B-Q8_0.gguf",
      "https://backup-mirror.example.com/Qwen3.5-9B-Q8_0.gguf"
    ],
    "sha256": "0123...optional..."
  }
}
```

`url` (singular) is accepted as a shorthand for a single-entry `urls`.

Split GGUF models need every shard beside the first. Add the remaining shards
under the primary download object's `files` array, each with its own `path`,
`urls` and `sha256`, as in [`qwen3.8-flash-next.json`](qwen3.8-flash-next.json).
The hosts download every missing shard and emit just one `--model` argument
pointing to the primary `path`. Cached shards are reused independently. Paths
inside `files` are relative to the config file, just like the primary path;
`--model` on the command line skips the entire configured download group.
Use separate `mmproj` and `draft-model` options for optional companions so they
can be selected independently of the required shards.

## Examples in this folder

The runnable examples use **real, public, ungated** Hugging Face URLs, so the files
auto-download to their local `path` on the first run and are reused afterward.
The MiniMax-H3 config also downloads the tokenizer files (`vocab.json`, `merges.txt`
and `tokenizer_config.json`) beside the text encoder.
If you already have a file at that `path`, it is used as-is (no download).
The experimental LTX 2.5 preset has ungated required assets and can run inference.
Its optional Ingredients adapter requires publisher access; missing access must
be reported separately from the ordinary text/image-to-video path.

| File | Model(s) | Shows |
|------|----------|-------|
| [`cli-basic.json`](cli-basic.json) | Qwen3.5-9B (~8.9 GB) | Minimal CLI config, auto-download |
| [`server-basic.json`](server-basic.json) | Gemma-4 E4B model + vision projector | Multimodal server, sampling defaults, auto-download |
| [`variables.json`](variables.json) | Gemma-4 26B-A4B: model + mmproj + MTP draft | One shared root/repo reused across three related files |
| [`auto-download.json`](auto-download.json) | Qwen3.5-9B (~8.9 GB) | Auto-download demo using a public GGUF |
| [`qwen-image-2.1.json`](qwen-image-2.1.json) | Qwen-Image-2.1 Q4_K_M + dedicated VAE + Qwen3-VL-8B + projector | Text-to-image and editing; pinned, checksum-verified downloads |
| [`qwen-image-2.1-turbo.json`](qwen-image-2.1-turbo.json) | Qwen-Image-2.1-Turbo Q5_K_S + the same VAE, Qwen3-VL-8B and projector | Text-to-image and editing in 8 steps; declares `"qwen-image-variant": "turbo"`; the companions keep their publishers' file names, so a base-model config pointed at the same folder and names downloads them once for both |
| [`lora/qwen-image-2.1-*.json`](lora/) | Sixteen Qwen-Image-2.1 LoRA plug-ins (each downloads its weights; Fun-Acc also its `pdd_config.json`) | `--lora` plug-ins for Qwen-Image-2.1; Film Stills, Grainscape, Casual Phone Photo and Voxel Style also work with the official 8-step Turbo checkpoint; see [below](#qwen-image-21-lora-plug-ins-lora) |
| [`lora/minimax-h3-fl2v-turbo-*.json`](lora/) | Two MiniMax-H3 FL2VA LoRA plug-ins (each downloads its 1.38 GB of weights) | `--lora` step-distillation plug-ins for the FL2VA checkpoint: LightX2V Turbo, 8 or 4 steps on a locked recipe; see [below](#minimax-h3-turbo-plug-ins) |
| [`lora/minimax-h3-image-*.json`](lora/) | Three MiniMax-H3-Image LoRA plug-ins: two pDMD 2-step speed adapters, one style adapter | `--lora` plug-ins for `minimax-h3-image.json`; see [below](#minimax-h3-image-lora-plug-ins) |
| [`lora/wan-*.json`](lora/) | Three Wan LoRA plug-ins: the TI2V-5B Turbo distillation and the A14B Lightning pair (one per expert) | `--lora` step-distillation plug-ins for `wan-video-ti2v-5b.json` and the base Wan2.2-I2V-A14B experts (`wan-video-i2v-a14b.json` loads a distilled pair already); see [below](#wan-lora-plug-ins) |
| [`minimax-h3-fl2va.json`](minimax-h3-fl2va.json) | MiniMax-H3 FL2VA + Ref2VA denoisers, shared Qwen3-VL-32B + video/audio VAEs and tokenizer (~46 GB) | **Video and 32 kHz stereo audio in one packed latent**; text-to-video, first/last frame and reference mode |
| [`minimax-h3-image.json`](minimax-h3-image.json), [`-q8`](minimax-h3-image-q8.json), [`-q5km`](minimax-h3-image-q5km.json), [`-q4km`](minimax-h3-image-q4km.json) | MiniMax-H3-Image: the bf16 (40.2 GB), Q8_0 (22.0 GB), Q5_K_M (14.6 GB) or Q4_K_M (12.7 GB) DiT + MiniMax-H3's Qwen3-VL-32B and tokenizer + the image VAE (one copy for all four and for `minimax-h3-fl2va.json`'s encoder) | Text to image up to ~16 MP and editing with up to 16 pictures in 6 steps; bf16 for 46 GB and up, Q8_0 for 46-48 GB GPUs and 48 GB Macs, Q5_K_M for 20-24 GB GPUs, Q4_K_M for 20 GB at 16-20 MP and 32 GB Macs; see [below](#image-generation-minimax-h3-image) |
| [`wan-video-ti2v-5b-turbo.json`](wan-video-ti2v-5b-turbo.json) | Wan 2.2 TI2V-5B Turbo: DiT + video VAE + UMT5 (~12.9 GB) | Video only, 4-step distilled, text- **and** image-to-video |
| [`wan-video-ti2v-5b.json`](wan-video-ti2v-5b.json) | Wan 2.2 TI2V-5B: DiT + video VAE + UMT5 (~12.9 GB) | Video only, undistilled 50-step reference recipe |
| [`wan-video-i2v-a14b.json`](wan-video-i2v-a14b.json) | Wan 2.2 I2V-A14B: **two** expert DiTs + Wan 2.1 VAE + UMT5 (~25.6 GB) | Image-to-video, two-expert schedule |
| [`embedding-snowflake.json`](embedding-snowflake.json) / [`embedding-minilm.json`](embedding-minilm.json) | Snowflake Arctic Embed L v2.0 / all-MiniLM-L6-v2 (Q8_0) | Embedding server; pinned, checksum-verified downloads |

`server-basic.json` uses the standard `gemma-4-E4B-it` build — point its `path` at
your own file to host a different variant.

The two embedding configs are server configs: `embeddings`, `embedding-threads`,
`host`, `port` and `no-webui` are server options. They default to native CPU
execution (`ggml_cpu`) and port 5000, with no Web UI:

```bash
TensorSharp.Server.Host --config config/embedding-snowflake.json --backend ggml_metal
```

See the [embedding guide](../docs/embeddings.md) for API examples and backend support.

## Ready-made configs, one per runnable model

One config per runnable model, with its companions (vision projector, MTP draft
head) already wired in. Every file names each model file's Hugging Face source, so
a missing file downloads on first run and an existing one is used as-is; every one
pins a commit and a SHA-256. Every key in every file is one the server accepts, and
a test enforces that. The CLI accepts all of them too except in
`jev-diffusiongemma-q4.json`, which is a server config (`host`, `port` and the
`/v1/systemone` endpoint); `qwen3.5-9b-uncensored-q8.json`'s `repeat-last-n` now
applies on both hosts:

```bash
TensorSharp.Cli         --config config/qwen3.5-9b-q8.json --input prompt.txt
TensorSharp.Server.Host --config config/gemma-4-26b-a4b.json
```

| File | Model | Kind |
|------|-------|------|
| [`qwen3.5-9b-q8.json`](qwen3.5-9b-q8.json) | Qwen3.5-9B (Q8_0) | Text LLM |
| [`qwen3.5-9b-iq4_xs.json`](qwen3.5-9b-iq4_xs.json) | Qwen3.5-9B (IQ4_XS) | Text LLM, smaller quant |
| [`qwen3.5-9b-uncensored-q8.json`](qwen3.5-9b-uncensored-q8.json) | Qwen3.5-9B Uncensored (Q8_0) | Text LLM |
| [`qwen3.6-27b.json`](qwen3.6-27b.json) | Qwen3.6-27B + vision | Multimodal LLM |
| [`qwen3.6-35b-a3b.json`](qwen3.6-35b-a3b.json) | Qwen3.6-35B-A3B (MoE) + vision | Multimodal MoE LLM |
| [`qwen3.8-flash-next.json`](qwen3.8-flash-next.json) | Qwen3.8 Flash Next (ISTA-DASLab GSQ-RCO Q2_0, two shards) + vision + DFlash2 Q4_K_M drafter | Multimodal MoE LLM; the fastest setup on Apple Silicon (`ggml_metal`): 50-51 tok/s long-generation decode, 4K-token prompt TTFT 4.4-4.6 s, 55.5-56.3 tok/s for four requests at once on an M5 Pro (48 GB) |
| [`qwen3.8-flash-next-cuda.json`](qwen3.8-flash-next-cuda.json) | Qwen3.8 Flash Next (ISTA-DASLab GSQ-RCO Q2_0) + shared MTP head | MoE LLM on NVIDIA (`--backend cuda`, the shared runtime on the CUDA graph executor); ~45 GB of host RAM. Not re-measured since the direct `cuda` engine was removed; that engine measured 141-250 tok/s decode (247-250 on a long generation) and 4K-token prompt TTFT 0.65-0.67 s on an RTX 5090 |
| [`qwen3.8-flash-next-ud-q2_k_xl.json`](qwen3.8-flash-next-ud-q2_k_xl.json) | Qwen3.8 Flash Next (UD-Q2_K_XL, four shards) + vision + shared MTP head | The previous `ggml_metal` preset, for the UD-Q2_K_XL files |
| [`qwen3.8-27b-metal-dflash2.json`](qwen3.8-27b-metal-dflash2.json) | Qwen3.8-27B (UD-IQ3_XXS) + vision + DFlash2 Q4_K_M drafter | Multimodal LLM on Apple Silicon (`ggml_metal`), speculative decoding: 34.5 tok/s long-generation decode (21 plain), 49.7 after a 4K-token prompt, 39-52 on code and lists on an M5 Pro |
| [`qwen3.8-27b-cuda-dflash2.json`](qwen3.8-27b-cuda-dflash2.json) | Qwen3.8-27B (UD-IQ3_XXS) + vision + DFlash2 Q4_K_M drafter | Multimodal LLM on NVIDIA (`ggml_cuda`), speculative decoding: on an RTX A40 99-101 tok/s on code, 64-65 on prose, 233-244 for 16 requests at once; with 7 drafts a step on an RTX 5090 155-178 tok/s long-generation decode (89-96 plain) |
| [`qwen4-35b-a3b.json`](qwen4-35b-a3b.json) | Qwen4-35B-A3B (UD-Q4_K_XL, two shards) + vision + DFlash2 Q8_0 | Multimodal MoE LLM on Apple Silicon (`ggml_metal`) for a 48 GB Mac. On an M5 Pro prompts run at up to 3,331 tok/s and replies at 85-152 tok/s by the text, 345 where they repeat their input ([measurements](../docs/models/qwen4.md#speed-on-an-m5-class-mac-ggml_metal)). The 11.5 GB n-gram table (shard 2) is read from the SSD on demand |
| [`qwen4-35b-a3b-cuda.json`](qwen4-35b-a3b-cuda.json) | Qwen4-35B-A3B (UD-IQ4_XS, two shards) + vision | Multimodal MoE LLM on NVIDIA (`ggml_cuda`). Plain decode on one RTX A5000 (24 GB) measured 104 tok/s after a 512-token prompt and 465 tok/s for 16 streams. Add [`local/qwen4-35b-a3b-cuda-dflash2.json`](local/qwen4-35b-a3b-cuda-dflash2.json) as a second config for concurrent DFlash2 text generation |
| [`mistral-5-nano.json`](mistral-5-nano.json) | Mistral 5 Nano 95B-A7B (UD-IQ2_XXS) + vision + DFlash2 drafter | Multimodal MoE LLM on Apple Silicon (`ggml_metal`) for a 48 GB Mac, 31.3 GB of files. On an M5 Pro replies at 65-94 tok/s by the text (66 plain) and prompts at about 2,100 tok/s ([measurements](../docs/models/mistral5.md#speed)). The weights' [licence](../docs/models/mistral5.md#licence) has conditions |
| [`mistral-5-nano-cuda.json`](mistral-5-nano-cuda.json) | Mistral 5 Nano 95B-A7B (UD-IQ2_XXS) + vision + MTP head | The same model on one 48 GB NVIDIA GPU (`ggml_cuda`), 33.7 GB of files. On an RTX A40 replies at 109-133 tok/s by the text (113 plain) and prompts at about 4,000 tok/s. Larger files run over several GPUs or with experts in system memory: see the comments in the file |
| [`muse-glimmer-1.5-30b.json`](muse-glimmer-1.5-30b.json) | Muse-Glimmer 1.5 30B (the publisher's INT4 weights as Q4_K) + image and video projector + DFlash 2 drafter | Multimodal LLM on NVIDIA (`ggml_cuda`) and, with `--backend ggml_metal`, on Apple Silicon. Server decode over six kinds of prompt: 114 tok/s on an RTX A5000 (44 plain), 45 tok/s on an M5 Pro (19 plain). [Comparison with muse-inference and llama.cpp](../docs/perf/muse-glimmer-1.5-comparison.md) |
| [`muse-glimmer-30b.json`](muse-glimmer-30b.json) | Muse-Glimmer 30B (UD-Q4_K_XL) + vision + DFlash drafter | Multimodal LLM (`ggml_cuda`) |
| [`muse-glimmer-30b-iq2xxs.json`](muse-glimmer-30b-iq2xxs.json) | Muse-Glimmer 30B (UD-IQ2_XXS) + vision + DFlash drafter | The same, smaller (`ggml_metal`) |
| [`gemma-4-e4b.json`](gemma-4-e4b.json) | Gemma-4 E4B **uncensored** (TrevorJS's community build, Q8_0) + stock unsloth vision projector + AtomicChat MTP draft | Multimodal LLM |
| [`gemma-4-12b.json`](gemma-4-12b.json) | Gemma-4 12B (QAT) + vision + MTP draft | Multimodal LLM |
| [`gemma-4-26b-a4b.json`](gemma-4-26b-a4b.json) | Gemma-4 26B-A4B (MoE) + vision + MTP draft | Multimodal MoE LLM |
| [`gpt-oss-20b.json`](gpt-oss-20b.json) | gpt-oss-20b (Q8_0) | Text reasoning LLM |
| [`lfm3-1.7b.json`](lfm3-1.7b.json) | Liquid LFM3-1.7B (Q4_K_M) | Text LLM with reasoning and tool calls, the model card's sampling; pass `--think` for the card's default reasoning mode ([model card](../docs/models/lfm3.md)) |
| [`lfm3-1.7b-nvfp4.json`](lfm3-1.7b-nvfp4.json) | Liquid LFM3-1.7B (NVFP4 FFN weights) | Text LLM for NVIDIA Blackwell (`cuda`); its FP4 tensor-core route ran on an RTX PRO 4500 (sm_120) |
| [`lfm3-omni-2b.json`](lfm3-omni-2b.json) | Liquid LFM3-Omni-2B (Q4_K_M) + projector (Q8_0) | Multimodal LLM: image, video and audio in, text and speech out, live conversations on `/v1/realtime`; the LFM3 card's general sampling preset |
| [`sophon-realtime-4b-flash.json`](sophon-realtime-4b-flash.json) | Sophon-Realtime-4B-Flash (Q8_0) + ear, talker, codec and voices | Spoken conversations in Chinese and English: `/v1/realtime`, `/v1/audio/speech`, spoken turns in the Web UI. 9.2 GB. The model judges when the user has finished; about 0.3 s from the user's last word to its first sound on an A40 or an M5 Pro when that is clear ([model card](../docs/models/sophon-realtime.md)) |
| [`sophon-realtime-4b-flash-q4.json`](sophon-realtime-4b-flash-q4.json) | The same, thinker at Q4_K_M | 1.8 GB smaller; it strays further from the original weights ([measured](../docs/models/sophon-realtime.md#files)) |
| [`sophon-realtime-v2-29b.json`](sophon-realtime-v2-29b.json) | Sophon-Realtime v2 29B (DuplexJev-27B, Q8_0) + ear, picture encoder, talker, codec and vocabulary | Spoken conversations that think while they speak, in the user's own language, and about pictures: `/v1/realtime`, `/v1/audio/speech`, spoken turns in the Web UI. 34.8 GB, for a GPU with 48 GB. The model judges when the user has finished ([model card](../docs/models/sophon-realtime-v2.md)) |
| [`sophon-realtime-v2-29b-q4.json`](sophon-realtime-v2-29b-q4.json) | The same, thinker at Q4_K_M | 11.9 GB smaller: for a GPU with 24 GB or a Mac with 48 GB ([measured](../docs/models/sophon-realtime-v2.md#files)) |
| [`jev-diffusiongemma-q4.json`](jev-diffusiongemma-q4.json) | DiffusionGemma 26B-A4B (Q4_K_M) + vision | [Jev typed decisions](../docs/models/jev.md) over text, images, documents, sampled video and configured ASR transcripts, native `/v1/systemone` server |
| [`diffusiongemma-26b-a4b-q4.json`](diffusiongemma-26b-a4b-q4.json) | DiffusionGemma 26B-A4B (Q4_K_M) | Text diffusion + image input (CLI/server); auto-downloads the vision shard |
| [`diffusiongemma-26b-a4b-q3.json`](diffusiongemma-26b-a4b-q3.json) | DiffusionGemma 26B-A4B (Q3_K_M) | Text diffusion + image input, smaller; shares the Q4 vision shard |

For the agent-enabled counterparts of some of these models, plus Qwen3.8-27B — skills,
code execution, network and package installs switched on — see
[Agent configs](#agent-configs) below.

Notes:

- **Multimodal** configs load a vision projector, so add `--image photo.png` to ask
  about a picture.
- **Qwen3.8 Flash Next** downloads 66 to 80 GB of weights, by preset, and a 0.9 GB BF16 projector (`--mmproj none`
  skips it). Expert and PLE paging can keep the resident working set below the download size, with device- and
  SSD-dependent performance. The presets name a drafter (DFlash2 on Apple silicon, the shared MTP head elsewhere);
  `--no-spec` decodes without it. See the [model guide](../docs/models/qwen38-flash-next.md) for supported execution
  paths and measured limits.
- **Speculative decoding** verifies drafts with the target on **both** hosts. A key here
  becomes the matching flag, and `TensorSharp.Cli` honours every one of them.
  There is one spelling per option: `"spec"`, `"spec-type"`, `"spec-draft"`,
  `"spec-pmin"` and `"draft-model"` (the old `"mtp-*"` / `"spec-draft-model"`
  keys now fail with a message naming the replacement). Any drafter that ships
  as its own GGUF — Gemma's assistant head, a DFlash/DSpark block drafter — is
  named by `"draft-model"`, and naming it is the request: no `"spec": true`
  needed beside it. Mistral 5 also takes a DFlash2 drafter as published: name its
  `.safetensors` file and keep its `config.json` in the same directory. Qwen3.6, Qwen3.8-27B, GLM 5.2 and GLM-5.3 embed theirs in the
  trunk, so `"spec": true` is all they need. `"spec-type"`, `"spec-draft"` and
  `"spec-pmin"` only tune speculation and never turn it on. `"spec-type": "ngram"` needs no drafter at
  all, but it still needs a model that can act as a speculative target; the
  diffusion, image, video and embedding configs do not decode token by token at all.
- **The three `gemma-4-*.json` files speculate by default, on both hosts.**
  Naming their MTP `"draft-model"` turns speculation on, with no `"spec"` key
  beside it. Pass `--no-spec` or set `"no-spec": true` in a later config to skip the configured draft.
- **Qwen-Image-2.1** ([`qwen-image-2.1.json`](qwen-image-2.1.json)): `--prompt "…"
  --output out.png` generates an image, and adding `--image in.png` edits it instead.
  Add `--mask selection.png` to edit the selected region of the first image while
  preserving its dimensions and unselected decoded RGBA pixels; `--mask-feather`
  softens edges inward and `--mask-crop` reduces work for a small selection.
  Server JSON requests use `maskPath`, `maskMode`, `maskInvert`, `maskFeather`,
  `maskCrop` and `maskCropPadding`; Server Chat and TensorAgent provide a painted
  selection editor. See [the mask guide](../docs/models/qwenimage21.md#precise-local-editing-with-a-mask).
  `--diffusion-steps` (default 40, or the recipe of a step-distillation plug-in),
  `--cfg` (default 1), `--diffusion-seed` and `--width` / `--height` (multiples of
  32) are CLI flags. On the server a request carries its own `steps`, `cfg`,
  `seed`, `width` and `height`; `--width` and `--height` given together at startup
  set the default size for requests that name neither a size nor an area (a value
  off the 32-pixel grid is rounded down with a one-time warning, and one of the two
  alone is ignored with a warning). Add a LoRA plug-in from
  [`lora/`](#qwen-image-21-lora-plug-ins-lora) with `--lora`. See
  [the Qwen-Image-2.1 guide](../docs/models/qwenimage21.md).
  [`qwen-image-2.1-turbo.json`](qwen-image-2.1-turbo.json) runs the 8-step Turbo
  checkpoint the same way. Its GGUF has no metadata, so the config declares it with
  `"qwen-image-variant": "turbo"` (`--qwen-image-variant` on both hosts). Turbo then
  defaults to its published 8-step schedule at CFG 1, refuses other step counts, and
  refuses the step-distillation plug-ins of `lora/`. See
  [the Turbo section](../docs/models/qwenimage21.md#qwen-image-21-turbo).
- **DiffusionGemma** runs its iterative denoising path on both hosts; on the CLI,
  tune it with `--diffusion-steps` / `--diffusion-seed`. Its `mmproj` entry is the
  Gemma-4 vision tower, loaded straight from the upstream Hugging Face shard
  `model-00011-of-00011.safetensors` (2.84 GB), which enables `--image` on the CLI
  and image input on the server. Ordinary chat refuses audio and has no native video path: an
  OpenAI `video_url` part is refused, and a video uploaded in the Web UI reaches
  the model only as extracted frames, treated as plain images. To run text-only
  without that download, pass `--mmproj none`: a command-line `--mmproj` drops the
  file's entry before it is resolved, so the shard is never fetched (this works on
  the CLI too). The [Jev endpoint](../docs/models/jev.md#files-documents-video-and-audio)
  additionally accepts uploaded documents, sampled video frames and audio through
  an explicitly configured transcription service.
- **Every download entry in every config in this folder is pinned** to a full
  commit and a SHA-256, not to `main`, so every machine gets the same bytes; a
  test enforces it. That covers the basic examples, the Wan and MiniMax-H3
  configs, and the DiffusionGemma model files and vision shard alike. Each pin is
  recorded for those configs on 2026-09-25 (LTX 2.5 on 2026-10-13); to take a
  later upload, change the commit in the URL and the `sha256` together. The checksum
  applies only to a new download: a
  file already at `path` is used as-is and never re-checked, so an older local copy
  keeps being used until you delete it.

## Experimental LTX 2.5 preset

[`ltx-2.5-distilled.json`](ltx-2.5-distilled.json) records the verified UD-Q4_K_XL
distilled denoiser, the dedicated Gemma 4 text encoder with LTX projections, the
convolutional video VAE, the x2 spatial latent upscaler and the audio VAE. The five
base files are pinned by commit and SHA-256, totaling 43.08 GB. It also declares the
optional Ingredients IC-LoRA (1.31 GB), pinned to Lightricks commit
`12040e4091ac2008d3906a594e31a7fb1ab9d546`; the complete download is 44.39 GB when
that adapter is available. Lightricks gates this adapter: accept its terms and configure
`HF_TOKEN` or a Hugging Face token file. Config expansion downloads it before loading
the model when authorized and continues without it otherwise, leaving ordinary video
generation available. The running server reads the config at startup, so use the
updated preset on the next launch to have references available from the initial model
load. Paths use
`${TENSORSHARP_MODELS:-../models}/ltx25`, including the upstream `text_encoders/`,
`vae/` and `latent_upscale_models/` subfolders. The preset's output is 1024 × 1024,
17 frames at 24 fps.
The native generation model runs the dedicated Gemma 4 encoder and AV connectors,
then the publisher's two-stage distilled recipe: the complete 48-block denoiser
samples the published eight sigmas (ancestral Euler, CFG 1) at half the output size,
the latent upscaler doubles it, and three refinement steps run at full size. The
convolutional video decoder and the 48 kHz stereo audio decoder/vocoder finish.
TensorAgent offers **Download** and **Use** for **LTX 2.5 Distilled** (UD-Q4_K_XL + BF16),
including the Ingredients adapter when optional downloads are enabled (the default).
The experimental catalog tier is 48 GB; this is not a measured minimum for every
resolution or duration. Width and height must be multiples of 64 (each pass keeps
the 32-pixel latent grid), and frame counts must be `8k+1`. First, last and
multiple timed image keyframes are supported. Optional Ingredients IC-LoRA adds
identity/appearance references with `videoMode: "ref"`; install it under `loras/`
beside the model or set `TS_LTX25_INGREDIENTS_LORA`. Its separate single-pass
recipe uses a trained 768×448×121 preview. See [LTX 2.5](../docs/models/ltx-2.5.md)
for setup, the optional diffusion video decoder, measured coverage and limits.

```sh
dotnet run --project TensorSharp.Cli -- --config config/ltx-2.5-distilled.json \
  --backend mlx --prompt "A red toy car drives slowly along a quiet road." --output ltx25.mp4
```

Use `--backend cuda` or `ggml_cuda` on NVIDIA GPUs. `mlx` / `ggml_metal`
route to MLX, and `cpu` / `ggml_cpu` to direct CPU; Vulkan and multi-GPU are
unsupported. On Apple Silicon, launch with
`MLX_ENABLE_TF32=0` to preserve Float32 denoiser/VAE precision, including when
switching from another MLX model in an existing process. The LTX model sets that
default before its own first MLX operation; MLX caches the setting process-wide.
The desktop CLI/server require FFmpeg on `PATH` (or `TS_FFMPEG`) to include audio
in the MP4; the CLI also saves the original WAV. The Mac app uses AVFoundation.

The official Lightricks companion files are gated. Accept the publisher's license
and provide `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or a Hugging Face CLI token cache
(`HF_TOKEN_PATH`, `HF_HOME/token`, or the standard cache). Both downloaders attach
credentials only to HTTPS `huggingface.co` requests; credentials are not sent to
download mirrors or CDN redirects. The ordinary Gemma 4 model is not
interchangeable with the dedicated LTX text encoder, which embeds its tokenizer.

<a id="qwen-image-21-lora-plug-ins-lora"></a>

## LoRA plug-ins (`lora/`)

The files in [`lora/`](lora/) are **not** host configs: they are LoRA plug-ins that
you add to a run with `--lora`, on either host. The sixteen `qwen-image-2.1-*` files
are for Qwen-Image-2.1, the two `minimax-h3-fl2v-turbo-*` files are for the
MiniMax-H3 FL2VA checkpoint ([below](#minimax-h3-turbo-plug-ins)), and the three
`minimax-h3-image-*` files for MiniMax-H3-Image ([below](#minimax-h3-image-lora-plug-ins)), and the three
`wan-*` files for Wan ([below](#wan-lora-plug-ins)). A plug-in the
startup model does not take is refused at startup, before the plug-in downloads; a model
a `--config` still has to download is checked for its family right after that download.

Each Qwen-Image-2.1 plug-in names its
weights with a pinned URL and SHA-256 (the Fun-Acc bundle pins the `pdd_config.json`
it forwards the same way), downloaded on first use to
`$TENSORSHARP_MODELS/qwen-image-2.1/loras` (or `models/qwen-image-2.1/loras` in the
repository when the variable is unset), and may carry a default strength and a
sampling recipe:

```bash
TensorSharp.Cli --config config/qwen-image-2.1.json \
  --lora config/lora/qwen-image-2.1-viggle-turbo.json --prompt "…" --width 1024 --height 1024

TensorSharp.Server.Host --config config/qwen-image-2.1.json --lora config/lora/qwen-image-2.1-pruna-6step.json
```

| File | Plug-in |
|------|---------|
| [`qwen-image-2.1-viggle-turbo.json`](lora/qwen-image-2.1-viggle-turbo.json) | Viggle Turbo step distillation: 6 steps by default (4–8 supported), CFG 1 |
| [`qwen-image-2.1-pruna-6step.json`](lora/qwen-image-2.1-pruna-6step.json) | Pruna v0.2 step distillation: 6 steps on shifted sigmas, CFG 1; keeps to the base model's own pictures, the one for edits |
| [`qwen-image-2.1-pruna-6step-upsampled.json`](lora/qwen-image-2.1-pruna-6step-upsampled.json) | The same with the prompt upsampler distilled in: richer scenes from short prompts, with details that were not asked for |
| [`qwen-image-2.1-pruna-8step.json`](lora/qwen-image-2.1-pruna-8step.json) | Pruna DMD step distillation: 8 steps on fixed sigmas, CFG 1 |
| [`qwen-image-2.1-pruna-5step.json`](lora/qwen-image-2.1-pruna-5step.json) | Pruna DMD step distillation: 5 steps on fixed sigmas, CFG 1; faster, lower quality than 8 |
| [`qwen-image-2.1-fun-acc-4step.json`](lora/qwen-image-2.1-fun-acc-4step.json) | Alibaba PAI Fun-Acc PDD bundle: 4 steps with per-step output heads; forwards its `pdd_config.json` |
| [`qwen-image-2.1-film-stills.json`](lora/qwen-image-2.1-film-stills.json) | Danrisi Film Stills: cinematic 35 mm film-still style, strength 0.7 |
| [`qwen-image-2.1-grainscape.json`](lora/qwen-image-2.1-grainscape.json) | Danrisi Grainscape: grainy 35 mm colour-negative look, strength 0.7 |
| [`qwen-image-2.1-casual-phone.json`](lora/qwen-image-2.1-casual-phone.json) | Casual Phone Photo: candid phone-photo style, strength 0.8; include `lbxstyle` and a clear subject and setting |
| [`qwen-image-2.1-voxel-style.json`](lora/qwen-image-2.1-voxel-style.json) | Voxel Style (editing): attach a photo and request `Transform the image into a voxel style`, strength 1.0; experimental, backgrounds can change |
| [`qwen-image-2.1-fix.json`](lora/qwen-image-2.1-fix.json) | e-n-v-y Qwen-Image-2.1-Fix: a DoRA quality fix |
| [`qwen-image-2.1-detail-enhancer.json`](lora/qwen-image-2.1-detail-enhancer.json) | elusarca Detail Enhancer (editing): detail, upscaling and restoration |
| [`qwen-image-2.1-natural-exposure.json`](lora/qwen-image-2.1-natural-exposure.json) | prithivMLmods Natural Exposure (editing): balanced, neutral exposure |
| [`qwen-image-2.1-anime-consistency.json`](lora/qwen-image-2.1-anime-consistency.json) | WarmBloodAban Anime Consistency: consistent anime characters across edits, strength 0.7 |
| [`qwen-image-2.1-object-remover.json`](lora/qwen-image-2.1-object-remover.json) | prithivMLmods Object Remover Bbox (editing): removes red-boxed objects |
| [`qwen-image-2.1-object-mover.json`](lora/qwen-image-2.1-object-mover.json) | prithivMLmods Object Mover Bbox (editing): moves an object from one red box to the other |

Notes:

- **Official Turbo keeps its own 8 steps and CFG 1.** The four compatible style/edit
  adapters above add no sampling recipe. Use the Turbo host config, for example:

  ```bash
  TensorSharp.Cli --config config/qwen-image-2.1-turbo.json \
    --lora config/lora/qwen-image-2.1-casual-phone.json \
    --prompt "lbxstyle, an orange cat beside a blue mug on a kitchen counter" \
    --width 1024 --height 1024 --output casual-phone.png
  ```

  Do not add Viggle, Pruna or Fun-Acc speed adapters to the official Turbo model.
  See the [source review and validation scope](../docs/models/qwenimage21.md#lora-plug-ins-on-turbo)
  before treating a style change as a quality improvement.
- **Explicit settings win.** `--diffusion-steps` / `--cfg` (or a server request's
  `steps` / `cfg`) override a plug-in's recipe; a step count the recipe has no
  schedule for is refused, naming the supported ones.
- **Stack by repeating `--lora`**, but only one plug-in per run may carry a
  sampling recipe. `--lora-scale` after a `--lora` overrides its strength.
- **Check each license.** Every file's comments cite the model card, any trigger
  phrase and the license; several are under the Qwen Research License
  (non-commercial).
- The plug-in format (`"type": "qwen-image-2.1-lora"`, `weights`, `scale`,
  `sampling`, or a forwarded `config`) is described in
  [USAGE.md](../USAGE.md#qwen-image-21-lora-plug-ins).

### MiniMax-H3 Turbo plug-ins

The two `minimax-h3-fl2v-turbo-*` files are LightX2V's step-distillation LoRAs for the
MiniMax-H3 **FL2VA** checkpoint (text-to-video, image-to-video and first/last frame),
from [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/a29e57d195f80ead07c89f89e55ecf2911e893c5)
under Apache-2.0. Each downloads its 1.38 GB `.safetensors` on first use, pinned to
revision `a29e57d` and checked against its SHA-256, to
`$TENSORSHARP_MODELS/minimax-h3/loras` (or `models/minimax-h3/loras` in the repository
when the variable is unset):

```bash
TensorSharp.Cli --config config/minimax-h3-fl2va.json \
  --lora config/lora/minimax-h3-fl2v-turbo-8step.json --prompt "…" --output clip.mp4

TensorSharp.Server.Host --config config/minimax-h3-fl2va.json --lora config/lora/minimax-h3-fl2v-turbo-8step.json
```

| File | Plug-in |
|------|---------|
| [`minimax-h3-fl2v-turbo-8step.json`](lora/minimax-h3-fl2v-turbo-8step.json) | LightX2V Turbo 8-step (FL2V v1.0, 768p): 8 Euler steps on the publisher's recipe, video shift 6 / audio shift 3, CFG 1 |
| [`minimax-h3-fl2v-turbo-4step.json`](lora/minimax-h3-fl2v-turbo-4step.json) | LightX2V Turbo 4-step (FL2V v1.2, 768p): 4 Euler steps at video shift 6 / audio shift 3, CFG 1. The publisher states no recipe for v1.2, so this one is **inferred** from its 4-step v1.0 row until it is validated |

Notes:

- **The recipe is locked, not a default.** Steps, flow shift, sampler and CFG come from
  the plug-in. Leave `--diffusion-steps`, `--flow-shift`, `--sampler` and `--cfg` (CLI),
  `--video-steps` (server) and a request's `steps`, `flowShift` and `sampler` unset, or
  repeat the plug-in's values; anything else is refused, never overridden. Both hosts
  check this before anything downloads, the files of a `--config` included.
- **FL2VA only.** The shared MiniMax-H3 config includes Ref2VA, which refuses both
  Turbo plug-ins; Ref2VA Turbo is not supported.
- **One plug-in, as its config.** MiniMax-H3 takes one of these files, not the bare
  `.safetensors`, because the config declares the checkpoint partition and the
  sampling contract. `--lora-scale` must be ≥ 0: the schedule was distilled at
  strength 1, and 0 keeps the adapter's terms with zero up factors.
- **The format is strict** (`"type": "minimax-h3-lora"`, `weights`, `partition`,
  `key_format`, `alpha`, `scale`, `sampling`): an unknown key, the Ref2VA partition,
  or another schedule, sampler, audio shift or CFG is refused. See
  [the MiniMax-H3 card](../docs/models/minimax-h3.md#turbo-plug-ins).

### MiniMax-H3-Image LoRA plug-ins

The three `minimax-h3-image-*` files (`"type": "minimax-h3-image-lora"`) download their
weights on first use, pinned and SHA-256-checked, to
`$TENSORSHARP_MODELS/minimax-h3-image/loras`:

| File | Plug-in |
|------|---------|
| [`minimax-h3-image-pdmd-2step.json`](lora/minimax-h3-image-pdmd-2step.json) | pDMD 2-step (linoyts @c07d96e5, diffusers names, rank 128): 2 steps on `[1, 12/13, 0]`, `by-step` heads, CFG 1, generated at the asked size. Community License |
| [`minimax-h3-image-pdmd-2step-comfy.json`](lora/minimax-h3-image-pdmd-2step-comfy.json) | pDMD 2-NFE, the ComfyUI-native conversion (akhaliq @ef1e3b9a, fused qkv, rank 384 on qkv): the same sigmas, `grid-interval` heads as ComfyUI samples it. A different training from linoyts'; on the official stack its pictures carry a fine mesh pattern, so it is mainly the ComfyUI-format reference (prefer the file above for pictures) |
| [`minimax-h3-image-seedreamstyle.json`](lora/minimax-h3-image-seedreamstyle.json) | Seedreamstyle 6K (Nebsh @5e1b48cd, kohya names, rank 16): a photographic style adapter; start the prompt with `seedreamstyle.`. Community License |

The keys: `type`, `name`, `variables`, `weights` (`path`, `urls`, `sha256`), `key_format`
(`auto`, `diffusers`, `comfy` or `kohya`), `alpha`, `scale` and, for a speed adapter,
`sampling` (`steps`, `sigmas` (steps + 1, ending in 0), `heads` (`grid-interval` or
`by-step`), `cfg` (1), `min_generation_area` (pixels, 1024 to 4096²: the asked size at
1024)). Any number of style adapters stack, each at its own strength, with at most one
speed adapter, whose sampling is locked as above. A bare `.safetensors` is taken as a
style adapter. See [the MiniMax-H3-Image card](../docs/models/minimax-h3-image.md#lora-plug-ins).

- **Do not name a plug-in with a relative `"lora"` string in a preset.** A string
  value is passed to `--lora` as written, so a relative path resolves against the
  working directory, not against the preset's folder the way its file entries do:
  `"lora": "lora/minimax-h3-fl2v-turbo-8step.json"` works only when the host starts
  in `config/`. Pass `--lora` on the command line, as above, or write the entry as an
  object, `"lora": { "path": "lora/minimax-h3-fl2v-turbo-8step.json" }`, which resolves
  against the preset's folder. This holds for every plug-in in `lora/`.

### Wan LoRA plug-ins

The three `wan-*` files (`"type": "wan-lora"`) download their weights on first use,
pinned and SHA-256-checked, to `$TENSORSHARP_MODELS/wan/loras`. Each one is applied
unmerged on top of a base checkpoint and switches the defaults to 4 steps with
guidance off (`--diffusion-steps` and `--cfg` still override):

| File | Plug-in |
|------|---------|
| [`wan-2.2-ti2v-5b-turbo.json`](lora/wan-2.2-ti2v-5b-turbo.json) | TI2V-5B Turbo (Kijai/WanVideo_comfy @8260d429, ComfyUI names, rank 64, with bias and norm differences), for `wan-video-ti2v-5b.json` |
| [`wan-2.2-i2v-a14b-lightning-high.json`](lora/wan-2.2-i2v-a14b-lightning-high.json) | I2V-A14B Lightning, high-noise expert (lightx2v/Wan2.2-Lightning @18bccf88, Seko-V1, rank 64), for the base Wan2.2-I2V-A14B experts (QuantStack Q4_K_M); `wan-video-i2v-a14b.json` loads jayn7's merged lightx2v pair, a different distillation that takes no plug-in |
| [`wan-2.2-i2v-a14b-lightning-low.json`](lora/wan-2.2-i2v-a14b-lightning-low.json) | The same pair's low-noise expert; pass both, each with its own `--lora` |

The keys are `type`, `name`, `variables`, `weights` (`path`, `urls`, `sha256`), `scale`,
`sampling` (`steps`) and, for A14B, `expert` (`high` or `low`). A bare `.safetensors`
works too: it adapts the expert its file or folder name says (`high_noise`,
`low_noise`), or both experts. See [the Wan card](../docs/models/wan.md#lora-plug-ins).
The TensorAgent app embeds these three files and offers them as two plug-ins, Turbo 4-Step
and Lightning 4-Step (the pair under one switch), at the same pinned weights.

## Image generation (MiniMax-H3-Image)

Four configs, one per DiT, with the same text encoder, tokenizer files and image VAE at the same
paths, so switching between them downloads only the DiT. All four default to `ggml_cuda`; pass
`--backend ggml_metal` on a Mac. Measured at 2048x2048, six steps (the
[model guide](../docs/models/minimax-h3-image.md#quantizations) has the full tables):

| Config | DiT | Device it is for | Measured | Against the bf16 DiT |
|---|---|---|---|---|
| [`minimax-h3-image.json`](minimax-h3-image.json) | bf16, 40.2 GB | 46 GB and up | A40: 1.90 s a step, 39.9 GiB peak (42.6 GiB at 4096x4096) | the reference |
| [`minimax-h3-image-q8.json`](minimax-h3-image-q8.json) | Q8_0, 22.0 GB | 46-48 GB GPU, 48 GB Mac | A40: 2.39 s a step, 23.2 GiB peak; M5 Pro: 12.7 s a step, 29.9 GB wired | 22.9-28.4 dB (17.6 on an illustration) |
| [`minimax-h3-image-q5km.json`](minimax-h3-image-q5km.json) | Q5_K_M, 14.6 GB | 20-24 GB GPU | RTX A4500: 3.88 s a step, 16.6 GiB peak, up to 3840x3840 | 21.8 dB mean |
| [`minimax-h3-image-q4km.json`](minimax-h3-image-q4km.json) | Q4_K_M, 12.7 GB | 20 GB GPU for 16-20 MP, 32 GB Mac | RTX A4500: 3.32 s a step, 15.2 GiB peak, up to 4480x4480 | 17.3 dB mean; can add stray lettering |

```bash
TensorSharp.Cli --config config/minimax-h3-image-q5km.json --prompt "..." --output out.png
TensorSharp.Cli --config config/minimax-h3-image-q8.json --backend ggml_metal \
  --image a.png --image b.png --prompt "Put the mug of <Picture 2> on the table of <Picture 1>." --output edit.png
```

A size the device cannot hold is refused before any phase runs (CLI exit `2`, server `507`).
The model's license (the MiniMax-H3-Image Community License Agreement) excludes the United
States, the European Union, the United Kingdom and the Republic of Korea; read
[the model guide](../docs/models/minimax-h3-image.md#license-and-legal-disclaimer) first.

## Agent configs

The `agent-*.json` files turn a model into an **agent** rather than a chat
endpoint: Agent Skills and their bundled scripts, network access for both, the
`shell` / `read_file` / `write_file` / `apply_patch` tool loop, and
host-performed `pip` / `npm` installs are all switched on in one file. They point
at local paths on an Apple Silicon Mac (`ggml_metal`), so change `backend` and the
`variables` block to run them elsewhere. A missing model file downloads from its
upstream repo, pinned by commit and SHA-256.

```bash
TensorSharp.Cli         --config config/agent-gemma-4-12b.json --chat
TensorSharp.Server.Host --config config/agent-qwen3.8-27b.json
```

| File | Model | Speculative decoding |
|------|-------|----------------------|
| [`agent-qwen3.8-27b.json`](agent-qwen3.8-27b.json) | Qwen3.8-27B (UD-Q4_K_XL, 16.4 GB) | Off — the embedded NextN head measured only ~1.04× |
| [`agent-qwen3.6-35b-a3b.json`](agent-qwen3.6-35b-a3b.json) | Qwen3.6-35B-A3B MoE (UD-IQ2_XXS, 11 GB) | Off — MTP measured **2× slower** on this MoE |
| [`agent-qwen4-35b-a3b.json`](agent-qwen4-35b-a3b.json) | Qwen4-35B-A3B MoE (UD-Q4_K_XL, 36.2 GB in two shards, for a 48 GB Mac) | **On** — the optional DFlash2 Q8_0 drafter (0.43 GB), shared with the service presets: up to seven proposals a step, the number chosen from step costs measured once on the machine. Pass `--no-spec` to skip it |
| [`agent-muse-glimmer-1.5-30b.json`](agent-muse-glimmer-1.5-30b.json) | Muse-Glimmer 1.5 30B (INT4 as Q4_K, 15.7 GB) + vision | **On** — the DFlash 2 drafter with the engine's own window; the engine parks it where it does not pay |
| [`agent-gemma-4-12b.json`](agent-gemma-4-12b.json) | Gemma-4 12B (QAT UD-Q4_K_XL, 6.3 GB) | **On** — MTP draft head, auto window 7 |
| [`agent-gemma-4-26b-a4b.json`](agent-gemma-4-26b-a4b.json) | Gemma-4 26B-A4B MoE (QAT UD-Q4_K_XL, 13.3 GB) | Off — no Metal MoE measurement exists yet |

Notes (the files repeat most of these as comments):

- **`--code-exec-allow-network` is the broadest permission here.** Every command
  the model writes gets unrestricted host IP networking, including LAN and
  loopback. Both hosts print a warning at startup. Do not run these configs on a
  server reachable by people you do not trust.
- **Skill scripts and generated commands have separate network switches** —
  `"skills-allow-network"` and `"code-exec-allow-network"`, neither implying the
  other. Both are set, because the `research` and `market-data` skills need the
  first and generated code needs the second.
- **`"skills-dir"` is not optional.** Without it (and without the `TS_SKILLS_DIR`
  environment variable) the host looks only in every `.agents/skills` folder from
  the working directory up to the Git root and then in the `skills/` folder beside
  the binary; this repository has no `.agents/skills` and the `skills/` folder
  beside the binary is empty (the host creates it empty), so a config without this
  key yields an agent with zero skills. These files point at `TensorAgent/skills`: 12 skills, seven of
  which bundle runnable scripts — four Python (`documents`, `research`,
  `slack-gif-creator`, `market-data`), two shell (`web-artifacts-builder` and the
  `playwright` browser-automation wrapper, which needs Node.js/`npx` on the host;
  see [the Playwright guide](../docs/playwright_agent.md)) and one JS template
  (`algorithmic-art`). A path that does not exist is a fatal startup error.
  Command-line `--skills-dir` values replace the configured roots; repeat the flag
  to supply multiple roots. `TENSORSHARP_SKILLS` can also move the configured root.
- **Pin `"temperature"` for a value of your own.** These GGUFs carry
  `general.sampling.temp = 1.0`, which the CLI's chat and the server both use for any
  field left unset. `--code-exec-temperature` does not lower it: it rewrites a
  temperature only while it sits at the hosts' built-in 0.8. The Muse-Glimmer 1.5
  config pins nothing, because the file's values are the ones its publisher recommends.
  The others pin `"repeat-penalty"` to 1.0, so no default brings a penalty back.
- **`--max-tokens` is the generation cap, never the context window**, and it also
  sizes the up-front KV reservation. The window is `"max-context"` (the
  `--max-context` flag; `MAX_CONTEXT` in the `"environment"` block or the shell means
  the same, and the flag wins). Overshooting on Metal is not a slowdown — past
  the working set, ggml latches a sticky error and every later graph fails.
- **The agent works in its own workspace, not in your checkout.** Writes are
  confined to the session workspace and the whole home directory is unreadable, so
  the model has to copy anything it needs in. `"code-exec-unconfined"` is left off
  deliberately; on macOS it downgrades confinement to best-effort.
- **`"skills-max-rounds"` is one shared budget** for skill lookups and shell rounds.
  Naming it at all cancels the automatic raise to 24 that `--code-exec` applies, so
  it is set to 32 — never set it below 24.
- **Gemma-4 cannot use a quantized KV cache.** `Gemma4Model` declines block
  quantization because its circular sliding-window cache helpers are float-only, so
  an explicit `"kv-cache-dtype": "q8_0"` is downgraded to f16 at load with a note on
  stderr. The two Qwen configs do use it, halving a cache Metal charges twice.
- Two options must be a **single comma-separated string** if you add them:
  `"code-exec-packages"` and `"code-exec-install-domains"`. A JSON array becomes a
  repeated flag whose parse is last-one-wins, so only the final entry survives.

One more behaviour the files do not mention: **on the server these models can also
delegate to sub-agents.** Delegation is on by default in the Web UI's chat, and for an
API request that sends `"multi_agent": true`, for every family that renders tool
declarations, which includes every model here.
The model decides whether to spawn a helper, and helpers are read-only (only a
`worker` helper gets write tools, and only with `--agents-allow-worker-tools`); add
`"no-multi-agent": true` to turn delegation off. The CLI has no sub-agents, and no
latency or quality numbers are published for delegation. See
[Multiple agents](../docs/multi_agent.md).

## Video generation with sound (MiniMax-H3)

MiniMax-H3 denoises video **and 32 kHz stereo audio in one packed latent**, so a run
writes an `.mp4` and a matching `.wav`. Both conditioning modes need separate denoisers,
and share the text encoder, video VAE, audio VAE and tokenizer. The single config downloads
the complete set so chat can switch between frame and reference mode without a restart:

```bash
TensorSharp.Server.Host --config config/minimax-h3-fl2va.json

TensorSharp.Cli --config config/minimax-h3-fl2va.json \
  --prompt "a red fox trotting through falling snow, cinematic" --output fox.mp4

# Image-to-video, and first-and-last-frame:
TensorSharp.Cli --config config/minimax-h3-fl2va.json \
  --image start.png --end-image end.png \
  --prompt "a slow cinematic push-in" --output morph.mp4

# References: up to nine, in any mix of stills, clips and soundtracks. The clip
# does not reproduce them; it carries their identity and appearance into a new scene.
TensorSharp.Cli --config config/minimax-h3-fl2va.json \
  --video-mode ref \
  --ref-image person.png --ref-image jacket.png --ref-image street.png \
  --prompt "she walks through a night market, neon reflections" --output out.mp4
```

| Config | Denoiser | VAEs | Text encoder | Modes |
|---|---|---|---|---|
| [`minimax-h3-fl2va.json`](minimax-h3-fl2va.json) | FL2VA primary + Ref2VA sibling (Q4_K) | H3 video **+ H3 audio** | Qwen3-VL-32B + tokenizer | T2V + I2V + first/last frame + references |

Notes:

- **The first run downloads about 46 GB** — both denoisers (10.64 and 10.60 GiB), text
  encoder (16.97 GiB), video VAE (5.21 GB), audio VAE (0.61 GB) and tokenizer files
  (~4.2 MB). The denoisers and text encoder come from unsloth; Comfy-Org is a second
  source for the VAEs. Each network is loaded and released in
  turn, so peak VRAM is `max(...)` and not the sum.
- **Drop the `audio-vae` entry and you still get video**, just silent — that entry is
  what decodes the audio half of the latent.
- **The text encoder ships no tokenizer**, so the config fetches the pinned `vocab.json`,
  `merges.txt` and `tokenizer_config.json` from
  [MiniMaxAI/MiniMax-H3/processor](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe/processor)
  next to the encoder. Manual installs can put them there or point `TS_VIDEO_TOKENIZER`
  at their folder. Without the first two the run stops when the encoder loads. Without
  `tokenizer_config.json` text-to-video still runs, and so do references that
  are all sound recordings, but a keyframe, or a photo or clip reference, is refused
  before the vision tower runs: that file alone defines `<|vision_start|>`,
  `<|image_pad|>` and `<|vision_end|>`, and without them the picture used to be placed
  over the wrong prompt positions and quietly ignored.
- **Steps and guidance are host-specific, so no shipped config sets them.** The server
  takes `--video-steps N` and has no `--cfg` at all; the CLI takes `--diffusion-steps N`
  and `--cfg`. A flag the server does not know is not ignored — it refuses to start —
  so a config carrying a CLI-only key would break `TensorSharp.Server.Host --config`. H3 is
  CFG-distilled and enforces cfg 1.0 itself; its default is 20 steps. For fewer steps,
  add a [Turbo plug-in](#minimax-h3-turbo-plug-ins) to `minimax-h3-fl2va.json`
  (`--lora config/lora/minimax-h3-fl2v-turbo-8step.json`, or the 4-step one), which
  samples exactly the 8 or 4 steps it was distilled for.
- **`video-frames` snaps to the `17k+5` grid** (5, 22, 39, 56, 73, 90 …), not Wan's
  `4k+1`, and fps is pinned to 24.
- **The config leaves the size to the model.** Text-to-video and reference mode run at
  640×384; `--image` and `--end-image` take the canvas from the first keyframe by
  MiniMax's released 768p recipe (1152×768 for a 3:2 photo, 1344×768 for 16:9), which
  keeps a keyframe's faces from smearing at about 2.4-4.2× the video tokens per frame,
  so those runs take several times longer. `--width` and `--height` together (`--video-width` and
  `--video-height` on the server) pin one size for every mode, keyframes included.
- **Frame and reference modes use separate checkpoints.** This config downloads both
  denoisers beside one another; TensorSharp chooses the matching one per request and
  keeps the shared components loaded. A manually installed single-checkpoint folder can
  still run only the mode for which that denoiser was built.
- **Ref2VA takes up to nine references in any mix** — `--ref-image` (a still),
  `--ref-video` (a clip, or a folder of frames), `--ref-audio` (a soundtrack), and
  `--ref-video-audio` to give the i-th `--ref-video` its own sound. Each takes its own
  stretch of the shared timeline before the generated clip and keeps its own aspect
  ratio, so every reference you add lengthens the packed sequence the DiT attends over.

## Video generation, video-only (Wan)

Wan generates **video alone**, from three cooperating networks instead of H3's four,
and a config file is still the easiest way to run it — it names them all and
downloads whatever is missing:

```bash
# Text-to-video and image-to-video, 4-step distilled. Start here.
TensorSharp.Server.Host --config config/wan-video-ti2v-5b-turbo.json

TensorSharp.Cli --config config/wan-video-ti2v-5b-turbo.json \
  --prompt "a red fox trotting through falling snow" --output fox.mp4

# Image-to-video: the image becomes frame 0 and the prompt drives the motion.
TensorSharp.Cli --config config/wan-video-ti2v-5b-turbo.json \
  --image first_frame.png --prompt "she turns and smiles" --output clip.mp4
```

| Config | DiT | VAE | Text encoder | Modes |
|---|---|---|---|---|
| [`wan-video-ti2v-5b-turbo.json`](wan-video-ti2v-5b-turbo.json) | TI2V-5B Turbo (4-step) | Wan 2.2 | UMT5-XXL | T2V + I2V |
| [`wan-video-ti2v-5b.json`](wan-video-ti2v-5b.json) | TI2V-5B (50-step) | Wan 2.2 | UMT5-XXL | T2V + I2V |
| [`wan-video-i2v-a14b.json`](wan-video-i2v-a14b.json) | A14B high **+** low noise | Wan 2.1 | UMT5-XXL | I2V only |

Notes:

- **The VAEs are not interchangeable.** TI2V-5B uses the Wan **2.2** VAE (48-channel
  latent, 16×16×4 compression); A14B and the Wan 2.1 models use the Wan **2.1** VAE
  (16-channel, 8×8×4). Each config names the right one.
- **UMT5-XXL is shared** by every Wan model, so the ~6 GB encoder downloads once and
  the other Wan configs reuse it from `${modelRoot}`.
- **A14B needs both experts.** They are auto-paired by their `high_noise`/`low_noise`
  names when they sit in the same folder; `video-dit2` in the config is what lets the
  second one auto-download.
- **Turbo/Lightning/distilled checkpoints are detected from the file name** and
  switch to 4 steps with guidance off — around 25× fewer DiT passes. The startup log
  prints `step-distilled checkpoint detected`; `--diffusion-steps` / `--cfg` override
  it.
- Each network is loaded and released in turn, so peak VRAM is
  `max(text encoder, DiT, VAE)` rather than their sum.
- `video-frames` is snapped to `4k+1`. Halving it is the cheapest quality-neutral
  saving: self-attention is O(tokens²), so 121 → 61 frames is roughly 4× less
  attention work and half the VAE decode.
