# media-eval: speed and quality of image and video generation engines, on the same cases

One driver runs any engine for a list of seeded cases and records what happened; a second program scores the outputs;
a third writes the tables. It compares TensorSharp's diffusion families with the other engines that run the same
weights, on any machine; the numbers of a report come from its records (nothing is typed by hand).

| File | What it does | Runs with |
|---|---|---|
| `media_eval.py` | Plans and runs suites: one engine process per request, arms in rotated order, one JSON line per request | system `python3` (standard library only) |
| `runner.py` | Starts one engine process (or one server session) inside the machine's job lock, samples memory, enforces the memory guard and the timeout | system `python3` |
| `engines.py` | Engine adapters: command lines and log readers for TensorSharp (`TensorSharp.Cli`, `TensorSharp.Server.Host`), stable-diffusion.cpp (`sd-cli`, `sd-server`) and mflux (MLX; Qwen-Image only) | |
| `ticket.sh` | Repeats a `media_eval.py` command inside the machine's job lock, several requests per ticket (`--no-wrap --budget`) | bash |
| `tools/mlx_kernel_bench.py` | MLX kernel throughput at the Qwen-Image DiT's shapes per activation dtype (attributing an MLX engine's step time) | an MLX venv |
| `families.py` | Model sets: the files of each runnable configuration, with the SHA-256 TensorSharp's configs pin | |
| `cases/*.json` | The cases, sizes, suites and sessions of each family; `cases/prompts.json` is the shared prompt set | |
| `machines/*.example.json` | A machine: model root, job wrapper, memory guard, and its ARMS (one way of running one engine). Copy one to `machines/<name>.json` and set its paths: git ignores the copy, which names one computer's own directories | |
| `score.py`, `textmatch.py` | Program-computed quality: CLIP, OCR, PSNR/SSIM/LPIPS, edit and video metrics | the metrics venv |
| `sheets.py` | Contact sheets: every arm's output of a cell side by side, labeled | the metrics venv |
| `summarize.py` | Markdown tables (median, min-max, n) from the run and score files | system `python3` |
| `setup-metrics.sh`, `requirements-metrics.txt` | Creates the metrics venv with uv | |
| `tests/` | Unit tests of the log readers, the planner and the text matcher (`python3 -m unittest discover -s eng/media-eval/tests`) | system `python3` |

Generated files (run records, outputs, logs, scores, sheets) belong in an ignored directory (`artifacts/...`); only the
tools are committed.

## Families, cases and suites

| Family (`cases/`) | Model sets (`families.py`) | Cases |
|---|---|---|
| `qwen-image` | `qwen-image-2.1-q4km` (base, 40 steps), `qwen-image-2.1-turbo-q5ks` and `-q8` (8 steps) | 14 text-to-image prompts; `edit-recolor`, `edit-recolor-seed-noise` (the same-noise parity arm), `edit-masked`, `edit-small-crop`, `edit-two-ref`; session `repeat4` |
| `h3-image` | `minimax-h3-image-q4km`, `-q8`, `-bf16` (6 steps, guidance 1) | the same 14 prompts; the same edits with `<Picture n>` prompts; session `repeat4` |
| `h3-video` | `minimax-h3-fl2va-q4k` (20 steps, audio on) | `t2v-fox`, `t2v-market`, `i2v-lake`, `fl2v-lake` |

The prompt set (`cases/prompts.json`, English and Chinese): lettering with known strings in English (`en-neon`,
`en-storefront`, `chart`, `small-text`) and Chinese (`zh-teahouse`, `zh-poster`), a portrait, hands, a crowded scene, a
product shot, a chart-like layout, small print, a long prompt (about 190 words), a landscape, an illustration and a
Chinese-language scene. A case's `ocr` lists the strings the picture must show and `clip_text` is the English
description the CLIP score uses when the prompt is Chinese or longer than CLIP reads.

Sizes are named per family (`sizes` in the cases file): Qwen-Image `std` 1024x1024 and `large` 2048x2048 (its native
size); MiniMax-H3-Image `std` 2048x2048 and `large` 4096x4096; MiniMax-H3 `std` 640x384x22 frames, `large` 640x384x107
and `wide` 1152x768x22. Suites (`media_eval.py list --cases <file>` prints them): `smoke`, `timing` (one cell, 1 warm-up
+ 3 measured requests per arm), `quality` (every prompt x seeds 42 and 7), `large`, `edit`, `edit-timing`,
`edit-parity`, `edit-masked`, and for Qwen-Image `timing-base` and `quality-base` (the 40-step checkpoint).

Edit and keyframe cases start from SOURCE pictures: text-to-image outputs of one arm (`"source_arm"` in the machine
file), made once per output directory (`<out>/sources/`) and then given to every engine as the same file. Copy
`<out>/sources/` to another machine to give it the same sources. Masks are drawn by the driver from the case's
normalized `mask_box`.

## Running it

```bash
# 0. once per machine: the metrics venv, and its own machine file, from an example (then set the paths in it)
bash eng/media-eval/setup-metrics.sh ~/media-eval-venv
cp eng/media-eval/machines/mac.example.json eng/media-eval/machines/mac.json
E="python3 eng/media-eval/media_eval.py"; M=eng/media-eval/machines/mac.json; O=artifacts/media-eval/mac

# 1. what would run
$E list --cases eng/media-eval/cases/qwen-image.json
$E plan --machine $M --cases eng/media-eval/cases/qwen-image.json --suite timing --arms ts-metal,sdcpp-metal --out $O

# 2. run suites (each engine process takes the machine's job lock by itself; an interrupted run continues)
$E run --machine $M --cases eng/media-eval/cases/qwen-image.json --suite timing  --arms ts-metal,sdcpp-metal --out $O
$E run --machine $M --cases eng/media-eval/cases/qwen-image.json --suite quality --arms ts-metal,sdcpp-metal --out $O
$E run --machine $M --cases eng/media-eval/cases/qwen-image.json --suite edit    --arms ts-metal,sdcpp-metal --out $O
$E session --machine $M --cases eng/media-eval/cases/qwen-image.json --session repeat4 --arms ts-metal,sdcpp-metal --reps 3 --out $O

# 3. score, sheets, tables
PY=~/media-eval-venv/bin/python
$PY eng/media-eval/score.py  --runs $O/runs/mac-qwen-image.jsonl --out $O/scores/mac-qwen-image.jsonl
$PY eng/media-eval/sheets.py --runs $O/runs/mac-qwen-image.jsonl --scores $O/scores/mac-qwen-image.jsonl --out $O/sheets
python3 eng/media-eval/summarize.py --runs $O/runs/*.jsonl --scores $O/scores/*.jsonl --out $O/media.md
```

On a busy lock queue, run several requests per ticket instead of one (the driver itself runs inside the lock and stops
starting requests after the budget; the same command continues in the next ticket):

```bash
eng/media-eval/ticket.sh "<queue command>" 600 run --machine $M --cases eng/media-eval/cases/qwen-image.json \
    --suite timing --arms ts-metal,sdcpp-metal --out $O --cooldown 3
```

Useful `run` options: `--case 't2i-zh-*'` (glob, repeatable), `--variant`, `--seed`, `--size`, `--warmup`, `--reps`,
`--redo`, `--cooldown SECONDS` (pause between engine processes, outside the lock; default 10), `--cold` (evict the
model files from the page cache before each process; needs `"evict"` in the machine file), `--no-hash` (smoke runs).

### A machine file

```json
{
 "machine": "nvidia",                               // names the run file: <out>/runs/nvidia-<family>.jsonl
 "models": "~/models",                              // TENSORSHARP_MODELS layout; <root>/<family>/<file> and <root>/<file> are also searched
 "wrap": ["~/bin/gpu-queue"],                       // every engine process runs as: <wrap...> python3 runner.py <job.json>; [] without a queue
 "evict": ["python3", "-I", "~/bin/evict.py"],      // for --cold: called with each model file, drops it from the page cache
 "guard": {"rss_gb": 44},                           // macOS: {"wired_gb": 44}; the process group is stopped past it
 "source_arm": "ts-cuda",
 "arms": {
  "ts-cuda":      {"kind": "tensorsharp", "root": "~/TensorSharp", "backend": "ggml_cuda"},
  "ts-cuda-int8": {"kind": "tensorsharp", "root": "~/TensorSharp", "backend": "ggml_cuda", "args": ["--diffusion-products", "int8"]},
  "sdcpp-cuda":   {"kind": "sdcpp", "root": "~/engines/stable-diffusion.cpp", "bin": "build/bin", "args_h3-image": ["--vae-tiling"]}
 },
 "model_sets": {"h3-image": {"base": "minimax-h3-image-bf16"}}   // optional: another model set than the default for a family/variant
}
```

An arm may carry `"args"` (appended to every command), `"args_<family>"`, `"env"`, and `"model_sets"` of its own. A file
role can be pinned to a path: `"files": {"minimax-h3-image-q4km.dit": "/abs/path.gguf"}`. `families.py` lists the model
sets with the SHA-256 each file must have; a run records every file's bytes and SHA-256 and whether it equals the pin.

## What a request records

`<out>/runs/<machine>-<family>.jsonl`, one line per engine process (and one per request of a server session):

- identity: machine, host (CPU, memory, GPUs, cgroup limits), arm with its definition, engine revision (`git rev-parse`
  of the engine's tree and of its ggml), model set and files (bytes, SHA-256, pin match), the exact command and the
  environment additions, date, load average before and after;
- the cell: case, variant, size, seed, repetition, whether it was the warm-up, the request as sent (prompt, size, steps,
  references with their SHA-256, mask box);
- timing: wall time of the process (measured inside the lock), and the engine's own stage times as its log prints
  them: `load`, `text`, `vision`, `vae_encode`, `steps` (each step), `step_first`, `step_steady_median` (median of steps
  2..N), `denoise`, `decode`, `audio_decode`, `engine_total`. A stage an engine does not print is absent, never estimated;
- memory, sampled every 2 s: on macOS the process tree's peak physical footprint (and the kernel's lifetime peak), peak
  RSS, the system's peak wired memory with its value before the process started (Metal and MLX buffers are wired
  memory outside the footprint) and the lowest free+inactive memory; on Linux peak RSS, each GPU's peak used memory
  and the process tree's own GPU memory (`nvidia-smi --query-compute-apps`);
- the engine's placement lines (TensorSharp's `[diffusion-residency]` plan, backend and prefix-cache lines;
  stable-diffusion.cpp's auto-fit plan, compute buffer sizes, flash-attention and warning lines): read them before
  trusting a comparison;
- the output: path, bytes, SHA-256, pixel size; `status`: `ok`, `refused` (TensorSharp exit code 2 with its message),
  `unsupported` (the adapter knows the engine has no such mode; nothing was run), `not_measured` (weights not local),
  `failed`, `guard` (memory guard), `timeout`.

Noise: Qwen-Image seeds draw Philox noise in TensorSharp and in stable-diffusion.cpp with `--rng cuda`; MiniMax-H3 and
MiniMax-H3-Image draw CPU `torch.randn` noise in TensorSharp and in stable-diffusion.cpp with `--rng cpu`. Two arms with
the same noise class and seed start from the same latent, and their pair is scored as `same noise`. TensorSharp keys a
Qwen-Image EDIT's noise to its reference pictures by default; `edit-recolor-seed-noise` sets
`TS_QWEN21_EDIT_NOISE=seed` to compare pixels with engines that draw an edit from the seed alone. The base Qwen-Image
checkpoint's schedule is passed to stable-diffusion.cpp as explicit `--sigmas` (the published scheduler, as TensorSharp
samples it), Turbo's and MiniMax-H3-Image's through its presets, so every engine denoises the same schedule.

## Quality, by program (`score.py`)

| Metric | Definition | Checkpoint |
|---|---|---|
| `clip` | 100 x cosine of the picture and the case's `clip_text` (else its prompt); videos: mean and minimum over up to 8 evenly spaced frames | open_clip `ViT-L-14-quickgelu`, pretrained `openai` (OpenAI CLIP ViT-L/14; text truncated at 77 tokens: flagged) |
| `ocr_exact`, `ocr_similarity` | share of the case's `ocr` strings found exactly in the recognized text; mean of 1 - normalized edit distance to the best-matching part of it (case, spacing and punctuation ignored; simplified or traditional spelling accepted where the case lists both) | RapidOCR, PP-OCRv6 detection + recognition (`medium`), ONNX Runtime, CPU |
| `psnr`, `ssim`, `lpips` between two arms | 8-bit RGB PSNR; SSIM on luma with Gaussian weights; LPIPS | scikit-image; lpips 0.1 `alex` |
| `clip_directional` (edits) | cosine of (result - source) in CLIP image space and (target text - source text) | CLIP as above |
| `source_psnr_outside`, `preserved_exact` (edits) | result against the source outside the case's box; for a masked edit whether every pixel outside the mask is the source's | |
| `temporal_lpips`, `warp_error` (video) | mean LPIPS between consecutive frames; mean absolute error between a frame and the next one warped back along Farneback flow | lpips; OpenCV |
| audio (video) | present, seconds, rate, channels, peak, RMS of the file's audio stream (or the `.wav` beside it); `audio_cosine` between two arms | PyAV |

Numerical parity of TensorSharp's own components against an F32 reference on identical inputs is measured by the
repository's probes, not by this harness: `eng/validation/QwenImage21DenoiserAB` (`--out` on one backend, `--against`
on another: relative L2 of the denoiser's velocities, real weights), `eng/QwenImage21CompanionProbe` (`dit-parity`),
`eng/validation/MiniMaxH3ImageAB`, `eng/validation/MiniMaxH3DitProbe` with `minimax-h3-full-dit-reference.py`. Record
their relative L2 per component beside the tables.

The scores are evidence, not a verdict: CLIP reads 77 tokens and no fine detail, OCR misreads stylized lettering in
every engine's pictures alike, and pixel metrics between two engines mean parity only when both started from the same
noise. The contact sheets are for the eyes.

## Limits

- A fresh process per request measures a cold engine with a warm page cache (unless `--cold`); on macOS the page cache
  cannot be evicted without root, so the Mac has no cold-file arm. Sessions measure a loaded process.
- stable-diffusion.cpp's progress bar rounds a step to three digits; its `steady_step_from_total` (sampling total minus
  the first step, over the rest) is recorded beside the per-step values.
- A masked reference edit has no stable-diffusion.cpp CLI equivalent for these families and is recorded `unsupported`.
- mflux prints no stage times: its steps are timed from timestamped progress lines, and what precedes the first step
  (imports, weights, text encode) and follows the last (decode, saving) is recorded as `before_denoise` /
  `after_denoise`. It draws its own noise and runs its own weight format, so its pictures are scored, never
  pixel-compared.
- Engines without an adapter here (ComfyUI, diffusers) are not measured by this harness yet; an adapter is a class in
  `engines.py` with `cli_job`, `parse`, `identity` and optionally `server_job`/`server_request`.
- A machine whose CPU quota is shared (a container on a rented host) can stall an engine's threads without the records showing
  it: `load_average_before/after` is all a record carries.
