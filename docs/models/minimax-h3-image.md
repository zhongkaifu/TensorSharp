# MiniMax-H3-Image

[English](minimax-h3-image.md) | [中文](minimax-h3-image_zh-cn.md)

## License and legal disclaimer

> **Important — MiniMax-H3-Image is subject to a separate third-party license.** Before downloading, running, deploying, modifying, redistributing, or using MiniMax-H3-Image or its outputs with TensorSharp, you must review and comply with the [MiniMax-H3-Image Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE), its Acceptable Use Policy, and all applicable laws and regulations.
>
> The community license expressly excludes the **United States, European Union, United Kingdom, and Republic of Korea (South Korea)** from its licensed territory. It does **not** authorize covered use in those territories. It also requires separate written authorization from MiniMax when the annualized revenue of you and your affiliates exceeds USD 1 million or when you provide hosted services to third parties, and it prohibits using outputs to improve other AI models. Consult the official license for the full terms and any changes.
>
> TensorSharp is an independent inference engine. Its technical compatibility with MiniMax-H3-Image does **not** grant a license, waive restrictions, or imply authorization or endorsement by MiniMax. **You are solely responsible for determining whether your intended use is permitted and for all risks, consequences, claims, penalties, damages, and other liabilities arising from your use or noncompliance. To the fullest extent permitted by applicable law, TensorSharp, its authors, contributors, and maintainers disclaim any responsibility or liability for your use of MiniMax-H3-Image, its outputs, or any violation of its license or applicable law.** This notice does not override the MiniMax license or limit liability where such limitation is prohibited by law.

MiniMax-H3-Image is MiniMax's text-to-image and image-editing model built from the MiniMax-H3 video
model: the same 33B single-stream DiT (50 blocks, hidden 5376, 56 heads of 128) with
its audio stream removed, the same Qwen3-VL-32B text encoder (layer-50 hidden
states), and a new image VAE whose 2-D ViT decoder reads the H3 latent space. It is
distilled to **six Euler steps with guidance 1**: the final layer carries one output
head per step of the checkpoint's own sigma grid, and there is no negative prompt.
It works from about 4 MP to 20 MP and is best around 16 MP (4096x4096, 4736x3552,
5024x3360, 5472x3072, 6272x2688).

TensorSharp runs text to image and editing (up to 16 reference pictures, [Editing](#editing))
on its shared diffusion runtime (`TensorSharp.Models.SharedDiffusion`: the MiniMax-H3-Image
family, its text encoder with the vision tower, denoiser and VAE encoder and decoder, run
phase by phase by one pipeline) on `ggml_cuda`, `ggml_metal` and `ggml_cpu`, end to end. It
has been run with real weights on `ggml_cuda` (an H100 and an A40) and on `ggml_metal` (an
M5 Pro); `ggml_cpu` runs the same programs (validated on small synthetic checkpoints; with
real weights it takes tens of minutes a picture). Text to image and editing also run on `cuda`
(direct CUDA), on one GPU or several ([Several GPUs](#several-gpus)), measured on two RTX PRO
4000s. An edit can be limited to a selection of `<Picture 1>` with a mask
([Masked edits](#masked-edits)), and the chat hosts edit across turns ([Multi-turn](#multi-turn)).

| Component | File | Source |
|---|---|---|
| Diffusion transformer (bf16, as released) | `minimax_h3_image_pruned_bf16.safetensors`, 40.2 GB | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/diffusion_models) |
| Text encoder (shared with MiniMax-H3) | `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`, 16.97 GiB, with `vocab.json`, `merges.txt`, `tokenizer_config.json` | [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF), [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/processor) |
| Image VAE | `minimax_h3_image_vae_fp16.safetensors`, 1.17 GB | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/vae) |

Smaller denoisers, Unsloth's GGUFs of the same pruned DiT, run with the same text encoder and
VAE: [Quantizations](#quantizations) has their measured quality and speed and the config for
each, and the TensorAgent app lists two of them ([TensorAgent](#tensoragent)).

The denoiser is read from the safetensors file directly, in its original tensor
names: there is no GGUF to make. A GGUF holding the same tensors (for a smaller
quantization) loads as well; it is recognised by its tensors (the H3 DiT with no
`audio_patch_proj`). That includes the GGUFs ComfyUI-GGUF's converter writes, such
as [unsloth/MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF):
they declare `general.architecture = hyvid`, a label that never names this model, so
the tensors decide. ComfyUI's own quantized repacks (`*_int8_convrot`, `*_w4a8`)
store the projections in formats ggml has no type for and are refused with a
message naming the bf16 file.

## Run

```bash
TensorSharp.Cli --config config/minimax-h3-image.json \
  --prompt "A red paper lantern glowing in a snowy courtyard at dusk, a wooden sign that reads \"冬至\"" \
  --width 4096 --height 4096 --diffusion-seed 7 --output lantern.png

TensorSharp.Server.Host --config config/minimax-h3-image.json
```

[`config/minimax-h3-image.json`](../../config/minimax-h3-image.json) downloads the
three files on first use (about 58 GB) and pins their revisions and SHA-256. The
text encoder is the file [`config/minimax-h3-fl2va.json`](../../config/minimax-h3-fl2va.json)
downloads, so the two configurations share it. The text encoder and VAE are found
beside the denoiser or passed with the MiniMax-H3 companion flags,
`--video-text-encoder` and `--video-vae` (`TS_VIDEO_TEXT_ENCODER`, `TS_VIDEO_VAE`).

The server serves it on the image routes (`/api/image-generate`, `/api/image-edit` and their
`/stream` forms) like Qwen-Image-2.1, and on the OpenAI-shaped `/v1/images/generations` and
`/v1/images/edits` in the shapes SGLang serves (MiniMax's `examples/t2i.py` and
`examples/edit.py` work unchanged against them; [API examples](../../TensorSharp.Server.Host/API_EXAMPLES.md#openai-image-routes-v1imagesgenerations-v1imagesedits)).
The ComfyUI node pack has a
launch profile for it, `minimax-h3-image` (`examples/comfyui/profiles/`), for the
**TensorSharp Image** node, and `minimax-h3-image-int8` with int8 projections
(`--diffusion-products int8`, [Performance](#performance)).

Request settings:

- **Size**: 2048x2048 when a request names none (what ComfyUI's template opens at);
  sides must be multiples of 32.
- **Steps**: 6 by default, the distilled count. Other counts run (a step spanning
  several grid intervals takes the dt-weighted mean of their heads, as ComfyUI
  does) but are not what the checkpoint was trained for.
- **Guidance**: fixed at 1. A `cfg` above 1 or a negative prompt is refused.
- **Seed**: the initial latent is drawn exactly as ComfyUI's KSampler draws it
  (CPU `torch.randn` with `torch.manual_seed(seed)`), so the same seed starts from
  the same latent in both.

## Quantizations

[unsloth/MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/tree/0d25c7349e007529691bbc0f4426b579fce7de01)
(at `0d25c734`) quantizes Comfy-Org's pruned DiT; a GGUF loads as the bf16 file does, beside the
same text encoder and VAE. Four DiTs have a config, each pinned by revision and SHA-256 and sharing
the other files (same paths):

| DiT | File, bytes | Config | Runs on (measured) |
|---|---|---|---|
| bf16 | `minimax_h3_image_pruned_bf16.safetensors`, 40,234,657,162 | [`minimax-h3-image.json`](../../config/minimax-h3-image.json) | A40 46 GB to 4096x4096, H100; not a 48 GB Mac |
| Q8_0 | `minimax_h3_image_pruned-Q8_0.gguf`, 22,026,760,928 | [`minimax-h3-image-q8.json`](../../config/minimax-h3-image-q8.json) | A40 46 GB, M5 Pro 48 GB; refused on 20 GB |
| Q5_K_M | `minimax_h3_image_pruned-Q5_K_M.gguf`, 14,599,107,296 | [`minimax-h3-image-q5km.json`](../../config/minimax-h3-image-q5km.json) | RTX A4500 20 GB to 3840x3840 |
| Q4_K_M | `minimax_h3_image_pruned-Q4_K_M.gguf`, 12,721,119,968 | [`minimax-h3-image-q4km.json`](../../config/minimax-h3-image-q4km.json) | RTX A4500 20 GB to 4480x4480, A40, M5 Pro |

**Quality.** The same prompt, seed and size (2048x2048, six steps) against the bf16 DiT: four
prompts (a portrait, a sign and banner with Chinese and English text, a landscape, a watercolour
illustration), PSNR of the 8-bit RGB picture and SSIM.

| DiT | RTX A4500 (`ggml_cuda`) against bf16 on `ggml_cpu`, mean of four | A40 (`ggml_cuda`) against bf16 on the A40: portrait / text / landscape / illustration |
|---|---|---|
| Q8_0 | does not fit 20 GB | 27.7 / 22.9 / 28.4 / 17.6 dB |
| Q6_K | 21.84 dB / 0.840 | |
| Q5_K_M | 21.81 dB / 0.835 | |
| UD-Q4_K_XL | 19.65 dB / 0.791 | |
| Q4_K_M | 17.29 dB / 0.725 | 18.9 / 16.2 / 21.6 / 13.3 dB |
| Q3_K_M | 17.06 dB / 0.703 | |

A six-step distilled sampler turns a small difference in a step into a moved composition, so even
the best quantizations sit at 17-28 dB: Q8_0 against bf16 on the same CPU backend is 26.7 dB, and
the same Q6_K weights on CUDA against CPU are 29.3 dB. Differences of 1-2 dB between the top
quantizations are within that; the 4-5 dB down to Q4_K_M and Q3_K_M are not. Every picture is
coherent and follows its prompt. Q8_0 keeps bf16's composition in all four; Q5_K_M and Q6_K are
near copies of the portrait and write the banner cleanly; Q4_K_M changes faces and objects and, in
the text prompt, adds a second sign of garbled lettering; Q3_K_M shrinks the banner and adds a
garbled line.

**Speed and memory on 20 GB.** One RTX A4500 (`ggml_cuda`, sm_86), 2048x2048, six steps, the
runtime's defaults (the text encoder is released before the denoise there). A step is the median of
steps 2 to 6 over three fresh processes; the CLI picture is the whole process; the warm picture is
a server's second and third request (each re-uploads the DiT, which cannot stay beside the
encoder); the peak is the process's, CUDA context included.

| DiT | Per step | CLI picture | Warm server picture | Peak | Largest square that runs |
|---|---:|---:|---:|---:|---|
| Q3_K_M | 3.68 s | 30.4 s | 29.5 s (a noisy spell on the shared host) | 15.2 GiB | 4480x4480 |
| Q4_K_M | 3.32 s | 28.6 s | 24.8 s | 15.2 GiB | 4480x4480 (18.9 GiB) |
| UD-Q4_K_XL | 3.66 s | 31.5 s | 26.4 s | 15.6 GiB | 4096x4096 |
| Q5_K_M | 3.88 s | 32.0 s | 27.6 s | 16.6 GiB | 3840x3840 (19.0 GiB) |
| Q6_K | 4.22 s | 34.5 s | 30.2 s | 17.4 GiB | 3328x3328 (19.2 GiB) |
| Q8_0 | refused | | | | none: its DiT alone is 22.0 GB |

Every picture was the same, bit for bit, as the earlier native path's at the same seed, and a size
the card cannot hold is refused before any phase runs ([Memory](#memory)). The A40 and M5 Pro
timings are under [Performance](#performance).

**Which one.** 20-24 GB GPU: Q5_K_M (the closest that fits, clean text), or Q4_K_M for 16-20 MP
output. 32 GB Mac: Q4_K_M (the text encoder's phase, 18.9 GB with its working memory, is the
largest; Q8_0's denoise is past a 32 GB Mac's GPU working set). 46-48 GB GPU or 48 GB Mac: Q8_0.
80 GB and up: bf16.

## Editing

```bash
TensorSharp.Cli --config config/minimax-h3-image.json \
  --image studio.png --image poster.png --width 2048 --height 2048 --diffusion-seed 1234 \
  --prompt "Hang <Picture 2> as a framed print on the wall behind the two hosts of <Picture 1>." \
  --output edit.png
```

An edit takes up to 16 reference pictures (`--image`, repeated; `imagePaths` or the
`image` parts on the server). The prompt names them `<Picture 1>`, `<Picture 2>`, ... in the
order they are given, and is used verbatim. TensorSharp follows MiniMax's own pipeline as
diffusers implements it (main d5df05ed), which conditions on every picture twice:

- **Copies.** Each picture is read upright (EXIF orientation applied) as RGB. A side
  under 32 pixels is refused. The *VAE copy* keeps the picture when its short edge is
  1024 to 2048 pixels, otherwise it is scaled to the nearer bound with both sides rounded
  to 32; the *vision copy* is scaled to a short edge of exactly 1024 and then fitted by the
  Qwen3-VL processor's rule (sides multiples of 32). Both use Pillow's Lanczos on 8 bits
  (the processor's own step uses Pillow's bicubic), byte for byte. References are never
  resized to the output.
- **Text encoder.** For each picture the label `Picture i: `, then its vision block
  (`<|vision_start|>`, one `<|image_pad|>` per merged 32x32 patch, `<|vision_end|>`),
  then the prompt; label and prompt rows are tagged text, the vision blocks image. The
  vision tower's output replaces the pads and its DeepStack taps join after the first
  three layers. A 1024x1024 vision copy is 1,024 rows, so many pictures make a long
  sequence; past about 2,000 rows the trunk computes its attention scores a block of
  query rows at a time (the same scores, in pieces of at most 1 GiB).
- **VAE encoder.** The VAE copy (cropped to whole 16-pixel cells) goes through the image
  VAE's encoder (the H3 causal 3-D CNN at one frame) in 256-pixel tiles overlapping by at
  least 64; the tiles' moments are blended as diffusers blends them and form the
  posterior. A sample of it (rounded to float16, cropped to whole 2x2 patches, normalized)
  is the reference's latent, noised to t = 0.999 and held there for every step.
- **Packed sequence.** `[text | references | target]`: reference k is one step of the time
  axis after the text with its own aspect-normalized grid, the target after the last
  reference. Text and target run at t = 1 - sigma, the references at 0.999.
- **Seed.** One CPU torch generator per request draws, in MiniMax's order, each
  reference's posterior sample, then the target's noise, then each reference's noise. An
  edit therefore never restarts from its source picture's noise.
- **Size.** `--width`/`--height` (multiples of 32, at most 20 MP); `--keep-source-size`
  returns `<Picture 1>`'s exact size; otherwise `<Picture 1>`'s aspect at the request's
  area (the server's 2048x2048 default), or on the CLI its VAE copy's size. An edit below
  2048x2048 samples on a larger canvas of the same aspect (diffusers'
  `min_generation_area`) and is resized back with Lanczos; a speed plug-in's own floor
  replaces it (pDMD's is 1024 pixels: its edits sample at the asked size, as its diffusers
  pipeline does). Text to image keeps its own size (no floor); a masked edit's selection
  has its own rule (below).
- **Refusals.** `cfg` above 1, a negative prompt, more than 16 references, a side under
  32 pixels, and, before anything runs, an edit whose references make its text encoding
  or its denoising step need more than the device's free memory (the message names the
  rows; fewer or smaller references fit). This is the one check every request gets, a
  picture from words included: a step that fits the free memory runs even when the plan
  says it uses some of the headroom.

Each reference costs rows twice: about 1,024 text rows for its vision block and, in the
DiT, (VAE copy / 32)² rows (1,024 for a 1024x1024 copy, 4,096 for 2048x2048). Sixteen
1024x1024 references beside a 2048x2048 target are about 37,000 DiT rows, nine times a
text-to-image step's; attention grows with the square.

### Reference floor (opt-in)

```bash
TensorSharp.Cli --config config/minimax-h3-image-q4km.json --lora config/lora/minimax-h3-image-pdmd-2step.json \
  --image kitchen.png --image teapot-448.png --width 1024 --height 1024 --reference-floor 512 \
  --prompt "Put the blue teapot from <Picture 2> on the center of the wooden table in <Picture 1>." --output edit.png
```

MiniMax's pipeline scales every reference up to a 1024-pixel short side (both copies above), so a 384x384 photo costs
the rows of a 1024x1024 one: about 1,024 text rows and 1,024 DiT rows. `--reference-floor N` (the request field
`referenceFloor`, 256 to 1024) lowers that floor: a picture whose short side lies between N and 1024 keeps its own
size (the vision copy rounded to the processor's 32-pixel grid), a smaller one is scaled up to N, and a larger one is
treated as before. Unset, every copy is diffusers' own, byte for byte. Only MiniMax-H3-Image takes it (`/api/models`
reports `image.referenceFloor: { "min": 256, "max": 1024 }`); other models refuse it, as does a request without
pictures. In a cropped masked edit `<Picture 1>` is the crop, so a small crop keeps its size too. The TensorAgent app
sends 512 with **Faster edits with small photos** on (Settings; off by default).

Measured with Q4_K_M, the same seeds, against the default floor (`ggml_metal` on the M5 Pro, `ggml_cuda` on the A40):

| Edit | Default (1024) | Floor 512 | Own size (256) |
|---|---:|---:|---:|
| pDMD, 1024x1024: kitchen 1024x1024 + teapot 448x448, M5 Pro | 64.8 s | 40.1 s | 38.6 s |
| pDMD, 1024x1024: kitchen + cat 320x320 + teapot 448x448, M5 Pro | 96.7 s | | 41.7 s |
| pDMD, crop of a 1254x1254 sticker + two 384x384 references, M5 Pro | 163.0 s | | 62.2 s |
| the same, A40 | 33.1 s | | 19.2 s |
| six steps, 2048x2048: kitchen + teapot 448, A40 | 39.8 s | | 31.2 s |
| six steps, 2048x2048: kitchen + man 384x384, A40 | 40.1 s | | 30.7 s |

The time goes where the rows go: in the sticker edit the conditioning fell from 3,259 rows to 533 and a step from 54.4 s
to 20.9 s. The pictures kept their subjects, objects and light in 7 of 8 runs at the photos' own size (four edits, two
seeds, the same on both backends). In the eighth (the kitchen and the 448-pixel teapot, seed 2) the model reframed
the scene as a close-up of the teapot, on both backends; at a floor of 512 that seed kept the kitchen's framing, as did
seed 1. The model was trained on 1024-pixel references, so a smaller one can change a result in ways the default does
not; 512 is the tested value, and the floor stays opt-in.

### Reference KV reuse (opt-in, approximate)

```bash
TensorSharp.Cli --config config/minimax-h3-image-q4km.json --lora config/lora/minimax-h3-image-pdmd-2step.json \
  --image kitchen.png --image cat.png --image teapot.png --width 1024 --height 1024 --reuse-reference-kv \
  --prompt "The orange cat from <Picture 2> sits on the wooden table in <Picture 1> next to the blue teapot from <Picture 3>." \
  --output edit.png
```

The DiT attends over the whole `[text | references | target]` sequence with no mask, so the reference rows change
every step with the target they attend, and every step computes every row. `--reuse-reference-kv` (the request field
`reuseReferenceKv`) approximates that, as Sol-H3 and vLLM-Omni's reference KV cache do: the first step runs the whole
sequence and keeps the reference rows' keys and values of every block (F16, as the attention reads them); every later
step computes only the prompt's and the target's rows, which attend those kept keys and values beside their own. The
first step is the default's bit for bit; the later ones are the approximation. The kept keys and values take about
1.4 MB of device memory a reference row (50 blocks, K and V of 56 heads x 128): 2.7 GiB for two 1024x1024 pictures. The
residency plan counts them, and an edit whose keys and values would take more than half of the device's free memory
runs without the reuse and says so. It runs on `ggml_cuda`, `ggml_metal` and `ggml_cpu` on one device; the model
refuses it elsewhere (`--backend cuda`, `--tp`, `--layer-split`), as do other models and a request without pictures
(`/api/models` reports `image.reuseReferenceKv`). A masked edit's kept pixels stay the source's byte for byte.

Measured with Q4_K_M, the same seeds, against the default (`ggml_metal` on the M5 Pro, `ggml_cuda` on the A40; one
fresh process a picture, so the first step includes the process's warm-up). A later step costs about its share of
the rows on the M5 Pro; on the A40 the default step's attention is cuDNN's and a later step's is ggml's, so it saves
less:

| Edit | Reference rows / all | Later step, M5 Pro | Later step, A40 | Denoise, M5 Pro | Denoise, A40 |
|---|---:|---:|---:|---:|---:|
| pDMD, 1024x1024: kitchen + teapot 448x448 | 2,048 / 5,160 | 19.0 → 12.0 s | 2.73 → 2.16 s | 38.3 → 31.9 s | 8.4 → 8.2 s |
| pDMD, 1024x1024: kitchen + cat 320x320 + teapot | 3,072 / 7,216 | 28.8 → 17.1 s | 4.75 → 2.94 s | 58.0 → 47.4 s | 12.7 → 11.1 s |
| pDMD, crop of a 1254x1254 sticker + two references | 3,104 / 10,458 | 45.7 → 32.6 s | 6.96 → 5.22 s | 92.1 → 80.0 s | 17.8 → 15.4 s |
| six steps, 2048x2048: kitchen + man 384x384 | 2,048 / 8,231 | 30.5 → 23.2 s | 4.89 → 4.36 s | 183.7 → 147.9 s | 31.7 → 29.2 s |
| six steps, 2048x2048: a 2016x2080 sticker restyled | 1,521 / 6,676 | 23.1 → 18.1 s | 3.87 → 3.52 s | 139.3 → 114.5 s | 25.6 → 24.0 s |

A picture took 2 to 9% less time on the A40 and 9 to 18% less on the M5 Pro. The A40's device peak rose by about the
kept keys and values (1.6 to 4.1 GiB). On the M5 Pro the plan released the text encoder before the denoise where the
keys and values would not fit beside it, so the wired peak fell in three edits (36 to 37 GB to 22 to 28 GB); where
they fit, it rose by 1 to 3 GB.

Every run kept its subjects, objects, framing and light (five edits, two seeds, both backends; a masked edit's kept
pixels unchanged). In the two-step edits a result differs from the default about as much as the M5 Pro's default
differs from the A40's (22.6 to 25.4 dB PSNR against 20.1 to 27.6 dB). Six steps drift further (20 to 25 dB, where the
two backends' defaults agree to 33 dB) while keeping the subject; computing the kept rows again every other step brings
them to 24 to 31 dB but saves 3% of the A40's denoise and 10% of the M5 Pro's (7% and 19% without). Keeping the prompt's rows too (only the target computed) is
faster still (a later step 0.14 of the default's in the three-picture edit on the M5 Pro), but the prompt is modulated
at each step's own timestep, so its kept rows are the first step's: in the three-picture edit the cat lost the face of
its photo on both backends. The reuse therefore keeps the references, computed once, and stays opt-in.

### Masked edits

```bash
TensorSharp.Cli --config config/minimax-h3-image.json \
  --image shop.png --mask banner.png --keep-source-size --diffusion-seed 42 \
  --prompt "In <Picture 1>, change the painted banner above the door so it reads \"SPRING EQUINOX CAFE\"." \
  --output shop-edit.png
```

A mask limits the edit to a selection of `<Picture 1>`, the picture being edited; the
other pictures stay references. MiniMax's pipeline has no masks (its README: "not yet
supported: mask-based inpainting"), so this is TensorSharp's own method, the one its
Qwen-Image path uses, and the flags and fields are the same:

- **The mask** has `<Picture 1>`'s exact size. `--mask-mode grayscale` (the default):
  white edits, black keeps, gray blends; `alpha`: transparent edits, opaque keeps.
  `--mask-invert` swaps them, `--mask-feather N` softens the edge inward by N source
  pixels (never past the selection), and `--mask-crop` with `--mask-crop-padding N`
  (default 64) samples only the selection's box and that much context around it. The
  server takes `maskPath` (an upload), `maskMode`, `maskInvert`, `maskFeather`, `maskCrop`
  and `maskCropPadding`, or a `mask` file on the multipart `/api/image-edit`; the OpenAI
  `/v1/images/edits` takes a `mask` part, read [OpenAI's way](../../TensorSharp.Server.Host/API_EXAMPLES.md#openai-image-routes-v1imagesgenerations-v1imagesedits).
- **Size.** The result is always `<Picture 1>`'s own canvas. The whole picture (or a
  crop's box) samples at the density of the canvas the same edit without a mask would use
  (the rules above), but never above its own resolution, and the edit's floor does not raise
  it: a whole picture's latent mask, denoise and decode are at most the size of the pixels
  they are composited into, snapped upward to the 32-pixel grid. A picture larger than that
  canvas still samples below its own resolution, and the decode is resized back with
  Lanczos. (Before, the 2048x2048 floor applied here too: a 512x512 picture's masked edit
  sampled 2048x2048, 16 times its pixels.)
- **A crop's floor.** A crop smaller than `<Picture 1>` samples at least 2048x2048 pixels
  (the edit's own floor) at its own aspect, held to 4 times the whole picture's pixels; a
  speed plug-in's floor does not change it. A crop above 4 MP samples at its own size, and a crop whose
  padding reaches every edge is the whole picture, at its own size. The 448x512 crop of a
  1024x1024 picture samples 1920x2176, as before masked edits were capped. Smaller floors
  were tried first on the A40 (Q4_K_M, a red vase in that crop, seeds 7, 11 and 23):

  | crop sampled at | total | a step | peak | the vases |
  |---|---|---|---|---|
  | its own size, 448x512 | 16.9-17.5 s | 1.71 s | 32.5 GB | plain; one seed drew stray white shapes |
  | 1 MP, 960x1088 | 19.9-20.4 s | 2.1 s | 32.8 GB | clean, but plain |
  | 4 MP, 1920x2176 (the floor) | 33.5-34.6 s | 3.9 s | 33.8 GB | relief or painted surfaces for two seeds |

  At 4 MP the three PNGs are byte-identical to the ones from before the cap. The peak is
  mostly the 32B text encoder's. A small picture's crop is held to 4 times the picture. A
  crop of a 512x512 picture (a green bottle in place of a vase, seeds 7, 11 and 23) samples
  736x1440, 1 MP, in 28.3-28.9 s (3.1 s a step, 34.1 GB). At 4 MP, 16 times the picture,
  it took 42.9-43.4 s (5.1 s a step, 35.1 GB). At 4 MP two seeds kept most of the vase, and
  the third drew an illustrated bottle and redrew the cat's edge as a drawing. At 1 MP two
  seeds drew a clean bottle in the picture's light, and the third (seed 7) kept the vase
  beside a thin bottle.
- **A small selection samples its crop.** Each denoiser token is 32x32 sampled pixels, and
  the whole picture samples at most at its own resolution, so a small selection on it gets
  only a handful of tokens with every token around it held to `<Picture 1>`. When the
  selection's box covers fewer than 128 tokens of the whole picture's canvas, the edit
  samples its crop (the box and `--mask-crop-padding` of context) as `--mask-crop` would,
  at the crop's floor above, and the log says so. The composite is the same. Measured
  on the A40 (Q4_K_M, `ggml_cuda`) with a 1024x1024 shirt, a basket of apples as
  `<Picture 2>` and "put the apples of picture 2 on the shirt's chest" (in Chinese; in
  English too where noted), rectangles on the chest:

  | selection (tokens on the whole picture) | before | with the crop |
  |---|---|---|
  | 82x61 px (5), seed 7 | unchanged with one reference and with two | a basket of apples (two references), apples (one) |
  | 146x102 px (14), seeds 7, 1, 2, 3 | two references: unchanged for 7, 1 and 3; English: unchanged for 3, part of an apple for 1; one reference: edited | a basket for seeds 7, 1 and 3, in both languages |
  | 246x184 px (44), 294x230 px (66), seeds 7, 1, 3 | seed 7 nearly unchanged, half an apple at the box's edge | a basket (seed 7) |
  | 328x287 px (92), seeds 0-3, three prompts | edited in all 12 runs | edited (it crops too: 92 < 128) |

  On the M5 Pro (`ggml_metal`) the 146x102 box came back unchanged too, and a 156x114
  selection painted in the Web UI's selection editor now gets the basket.

  "Unchanged" means the selection came back as the picture's own pixels through the VAE: a mean
  absolute difference of 0.9-1.4 levels against 64-130 for an edit. Sampling the whole
  picture at 2048x2048 instead drew a single apple clipped at the box's edge. Wider context
  was worse: with 160 or 320 pixels of padding, the apples were sized to the larger crop and
  clipped at the selection's edge. A crop costs the crop floor's denoise (on the A40 38 s
  against 22 s for the 1024x1024 whole picture).
- **The latent.** The mask goes to the latent grid by the largest weight in each 16x16
  cell, so a thin stroke stays editable. `<Picture 1>` (or its crop) at the sampling canvas
  is encoded to its posterior mean, normalized as the references are (its reference copy is
  reused when it has that size; otherwise it costs one more VAE encode). After every step
  the kept cells are set back to that latent noised to the next sigma with the request's own
  noise, so the last step leaves them exactly on it: the edited area is denoised with its
  surroundings in view, the picture's own pixels around it. `<Picture 1>` is still a
  reference, so the model sees what it blends with.
- **Composite.** The decode, resized to the selection, is blended into `<Picture 1>` by the
  mask's weights: every pixel of weight 0 is the source's own bytes (alpha included), every
  pixel of weight 1 the edit's. An empty mask returns `<Picture 1>` without running the
  model; a full one is an unmasked edit on the source's canvas.
- **Transparent pictures (opt-in).** The VAE decodes RGB without alpha, so a plain masked
  edit makes the selection opaque. Two options keep a transparent picture transparent;
  each requires a mask, and they exclude each other. `--mask-preserve-source-alpha`
  (`maskPreserveSourceAlpha`) keeps `<Picture 1>`'s alpha exactly, for a recolor that keeps
  the silhouette. `--mask-foreground-matte coverage.png` (`maskForegroundMattePath`, JSON
  routes) takes the alpha inside the selection from an opaque grayscale PNG at the input's
  exact size: black transparent, white opaque, gray partial. The model sees every
  reference flattened over neutral gray, so the RGB a file stores under fully transparent
  pixels reaches neither it nor the composite's visible pixels; soft selection edges
  blend with premultiplied alpha, and every pixel outside the selection keeps its stored
  RGBA. Keeping the source's alpha, an edit changes a pixel's color in proportion to that
  alpha: the model paints a faint edge pixel mostly as the gray behind it, and taking that
  color in full left a dark fringe over light backgrounds. The model does not make the
  matte. For a new object, one way to get one is two passes: edit with an all-white
  matte, cut the object's matte out of that result, and edit again with it and the same
  seed (the color under the matte's opaque pixels is the first pass's). Plain masked edits
  are unchanged.
- **With pDMD.** Masks and the pDMD plug-in compose: its two steps reset the kept cells
  after each step like the six do, and the composite is the same, so the kept pixels are
  still the source's own bytes; the selection samples as above (at most its own
  resolution, a crop at least the crop floor). Checked on the M5 Pro before that cap, at the plug-in's floor (Q8_0, the mug replaced by a
  glass teapot, a box mask): 2,960,883 kept pixels, none differing; 34.9 s a step against
  the six-step masked edit's 33.6 s, the edit in 99 s.

The cost is the unmasked edit's, plus the extra VAE encode when `<Picture 1>`'s reference
copy is not the sampling canvas (a 2048x2048 picture's is; a 1024x1024 one's is not). The
selection is kept as drawn: an inverted rectangle around an object keeps the whole box,
background included, which then meets the new surroundings at a hard edge; a selection
drawn along the object, or a feather, blends it.

M5 Pro 48 GB, `ggml_metal`, Q8_0, 2048x2048 pictures, one process, six steps (a step is the
median of steps 2 to 6; the first edit in the process cold, the rest warm):

| Masked edit | Selection | Text | Vision | VAE encode | Per step | Decode | Edit | Peak (allocated) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sign rewritten ("SPRING EQUINOX CAFE") | the banner, 10.0% | 3.81 s | 1.24 s | 16.94 s (121) | 33.6 s | 2.86 s | 232.2 s | 30.6 GB |
| mug replaced by a glass teapot | a box around the mug, 29.4% | 6.44 s | 1.15 s | 16.95 s (121) | 33.6 s | 2.71 s | 229.9 s | 30.6 GB |
| inverted: everything but the mug box | 70.6% | 6.27 s | 1.16 s | 16.93 s (121) | 33.6 s | 2.69 s | 229.6 s | 30.6 GB |

The same picture unmasked costs the same (S5's text edit: 33.8 s a step, 231.0 s, 30.7 GB):
the reference copy is the sampling canvas, so nothing more is encoded. Every unselected pixel
was the source's own bytes (2,960,883 to 3,774,333 of them a picture, none differing).

### Multi-turn

TensorAgent's chat (its `/api/chat` turns) reads each message against the pictures before
it, as it does for Qwen-Image-2.1; the server's Web UI sends each message to the image
routes as it is (the photos attached are the edit's, Edit again restores a turn's photos,
selection and words). In TensorAgent:

- A follow-up with no picture attached changes the newest picture in the chat. Qwen-Image
  asks its own language model which picture a follow-up means; MiniMax-H3-Image's encoder
  has no output head to answer that, so the turn changes the newest one and the page says
  it guessed (its other reading, a new picture, is one tap).
- Photos attached to a message are what it edits (the first is `<Picture 1>`, the rest
  references, a selection the first's). A message the user said changes an earlier
  picture of the chat (the reading chosen on the page) edits that picture with the
  attached photos as its references: `[picture, ...attached]`, its selection the picture's.
- Every edit keeps its source's size, and a turn asks for the model's own 2048x2048 area
  (TensorAgent's other image model, Qwen-Image-2.1, keeps its 1024x1024 budget).
- Pages know an image model by `/api/models`' `image` block (`family`, `supportsEdit`,
  `supportsMask`, `minimumArea`), so the edit area (Edit again, Select area, several
  attachments) works for MiniMax-H3-Image as it does for Qwen-Image.

## How it runs

- **Phases.** Each picture runs three phases: the text (the encoder), the denoise (six
  steps of the DiT) and the decode (the VAE). The pipeline keeps every component on the
  device between phases and between pictures when they fit, and otherwise releases one
  between phases ([Memory](#memory)).
- **Prompt.** Raw prompt tokens, no chat template, through the MiniMax-H3 Qwen3-VL
  trunk (the native encoder MiniMax-H3 video uses); the conditioning is the layer-50
  hidden state.
- **Packed sequence.** `[text | target image]` with the H3 3-axis RoPE: text token i
  at (i, 0, 0), the image's 2x2 patches one step later on the time axis over the
  aspect-normalized spatial grid. Text and image run at timestep t = 1 - sigma, with
  no flow shift.
- **Schedule.** ComfyUI's template samples KSampler's `simple` scheduler over the
  checkpoint's grid (`MiniMaxH3ImageModelSampling`); TensorSharp reproduces those
  sigmas in float32 (1, 0.96765, 0.88771, 0.75, 0.53364, 0.23261, 0 at six steps).
- **PDD heads.** `final_layer.video_out` stacks six heads; the step from grid point
  k to k+1 predicts with head 0 plus head k (head 0 alone for the first step). The
  combined head is built once per interval and passed to the step as an input, so the
  six steps share one compiled step.
- **DiT.** One graph program a step: the 50 blocks and the final layer, with no audio
  stream. The token refiner reads the text alone (no modulation, no RoPE), so on GGML a
  request refines its text once in a program of its own and the steps take the refined rows
  as an input. On `ggml_cuda` the modulations, gated residuals, attention (cuDNN) and the
  BF16 SwiGLU-in-GEMM run as fused stages and the wide products on cuBLAS (or int8); on
  `ggml_metal`, and on `ggml_cuda` for an edit's packed sequence of more than eight segments,
  each modulation and gated residual is one kernel a row over ggml's norm; elsewhere the same
  program runs ggml's own kernels. The program is the graph MiniMax-H3's retired native DiT
  built, node for node, and those kernels round as its ops do, so the velocities are the same
  bit for bit ([Edits' modulations](#edits-modulations-and-the-token-refiner)).
- **VAE.** The image decoder (24 blocks of 1024, 16 heads, RoPE over (h, w) on half of
  each head, 16x16 RGB patches) on 256-pixel tiles overlapping by at least 64 pixels,
  blended into the canvas exactly as ComfyUI's `MiniMaxH3ImageVAE` does. A row of tiles
  (up to 64) is one graph program; on `ggml_cuda` its attention is one cuDNN call over
  the whole row. Any row decodes on every backend: the decoder graph is sized from the
  program, where the earlier native decode aborted on `ggml_metal` and `ggml_cpu` past
  four tiles a call (`GGML_ASSERT(cgraph->n_nodes < cgraph->size)`, which every
  2048x2048 or larger picture hit). `TS_H3_IMAGE_VAE_BATCH` was that decoder's
  workaround; it went with it (stage S10), and a host refuses to start with it set.
- **One path.** The runtime is the only MiniMax-H3-Image path: the earlier native model
  (`MiniMaxH3ImageModel`, its decoder and its one-graph-a-step DiT forward) was the tests'
  oracle until stage S10 deleted it. Its outputs on the synthetic fixtures are frozen per
  backend (`InferenceWeb.Tests/Fixtures/MiniMaxH3Image/LegacyGoldens/`) and the runtime is
  held to them: byte for byte on `ggml_metal` (M5 Pro) and `ggml_cuda` (RTX PRO 4500), within
  rounding elsewhere. On ARM64 `ggml_cpu` the runtime takes the CPU products main adopted
  (weights repacked for the i8mm and dot-product kernels, BF16 products over unrounded
  activations), which the earlier model did not: up to 2.5e-3 of the largest value from it
  on the fixtures (Q4_K), a rounding difference.
- **Products.** `--diffusion-products bf16|int8|int8-all` (the config key
  `diffusion-products`; the CLI and the server) chooses the wide products' arithmetic on
  `ggml_cuda` and `ggml_metal`: `bf16`, the default, runs them as stored (BF16 and Q4_K on
  cuBLAS BF16, other quantizations on ggml's kernels); `int8` puts the DiT's on int8 tensor
  cores ([int8 on the A40](#int8-products-on-the-a40)), or on Metal on the GPU's tensor API
  ([int8 on the M5 Pro](#int8-products-on-the-m5-pro));
  `int8-all` adds the VAE decoder's F16 projections (`ggml_cuda` only; on Metal the VAE runs
  as stored and the host says so). Both backends compute the same thing: each weight row and
  each token rounded to int8 against its own peak, exact int32 sums, one F32 result per
  element. It replaces `TS_H3_INT8_MATMUL` (`1` is `int8`, `all` is `int8-all`), which a host
  now refuses by name. Other backends run the products as stored, as before, and the host
  says so once.

## Several GPUs

- **`--backend cuda`.** The DiT runs the same step program on the CUDA graph executor, as
  MiniMax-H3 video's denoiser runs its 50 blocks there: F32 activations in every product
  (no q8_1 guard), the attention, rotary, modulations, gated residuals and LoRA updates on
  the executor's own kernels. The text encoder is MiniMax-H3's direct implementation, the vision
  tower the Qwen-VL graph tower on the CUDA executor (F32 products over the mapped BF16 weights,
  as on every backend: [MiniMax-H3, Vision tower](minimax-h3.md#vision-tower)), the VAE decoder
  and encoder the same programs on the CUDA executor (its
  `GraphOp.GroupNorm` is the layer norm of each group's contiguous run), so edits run there
  too. Its products keep F32 activations, which makes a step about five times slower than
  `ggml_cuda`'s int8 tensor-core products on the same GPU (below).
- **`--layer-split N`** (`ggml_cuda`, `cuda`). The 50 blocks as whole-block stages, one a GPU
  (balanced by weight bytes); each GPU holds its stage's weights and LoRA factors, the
  residual stream goes from stage to stage, and the text encoder and VAE run on the first.
  It is a capacity mode: a step is no faster than one GPU that holds it all.
- **`--tp N`** (`cuda`). The DiT sharded Megatron-style: each GPU holds `56 / N` heads of
  every attention (rows of the stacked q, k, v) and `14336 / N` MLP columns (rows of gate and
  value), and the matching input columns of the attention output and of fc2, summed over the
  GPUs after each (two all-reduces a block); the token refiner, modulations, norms, patch
  projections, final layer and heads are whole on every GPU. A LoRA set's updates are cut the
  same way. `N` must divide the heads, and the row-parallel splits must not cut a quant block
  (Q4_K: `--tp 2` and `4`, not `8`); anything else is refused at load. On `ggml_cuda` `--tp`
  is refused: its ranked graph runner does not run programs with the step's fused DiT nodes.
  `--tp` with `--layer-split` is refused too.
- **Validation.** On the synthetic checkpoint the sharded steps on the managed executor over
  two simulated devices match one device within 4e-7 (relative L2; Q8_0 within 3e-5, where the
  managed products round activations), with and without LoRA
  (`MiniMaxH3ImageTensorParallelTests`); the CUDA tests (one GPU against the managed executor,
  stages and `--tp 2` on two GPUs against one, the decoder against the frozen pixels, the
  encoder against the NumPy oracle) pass on two RTX PRO 4000s.
- **Measured** on 2026-11-28 on two NVIDIA RTX PRO 4000 Blackwell (24 GB each, PCIe, no NCCL;
  ggml `bb877c0c` unchanged, CUDA 13.2): `config/minimax-h3-image-q4km.json` (the pruned Q4_K_M
  DiT), "a red paper lantern in a snowy courtyard at dusk", 1024x1024, `--diffusion-seed 7`,
  one run each; the edit is "Make the lantern in <Picture 1> deep blue, keep everything else
  the same" on the one-GPU `ggml_cuda` picture (sampled at 2048x2048, returned at 1024x1024).
  Time is the denoising loop (in parentheses the median step after the first, which also
  compiles and uploads); peak is each GPU's used memory sampled every 0.5 s, the first GPU
  also holding the text encoder and the VAE:

  | Workload | 1 GPU | `--layer-split 2` | `--tp 2` | PSNR vs 1 GPU: split / TP |
  |---|---:|---:|---:|---|
  | `ggml_cuda` | 5.8 s (0.70 s), 15.3 GB | 5.8 s (0.68 s), 22.8 + 6.9 GB | refused | identical / - |
  | `ggml_cuda`, pDMD 2-step | 3.3 s, 15.5 GB | 3.5 s, 15.2 + 7.6 GB | refused | identical / - |
  | `ggml_cuda`, edit | 26.3 s (4.17 s), 17.7 GB | | refused | |
  | `cuda` | 28.1 s (3.50 s), 13.3 GB | 22.4 s (3.47 s), 12.4 + 6.7 GB | 13.8 s (1.92 s), 12.1 + 7.3 GB | identical / 52.3 dB |
  | `cuda`, pDMD 2-step | 9.0 s (3.66 s), 15.8 GB | | 8.1 s (1.97 s), 11.9 + 8.9 GB | - / 61.8 dB |
  | `cuda`, edit | 144.3 s (23.9 s), 18.0 GB | 147.7 s (24.5 s), 16.3 + 9.0 GB | 84.5 s (12.6 s), 16.3 + 9.7 GB | identical / 57.9 dB |

  The stages give one GPU's pixels; `--tp 2` halves a direct-CUDA step (1.8-1.9x) and differs
  from one GPU only in the order its partials are summed. Every edit turned the lanterns blue
  and kept the rest. The backends differ in their products (q8_1-guarded int8 on `ggml_cuda`,
  F32 activations on `cuda`): the same courtyard, details apart (21.1 dB; the edits 42.0 dB).
  `ggml_cuda` on one GPU stays the fastest placement where it fits; `--tp` there is a gap (its
  ranked graph runner does not run the DiT offload nodes). Over two stages on `ggml_cuda` the
  first GPU peaked at 22.8 of 24 GB, close to what residency budgets.

## Memory

The pipeline plans each picture against the device's budget: on `ggml_cuda` the free
VRAM less a headroom (1/16 of the card, at least 512 MiB); on `ggml_metal` the GPU's
recommended working set less what is allocated, less the same headroom (on unified
memory a command buffer past the working set fails). When the text encoder, the
denoiser, the VAE and their working memory fit, everything stays resident between
phases and between pictures. Otherwise a component the next phase does not use is
released before it: its device copies are dropped and its weights stay mapped on the
host, so a later phase uploads them again from memory or the page cache. `ggml_cpu`
keeps everything. The decision is printed once per size, for example:

```
[diffusion-residency] 2048x2048, 0 reference(s): before Denoise: release the conditioner (peak 24.7 GB, budget 37.7 GB)
```

Measured (the device's peak use over a picture, CUDA context included; on Metal the GPU's allocated size and the
system's wired memory):

| Device | DiT | Size | Plan | Peak |
|---|---|---|---|---:|
| A40 46 GB | Q4_K_M | 2048x2048 | everything resident | 30.0 GiB |
| A40 46 GB | Q4_K_M | 4096x4096 | everything resident | 33.9 GiB |
| A40 46 GB | bf16 | 2048x2048 | the text encoder released before the denoise (15.6 GB back in 0.8 s) | 39.9 GiB |
| A40 46 GB | bf16 | 4096x4096 | that, and the DiT's workspace released before the decode | 42.6 GiB |
| M5 Pro 48 GB | Q8_0 | 2048x2048 | the text encoder released before the denoise; from the second picture on also the DiT before the text | 24.3 GiB allocated, 29.9 GB wired |
| M5 Pro 48 GB | Q4_K_M | 512x512 | everything resident | 33.1 GB wired |
| M5 Pro 48 GB | Q4_K_M, `--diffusion-products int8` | 2048x2048 | the text encoder released before the denoise (the 20.0 GB of int8 weight rows are the denoise's working memory) | 36 GB wired |
| RTX A4500 20 GB | Q4_K_M | 2048x2048 | the text encoder released before the denoise | 15.2 GiB |
| RTX A4500 20 GB | Q4_K_M | 4480x4480 | that, and the DiT's workspace released before the decode | 18.9 GiB |
| RTX A4500 20 GB | Q6_K | 3328x3328 | the same | 19.2 GiB |

Without these releases bf16 does not fit the A40 beside the text encoder (about 60 GB),
and Q8_0 does not fit the 48 GB Mac: with the text encoder kept, the earlier path was
stopped by the wired-memory watchdog at 43.5 GB wired while it loaded the DiT. With
bf16 on the A40 each later picture uploads the text encoder and the DiT again (about 4 s
and 15 s from disk on that VM, whose page cache cannot hold both). bf16 does not fit a
48 GB Mac at all (40.2 GB of weights against a 40.2 GB working set): use Q8_0 there. An
H100-class card keeps everything, bf16 at 16 MP included.

A host that keeps the model loaded also keeps the text encoder's keys and values for its last edits' picture rows, in
host memory (at most 2 GiB; 1.25 GiB for a three-picture edit): see [Repeated pictures](#the-text-encoders-picture-rows).

A picture the device cannot hold is refused before any phase runs: when its most
demanding phase needs more than the device has free even with every other component
released (that component's weights and its working memory), the CLI exits `2` with
`error: request refused: <reason>` and the server answers `507`, and the model stays
loaded for the next picture. A phase that runs out of memory inside a ggml-cuda kernel
would end the process instead. On the RTX A4500 (20 GiB, of which 20.8 GB is free after the CUDA context) the largest square
sizes that run are 4480x4480 (the model's limit) for Q3_K_M and Q4_K_M, 4096x4096 for
UD-Q4_K_XL, 3840x3840 for Q5_K_M and 3328x3328 for Q6_K; the next sizes measured past
those (UD-Q4_K_XL 4480, Q5_K_M 4096, Q6_K 3584) failed inside the denoise before the
refusal and are refused now. Q8_0 is refused at every size there: its DiT alone is
22.0 GB.

## LoRA plug-ins

MiniMax-H3-Image takes LoRA adapters of type `minimax-h3-image-lora` through the hosts'
`--lora`, `--lora-scale` and `--lora-config` (usage: [USAGE](../../USAGE.md#minimax-h3-image-lora-plug-ins))
and `TS_LORAS`: any number of style adapters, each at its own strength, and at most one speed adapter, whose config fixes
the sampling.

| Plug-in | Source | Kind | Names | Rank / alpha |
|---|---|---|---|---|
| [`minimax-h3-image-pdmd-2step.json`](../../config/lora/minimax-h3-image-pdmd-2step.json) | linoyts/MiniMax-H3-Image-pDMD-2steps @c07d96e5 | speed: 2 steps on `[1, 12/13, 0]`, `by-step` heads | diffusers PEFT | 128 / 128 |
| [`minimax-h3-image-pdmd-2step-comfy.json`](../../config/lora/minimax-h3-image-pdmd-2step-comfy.json) | akhaliq/minimax-h3-image-pdmd-2step @ef1e3b9a (the ComfyUI conversion) | speed: the same sigmas, `grid-interval` heads | ComfyUI native, block-diagonal fused qkv | 384 / 384 on qkv, 128 / 128 |
| [`minimax-h3-image-seedreamstyle.json`](../../config/lora/minimax-h3-image-seedreamstyle.json) | Nebsh/Seedreamstyle-H3-6K @5e1b48cd | style (`seedreamstyle.` trigger) | kohya | 16 / 16 |

The two pDMD files are two trainings, not one: linoyts' and akhaliq's (pdmd2026's) factors
are uncorrelated. A bare `.safetensors` in any of the three grammars is a style adapter.

**How an update is applied.** Unmerged: `y = W x + up (down x)` on the projection the
adapter names, the base weights as stored. diffusers' `to_q`, `to_k`, `to_v` land on the
stacked thirds of `attn.qkv_proj`, its `ff.net.0.proj` with the two halves of `lora_B`
swapped from `[value; gate]` into the checkpoint's `[gate; value]`; ComfyUI and kohya names
are the checkpoint's own layout (a block-diagonal fused qkv term splits exactly into its
thirds). Strength × alpha / rank is folded into `up` in F32; each rank component is balanced
and stored as F16 (F32 on `ggml_cpu`). Several adapters on one projection are concatenated
along the rank, so a projection runs one shrink and one expand a slot however many there are.
On `ggml_cuda` a wide product (Q4_K, Q6_K or BF16 weight, 1,024 rows or more) takes its update
inside its own cuBLAS GEMM, `[W | up] · [x ; down x]` K + R deep (a BF16 weight is copied
into those rows below K = 2 × rows; above, its parts' expands accumulate into its product).
On `ggml_metal` a wide product over a Q8_0, F16 or F32 weight is built the same way from
ggml's own operations (the weight concatenated with the ups each step, never changed) where
that moves fewer bytes than adding the update beside it: qkv, out and fc1 at 4 MP, not fc2.
Elsewhere the region's products and adds run on ggml.
A request with other adapters than the last drops the last set's compiled steps and device
copies first.

**pDMD's heads.** By-step heads run head 0 for step 1 and head 0 plus head 1 for step 2:
TensorSharp's combined head over one grid interval `[i, i + 1)` equals diffusers'
`pdd_proj_out[i]` (MiniMaxAI's `pdd_fused_heads.safetensors`) to 3.8e-10 relative, all six
heads, every row.

**Validation** (`eng/validation/MiniMaxH3ImageLoraRows`, `eng/validation/MiniMaxH3ImageAB`):

- *Rows against an independent merge.* pDMD (linoyts), akhaliq's pDMD in both its diffusers
  and ComfyUI files, Seedreamstyle (kohya), waryusya (ComfyUI names, no alpha) and domokun
  (ComfyUI, fused qkv with `.alpha`): every projection an adapter touches in blocks 0, 25
  and 49 and the refiner's block 0 ran as the backend runs it and was compared on sampled
  rows with NumPy's `(W + scale · B A) x`, the adapter read from the Hub by HTTP range
  requests and mapped by the published conversions, not by TensorSharp's code. `y` agrees to
  3.6e-3 relative on the A40's Q4_K_M, 2.1e-3 on bf16 and 6.4e-4 on the M5 Pro's Q8_0
  (`ggml_metal`, beside the product at 1,024 rows and inside it at 4,096), the base product's
  own rounding; the update alone (the same region run with zero ups subtracted) to 5.8e-3,
  5.7e-3, and 1.3e-3 beside and 5.4e-3 inside the product (its ups rounded to Q8_0). akhaliq's two
  files give the same update to the last bit, in NumPy and in TensorSharp.
- *No adapter, no change.* The 2048x2048 portrait is bit-identical to the one before LoRA
  support: Q4_K_M and bf16 on the A40, Q8_0 on the M5 Pro.
- *Cost of a step* at 2048x2048, the median over warm pictures of every step but each
  picture's first (on the A40 a bf16 picture's first step re-uploads the weights):

  | Step, 2048x2048 | No adapter | pDMD (rank 128) | Seedreamstyle (rank 16) |
  |---|---:|---:|---:|
  | A40, Q4_K_M | 2.188 s | 2.087 s (−4.6%) | 2.045 s (−6.5%) |
  | A40, bf16 | 1.907 s | 2.104 s (+10.3%) | 2.062 s (+8.1%) |
  | M5 Pro, Q8_0 | 12.53 s | 12.94 s (+3.3%) | 12.65 s (+0.9%) |

  On Q4_K_M a step with an adapter is faster than one without: the K-concat GEMM also
  takes the projections a Q4_K_M file keeps at Q6_K (qkv and fc2 of half the blocks) onto
  cuBLAS BF16, where the plain path runs them on ggml's own kernels; rank 128 costs 2.1% more than
  rank 16 on the same route. On bf16 the cost hardly depends on the rank: it is the copy
  of each weight into the K + R rows (4 × K × N bytes a projection, about 71 GB a step),
  which a quantized weight's dequantization pays anyway. Running the copy on a second
  stream and adding the expands before the product with beta 1 were both slower (2.149 s
  and 2.166 s for pDMD); a GEMM that reads the LoRA columns from their own pointer is
  what would remove it. This is a known gap, left for a follow-up. On the M5 Pro the ops beside the product cost pDMD 10.8% and
  Seedreamstyle 8.2%; with the update inside the product the two together cost 5.7%.
- *pDMD end to end.* On the A40 Q4_K_M a warm 2048x2048 picture takes 5.1 s against 14.1 s
  (2.8×), the first picture of a process 13.0 s against 21.0 s; on bf16 24.5 s against
  34.4 s (1.4×: the 46 GB A40 re-uploads the bf16 weights in every picture); on the M5 Pro
  30.8 s against 79.8 s (2.6×).
- *Pictures.* The 8 prompts of the validation set at 2048x2048, pDMD on the A40 (Q4_K_M,
  bf16) and the M5 Pro (Q8_0), against the 6-step pictures: the same subjects and
  compositions, sharp and clean; small type suffers (the tea house's English sign is
  garbled while 冬至 and the departure board hold), and a few details go wrong where the
  6-step picture is right (the product mug gets a second handle, the dog under the picnic
  table blurs). diffusers' own pipeline (`diffusers_pdmd.py`: the official bf16
  transformer with the LoRA fused into its weights, fed TensorSharp's text embeddings, the
  same seed and noise) draws the same portrait, the same pose, hat and window, with fine
  detail apart: 17.2 dB PSNR against TensorSharp's bf16 picture, where the 6-step picture
  is 14.0 dB away. The ComfyUI conversion (akhaliq, pdmd2026's training) draws its
  subjects well but lays a fine mesh pattern over skin and flat areas, with by-step heads
  as well as the grid-interval heads it ships with (both tried on the M5 Pro); its own
  card's pictures came from Pruna's P-H3-Image stack (a 4B text encoder), not the official
  one. Its update matches its diffusers twin bit for bit, so this is the adapter on this
  stack, not its loading. For pictures use `minimax-h3-image-pdmd-2step.json`.

## Performance

### A40 and M5 Pro

One A40 46 GB (`ggml_cuda`, sm_86, a shared VM) and one M5 Pro 48 GB (`ggml_metal`),
the prompts of the validation set (40 to 160 tokens), six steps. Text is the encode; a
step is the median of steps 2 to 6; the picture is the whole request. The first picture
of a process reads the files cold (on the A40 they were evicted from the page cache first)
and includes the uploads; later pictures are warm.

| A40, 2048x2048 | Text | Per step | Decode | Picture |
|---|---:|---:|---:|---:|
| Q4_K_M, first picture | 3.25 s | 2.23 s | 1.22 s | 21.0 s |
| Q4_K_M, later pictures | 0.08 s | 2.24 s | 0.69 s | 14.3 s |
| Q4_K_M, `--diffusion-products int8`, later pictures | 0.08 s | 1.88 s | 0.68 s | 12.1 s |
| Q8_0, first picture (earlier native path, the text encoder released; the runtime's pictures are the same) | 3.6-4.0 s | 2.39 s | 1.18-1.21 s | 24.1-24.8 s |
| bf16, first picture (the text encoder released before the denoise) | 3.07 s | 1.92 s | 1.20 s | 29.7 s |
| bf16, later pictures (both reloaded from disk each time) | 4.27 s | 1.91 s | 0.73 s | 34.2 s |

| A40, 4096x4096 | Text | Per step | Decode | Picture |
|---|---:|---:|---:|---:|
| Q4_K_M, first picture | 3.25 s | 11.42 s | 2.91 s | 77.8 s |
| Q4_K_M, later pictures | 0.07 s | 11.47 s | 2.40 s | 71.5 s |
| Q4_K_M, `--diffusion-products int8`, later pictures | 0.07 s | 9.96 s | 2.48 s | 62.5 s |
| bf16, first picture | 3.36 s | 10.36 s | 3.09 s | 82.6 s |

| M5 Pro, 2048x2048 | Text | Per step | Decode | Picture |
|---|---:|---:|---:|---:|
| Q8_0, first picture | 1.71 s | 12.82 s | 3.45 s | 82.6 s |
| Q8_0, later pictures | 1.70 s | 12.67 s | 2.72 s | 81.1 s |

On the same Mac the TensorAgent host (`eng/validation/TensorAgentHost`, the app's `AgentAppHost`) with the Q4_K_M
entry, every component resident, made from chat messages: a 2048x2048 picture (the app's turn area) in 89.1 s (text
3.08 s, 13.64 s a step, decode 3.93 s); with the pDMD plug-in on, a 1024x1024 picture in 7.8 s (2 steps of 3.47 s)
and a masked edit of it in 30.6 s (2 steps of 10.6 s; every unselected pixel kept). Peak 39.2 GB wired, the
process's peak footprint 4.38 GB.

On the same machines, against the earlier native path in alternating processes, no
phase took more than 1.4% longer and most took the same or less (the decode up to 13%
less; the first picture's text 11 to 37% less, because the encoder's file is now mapped
before that phase starts), the peak device memory was within 0.5% (1.3% lower for bf16
at 16 MP), and
every picture was identical, bit for bit: 8 prompts each for Q4_K_M, Q4_K_M with int8
products and bf16 at 2048x2048 on the A40 and for Q8_0 on the M5 Pro, 2 prompts for
Q4_K_M and int8 at 4096x4096, 1 for bf16 at 4096x4096. On the M5 Pro the earlier path
needed its text encoder released and its decoder held to 4 tiles a call to run at all.

### Editing

One A40 46 GB (`ggml_cuda`) and one M5 Pro 48 GB (`ggml_metal`, Q8_0), 2048x2048 edits, six steps, one process an edit
with its files read cold (evicted from the page cache first on the A40), so these are first-edit numbers. Text is the
encode without the vision tower; vision is the tower over every picture; VAE encode is every reference's tiles; a step
is the median of steps 2 to 6. The 1, 4 and 16 references are 1024x1024 pictures (1,024 DiT rows and about 1,024 text
rows each); the text edit has one 2048x2048 reference (4,096 rows), the composition two (or two 1024x1024 ones), and
MiniMax's example is `examples/edit.py`'s picture and prompt at 2048x2048.

| A40, Q4_K_M | Rows (text + references + target) | Text | Vision | VAE encode | Per step | Decode | Edit | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 reference | 1,076 + 1,024 + 4,096 | 3.19 s | 1.12 s | 0.93 s (25 tiles) | 3.44 s | 1.15 s | 33.0 s | 32.8 GiB |
| 4 references | 4,189 + 4,096 + 4,096 | 8.47 s | 1.98 s | 2.63 s (100) | 9.35 s | 1.13 s | 74.2 s | 36.1 GiB |
| 16 references | 16,635 + 16,384 + 4,096 | 38.88 s | 6.15 s | 9.91 s (400) | 49.15 s | 1.54 s | 356.3 s | 42.5 GiB |
| text edit (1 at 2048x2048) | 1,091 + 4,096 + 4,096 | 4.07 s | 0.93 s | 3.05 s (121) | 5.48 s | 1.24 s | 46.0 s | 33.7 GiB |
| composition (2 at 2048x2048) | 2,125 + 8,192 + 4,096 | 5.44 s | 1.53 s | 6.60 s (242) | 9.62 s | 1.19 s | 76.3 s | 36.1 GiB |
| composition (2 at 1024x1024) | 2,125 + 2,048 + 4,096 | 5.63 s | 1.30 s | 1.38 s (50) | 4.87 s | 1.15 s | 42.5 s | 34.3 GiB |
| MiniMax's example (1 at 1024x1024) | 1,459 + 1,024 + 4,096 | 4.82 s | 0.98 s | 0.80 s (25) | 3.70 s | 1.09 s | 33.6 s | 33.2 GiB |

| A40, bf16 | Rows | Text | Vision | VAE encode | Per step | Decode | Edit | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 reference | 1,076 + 1,024 + 4,096 | 4.43 s | 1.03 s | 0.75 s (25) | 3.01 s | 1.19 s | 41.1 s | 41.0 GiB |
| 4 references | 4,189 + 4,096 + 4,096 | 8.37 s | 2.20 s | 2.77 s (100) | 8.64 s | 1.36 s | 83.2 s | 41.8 GiB |
| 16 references | 16,635 + 16,384 + 4,096 | refused before it runs: a step needs about 52.1 GB of the 44.4 GB budget | | | | | | |
| text edit (1 at 2048x2048) | 1,091 + 4,096 + 4,096 | 4.64 s | 0.94 s | 3.14 s (121) | 4.89 s | 1.14 s | 55.0 s | 40.4 GiB |
| composition (2 at 2048x2048) | 2,125 + 8,192 + 4,096 | refused before it runs: a step needs about 44.9 GB of the 44.4 GB budget | | | | | | |
| composition (2 at 1024x1024) | 2,125 + 2,048 + 4,096 | 5.94 s | 1.32 s | 1.37 s (50) | 4.29 s | 1.17 s | 51.4 s | 41.1 GiB |
| MiniMax's example (1 at 1024x1024) | 1,459 + 1,024 + 4,096 | 4.96 s | 1.05 s | 0.76 s (25) | 3.20 s | 1.21 s | 42.2 s | 41.1 GiB |

bf16's first step includes the 40 GB DiT's upload (the text encoder is released before it, as for text to image), which
the edit times include. A text-to-image step at 2048x2048 is 2.2 s (Q4_K_M) and 1.9 s (bf16) on the same card
([above](#a40-and-m5-pro)); a step's cost grows with the rows, and attention with their square. Sixteen 1024x1024
references keep everything resident on the A40 with Q4_K_M (the planner drops only the text encoder's workspace before
the denoise); with bf16 the same edit is refused before it runs, by the row budget, with the message naming its rows,
as is a composition of two 2048x2048 references (two 1024x1024 ones fit). The text encoder materializes an edit's
attention scores a block of query rows at a time once they pass 1 GiB (about 2,000 rows): 1,001 rows a block at four
references, 252 at sixteen.

| M5 Pro, Q8_0 | Rows | Text | Vision | VAE encode | Per step | Decode | Edit | Peak (allocated) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 reference | 1,076 + 1,024 + 4,096 | 3.59 s | 1.01 s | 3.54 s (25) | 19.98 s | 3.74 s | 134.3 s | 28.3 GB |
| 4 references | 4,189 + 4,096 + 4,096 | 19.63 s | 3.91 s | 14.11 s (100) | 51.55 s | 3.83 s | 352.4 s | 33.0 GB |
| 16 references | 16,635 + 16,384 + 4,096 | refused before it runs: a step needs about 49.8 GB of the 37.7 GB budget | | | | | | |
| text edit (1 at 2048x2048) | 1,091 + 4,096 + 4,096 | 5.18 s | 1.25 s | 16.91 s (121) | 33.77 s | 3.81 s | 231.0 s | 30.7 GB |
| composition (2 at 2048x2048) | 2,125 + 8,192 + 4,096 | 10.60 s | 2.15 s | 33.90 s (242) | 62.57 s | 3.78 s | 427.4 s | 34.5 GB |
| MiniMax's example (1 at 1024x1024) | 1,459 + 1,024 + 4,096 | 7.77 s | 1.25 s | 3.52 s (25) | 21.47 s | 3.81 s | 146.3 s | 28.4 GB |

The refusals above are stage S5's, which checked an edit against the plan's budget (free memory less a headroom).
Since then an edit is checked as every request is, against the device's free memory, and an edit's step estimate counts
two more F32 rows of the hidden width a packed row (calibrated to the A40 peaks above: bf16 with four references measured
1.08x the earlier estimate, Q4_K_M with sixteen 1.1 GB over its plan). By that check bf16 with sixteen references still
needs about 53.7 GB of the A40's 48.0 GB and Q8_0 with sixteen about 51.4 GB of the M5 Pro's 40.2 GB, so both are refused;
bf16's composition of two 2048x2048 references needs about 45.5 GB, is no longer refused, and has not been run since.

### Repeated pictures

A server, the TensorAgent app or any host that keeps the model loaded keeps what an edit repeats: the conditioning
by its prompt and pictures, each picture's VAE posterior and each picture's vision-tower output, all by the SHA-256
of their bytes (a few entries and at most 768, 256 and 512 MB). Each is a pure function of those bytes and the
weights, so a request that presents them again gets the same bits without the phase: another seed, mask or strength
skips the text encoder, the vision tower and the VAE encoder, and a new prompt with the same pictures skips the last
two (and, since, most of the text encoder: [its picture rows](#the-text-encoders-picture-rows)). Measured on a pDMD edit with three references (a crop of a 1254x1254 sticker and two 384x384 pictures, Q4_K_M),
four requests to one server:

| Request | M5 Pro, before | M5 Pro, now | A40, before | A40, now |
|---|---:|---:|---:|---:|
| first | 165.3 s | 148.4 s | 32.2 s | 32.1 s |
| another seed | 160.4 s | 108.5 s | 24.8 s | 15.3 s |
| another prompt | 159.1 s | 125.5 s | 25.1 s | 19.7 s |
| the first again | 158.3 s | 109.3 s | 25.0 s | 15.4 s |

Every picture is the one a fresh process makes (the reseeded edit's PNG sha256 equals a new process's at that seed on
the M5 Pro; on the A40 all four equal the earlier build's). On `ggml_metal` the VAE encoder's convolutions now run on
MPSGraph over ggml-metal's own buffers (no host staging), as the Wan and Qwen-Image VAEs' do: the sticker edit's 201
tiles took 19.3 s instead of 31.2 s, a change of rounding only (53.4 dB PSNR inside the selection, the kept pixels
byte for byte). On `ggml_cuda` cuDNN took 7.39 s against ggml's 5.05 s for the same tiles (each convolution runs
between two synchronizations), so CUDA keeps ggml's convolutions unless `TS_VAE_CUDNN_CONV=1`.

#### The text encoder's picture rows

A new prompt with the same pictures still ran the whole text encoder. An edit's presentation is its pictures' rows
("Picture i: ", the vision markers, a pad a merged patch) and then its prompt's: 3,125 and about 135 rows in the sticker
edit, whose 50-layer trunk took 12 to 16 s of the M5 Pro's edit. The trunk is causal, so a picture row sees only the rows
before it, and the picture rows' keys and values are the same function of the same pictures whatever the prompt. The
host now keeps them: for its last edits (two, at most 2 GiB) every layer's keys and values of the picture rows (F32, as
the trunk's attention holds them: 0.4 MB a row, 1.25 GiB for the sticker edit, so one entry at a time there) and their
layer-50 rows. They are host memory, so they outlast the residency plan's release of the text encoder before the denoise,
and they go with the model. An edit whose rows start the same (the same pictures in the same order, or only the same
first pictures: a changed second picture reuses the first one's rows) computes only the rest against them, and keeps its
own picture rows for the next edit. The text encoder takes no LoRA (the plug-ins update the denoiser's projections) and
the cache belongs to the loaded encoder file on its backend, so nothing it keeps outlives the weights that made it.

**Exact on `ggml_metal`, by default.** The trunk's attention runs in query blocks whose size and ends follow the whole
sequence's length (at most 1 GiB of scores a block: 1,286 rows at 3,259 rows), so another prompt's encode gives a picture
row another masked tail of keys. ggml-metal gives the row the same bits from either while both key spans are multiples
of 4 or neither is (`kernel_soft_max`'s float4 variant sums a thread's share in four lanes, the scalar one in one), the
row's block and the call are above 16 rows (`kernel_mul_mm`; the few-row kernels sum in another order), and the mask has
the same type. The cache records each row's class, reuses rows only while the classes agree, and starts computing where
the rest keeps at least 17 rows a block; the conditioning is then the fresh encode's byte for byte. Measured on one
server (`TS_H3_TE_PREFIX_VERIFY=1` compares every reusing encode with a fresh one):

| Prompt after the sticker edit's | Rows | Reused | Computed | Text (fresh 13.4-16.1 s) | Against a fresh encode |
|---|---:|---:|---:|---:|---|
| reworded (the gift and ribbon's colors) | 3,261 | 3,125 | 136 | 2.2-2.5 s | identical |
| one word added (the last block's key span becomes a multiple of 4) | 3,260 | 2,572 | 688 | 4.7 s | identical |
| three words added (the blocks become 1,285 rows) | 3,263 | 1,286 | 1,977 | 9.8 s | identical |

The four requests above, again on the M5 Pro (the same server, Q4_K_M): the reworded prompt's edit took 99.7 s instead of
111.0 s (text 2.47 s instead of 14.17 s), and every PNG's sha256 is the earlier build's, which a fresh process makes too
(`cfd865b2`, `3b0d5fef`, `d197824d`, `cfd865b2`). The first request keeps the rows by marking each layer's keys and values
as the graph's outputs and reading them back: the graph is otherwise the same, its output unchanged, and its cost within
the run-to-run spread (text 14.3 and 14.7 s against 16.1 and 14.8 s in fresh CLI processes, 33 GB peak wired in both
builds). The plan counts the kept keys and values (0.4 MB a row on the device until they are read) for an edit the
cache does not already hold. A CLI run keeps them too, for nothing: it is one edit a process.

**Opt-in elsewhere: `reuseTextEncoderKv`.** On `ggml_cuda` the products' kernels depend on how many rows a call has
(MMQ's stream-k decomposition splits K by the tile count; a block's scores run on cuBLAS for many rows and on an F32
vector kernel for a few), so a kept row is never a fresh encode's bits, and on `ggml_cpu` no rule is established. There
the reuse is the request field `reuseTextEncoderKv` (approximate, off by default; `/api/models` reports
`image.reuseTextEncoderKv`): an edit that sends it reuses every row it shares with a kept edit and keeps its own. On
`ggml_metal` it also reuses the rows whose classes disagree. A conditioning it made is memoized apart from the exact one,
so a request without the field never gets it. Direct CUDA's trunk (`--backend cuda`) keeps nothing and refuses the
field, as do other models and a request without pictures. The CLI has no flag: an image model's CLI run is one edit.

The four requests above, measured again (Q4_K_M, one server each; the A40 has no exact reuse, so its last column is
the field's):

| Request | M5 Pro, before | M5 Pro, now | A40, before and now | A40, `reuseTextEncoderKv` |
|---|---:|---:|---:|---:|
| first | 131.8 s | 135.3 s | 34.3 s | 34.6 s |
| another seed | 96.5 s | 96.7 s | 15.1 s | 15.3 s |
| another prompt (its text) | 111.0 s (14.2 s) | 99.7 s (2.5 s) | 19.3 s (4.0 s) | 16.2 s (0.7 s) |
| the first again | 96.7 s | 96.9 s | 15.3 s | 15.4 s |

Without the field the A40's four PNGs and its device peak (37,113 MiB) are the earlier build's; with it the peak was
38,177 to 38,444 MiB (the kept keys and values on the device while they are read back or read). The first request's
text phase varies by 1 to 3 s between runs of either build on the M5 Pro.

What the field changes, against the default (`TS_H3_TE_PREFIX_VERIFY=1` for the conditioning; the PNGs' PSNR inside the
masked selection, the kept pixels being the source's in both):

| Backend, prompt | Rows reused (exact) | First row that differs | Conditioning rel. L2 | Selection PSNR |
|---|---:|---:|---:|---:|
| A40, reworded | 3,125 (0) | 2,572 | 9.9e-3 | 26.7 dB |
| A40, one word added | 3,125 (0) | 2,572 | 1.1e-2 | 36.1 dB |
| A40, three words added | 3,125 (0) | 7 | 3.3e-2 | 37.4 dB |
| M5 Pro, one word added | 3,125 (2,572) | 2,572 | 5.0e-4 | 54.1 dB |
| M5 Pro, three words added | 3,125 (1,286) | 1,286 | 9.4e-4 | 53.2 dB |

On the M5 Pro the first row that differs is the first the classes exclude, as the rule says. On the A40 the reworded
edit kept the gift, its colors, the glow and the hands, and moved the bow's folds and the box's angle a little (26.7 dB,
where the M5 Pro's and the A40's defaults are 20.0 dB apart in the same selection). The field stays opt-in.

### Edits' modulations and the token refiner

An edit's packed sequence modulates each of its segments with its own AdaLN rows: the text runs between the pictures'
vision blocks, the references at t = 0.999 and the target at the step's t, 11 segments in a three-picture edit. Each
block's two modulations and two gated residuals were a view, a MUL and two ADDs a segment and a CONCAT that copied every
row before it again; they now run as one kernel a row that reads its segment's modulation rows and writes the row once
(on `ggml_metal` for every request, which had no fused stages; on `ggml_cuda` for tables longer than its fused stages'
eight segments). The norm stays ggml's own nodes and the kernel rounds each multiply and add on its own in the ops'
order. The token refiner reads the text alone (no modulation, no RoPE), so a request refines its text once and the steps
take the refined rows as an input. On `ggml_metal` the VAE encoder's convolutions are queued on ggml-metal's command
queue between the graph's stretches instead of each waiting for the GPU. Every picture below is the same bytes as
before, the default and `--diffusion-products int8` alike.

One process a picture, Q4_K_M, the HEAD build before these changes (before) and after them in alternating processes
(before, after, after, before); a step is the median of the later steps, the picture the whole request, each the mean
of its two processes. M5 Pro `ggml_metal` (load average 1-2); A40 `ggml_cuda` (a shared VM, load average 6-11, 20-46
during the int8 pairs).

| Request | Rows (references + target) | M5 Pro step | M5 Pro picture | A40 step | A40 picture | PNG sha256 (M5 Pro / A40) |
|---|---:|---:|---:|---:|---:|---|
| pDMD sticker edit (3 pictures, masked crop) | 3,259 + 4,095 | 46.28 → 43.91 s (-5.1%) | 131.7 → 124.9 s (-5.1%) | 6.95 → 6.04 s (-13.1%) | 33.2 → 31.9 s (-3.8%) | `cfd865b2` / `3fbe7ea2` |
| the same, `--diffusion-products int8` | 3,259 + 4,095 | 29.42 → 27.38 s (-6.9%) | 98.4 → 93.6 s (-4.9%) | 5.33 → 4.38 s (-17.8%) | 30.6 → 29.1 s (-4.9%) | `8d0d953a` / `6e5bf4f4` |
| pDMD, three references, 1024x1024 | 3,120 + 1,024 | 29.14 → 27.13 s (-6.9%) | 82.0 → 76.9 s (-6.2%) | 4.72 → 3.93 s (-16.7%) | 24.4 → 23.0 s (-5.7%) | `83003531` / `50b60257` |
| one reference, 2048x2048, six steps | 1,059 + 4,096 | 23.35 → 22.48 s (-3.7%) | 152.8 → 147.0 s (-3.8%) | 3.82 → 3.80 s | 34.4 → 34.5 s | `a2338b55` / `7418cb91` |
| text to image, 2048x2048, six steps | 4,096 | 13.46 → 13.06 s (-3.0%) | 84.4 → 82.1 s (-2.7%) | 2.21 → 2.21 s | 20.8 → 21.2 s | `0e61e753` / `0a65a6b6` |

On the A40 a one-reference edit and text to image have at most eight segments, which the fused stages already took, so
they are unchanged. In the sticker edit's A40 step the modulations' and residuals' nodes went from 1.66 s (CONCAT 0.70,
ADD 0.52, MUL 0.36, RMS_NORM 0.09) to 0.59 s (the segment kernels 0.41, the norm and its weight 0.18); one block's two
modulations and two residuals at its 5,376 x 10,458 took 24.7 ms as ops and 7.3 ms lowered (51.7 and 15.1 ms on the
M5 Pro). The M5 Pro's VAE encode went from 18.0 to 15.4 s (201 tiles), 6.8 to 5.8 s and 4.5 to 3.8 s. Most of what remains of
an encoder tile there (77 ms) is ggml-metal's GroupNorm, about 40 ms a tile in a node profile (one 32-thread simdgroup
a group), which keeps its kernel. Larger or less overlapping encoder tiles would be faster (on the A40 384-pixel tiles encoded the
sticker edit's references in 4.25 s instead of 5.03 s, 256-pixel tiles overlapping by 32 in 4.23 s) but change the
picture (25.5 and 32.1 dB inside the selection; 23.2 dB for the whole three-reference picture at 384), so the tiles
stay 256 pixels overlapping by at least 64.

`GraphDitSegmentNodeTests` holds the kernels to the ops' bits on both backends, `MiniMaxH3ImageRefinerOnceTests` the
steps to the every-step refiner's, and `VaeEncoderQueuedConvolutionsAreTheSynchronousOnesBitForBitOnGgmlMetal` the
queued encoder to the synchronous one.

### int8 products as rotated INT8 rows

Since 2026-12 `--diffusion-products int8` holds the DiT's block projections in another form instead of rounding the
stored rows: each weight `W [N, K]` is rotated by a block Hadamard matrix (256 inputs a block) and rounded to int8 a row,
once, when the denoiser is made resident; each token is rotated and rounded the same way as it is multiplied. This is the
ConvRot form of ComfyUI's `*_int8_convrot` files and of stable-diffusion.cpp's `--linear-type i8`
([design](../design/diffusion-runtime.md#315-rotated-int8-products---diffusion-products-int8-as-built)). The rotation
spreads a row's few large values over its block, so the 7 bits are spent on values that are near normal: the product
of a rotated pair is 38.7-41.1 dB from the exact one where the unrotated pair is 21.3-24.5 dB (`CudaInt8RotTests`).
The same file formats load directly: `minimax_h3_image_pruned_int8_convrot.safetensors` and
`minimax_h3_image_pruned_w4a8.safetensors` are accepted as `--model` on `ggml_cuda`, `ggml_metal` and `ggml_cpu`.
An INT8 ConvRot file's rows are read where the file maps them. A W4A8 (or W6A8) file's bit planes are decoded to a byte
a weight in host memory when the file is opened and stay there for the model's lifetime: 21 GB for this DiT, so the
host needs that much RAM beside the file's page cache (a 22.4 GiB container was killed by its memory limit once).

Measured on an A40 (46 GB), `minimax_h3_image_pruned-Q4_K_M.gguf`, 2048x2048, six steps, seed 42, one process a request,
one warm-up and three measured requests an arm with the arms rotated (`eng/media-eval`, 2026-12-23):

| Products | Step, median [min-max] | First step | Denoise | Against the default picture |
|---|---:|---:|---:|---:|
| default (`bf16`) | 2.190 s [2.180-2.200] | 4.75 s | 15.74 s | - |
| `int8` before (rows rounded as stored) | 1.300 s [1.290-1.300] | 3.91 s | 10.45 s | 15.0 dB, SSIM 0.684 |
| `int8`, rotated rows | 1.250 s [1.250-1.250] | 4.02 s | 10.27 s | 20.9 dB, SSIM 0.820 |
| stable-diffusion.cpp `--linear-type dit=i8`, same GGUF | 1.540 s [1.540-1.550] | 4.54 s | 12.28 s | 23.7 dB, SSIM 0.865 (its own default) |

The 200 projections become 18.0 GiB of rows in 2.3 s at load (a byte a weight: 1.8 times a 4-bit file's rows; the
stored rows are not kept on the device). Where the rows and a step's memory do not fit the device, the denoiser keeps
its weights as stored and the option runs as it did before (one line on stderr says so); it does not refuse the
request. On an RTX PRO 4000 Blackwell (24 GB) a 1024x1024 picture ran at 0.69 s a step by default, 0.42 s with the
option before and 0.31 s with the rows (one request an arm). Against the picture of the BF16 safetensors every Q4_K_M arm
is about 14 dB (default 14.1, before 14.0, rows 14.2): on this six-step model the K-quant itself moves the picture more
than either int8 arithmetic does. The sections below were measured with the arithmetic before the rows.

### int8 products on the M5 Pro

`--diffusion-products int8` on `ggml_metal` (an M5-class GPU, whose GPU cores carry neural accelerators that the Metal 4
tensor API drives) runs the DiT's wide products as int8 GEMMs: a product of a Q4_K, Q5_K, Q6_K, Q8_0 or BF16 weight
over at least 1,024 tokens, in every block and the token refiner (each block's qkv, out, fc1 and fc2). The arithmetic is
the CUDA route's, bit for bit on the shared definition (`MetalWideInt8Tests`): each weight row and each token's
activations rounded to int8 against its own peak, exact int32 sums, `float(sum) * (row peak * (token peak / 127^2))`.
The products are encoded on ggml-metal's own command queue between the graph's stretches, into the nodes' own buffers.
The q8_1 overflow guard around those products goes (a token's own scale makes it exact), a LoRA plug-in's update stays
unmerged inside the int8 product's kernel as it does on CUDA (below), and every other op is unchanged. The default
(`bf16`) is unchanged: the same PNG, byte for byte, in every case below. CUDA's route takes Q4_K, Q6_K and BF16 weights
(its Q8_0 products stay on MMQ, which already rounds activations to 8-bit blocks); Metal takes Q5_K and Q8_0 too:
ggml-metal multiplies them in F16.

The product, at the DiT's shapes (K x N 5376 x 21504, 7168 x 5376, 5376 x 28672, 14336 x 5376) and 4,160 or 7,820 tokens:

| M5 Pro, one product | TOPS / TFLOP/s |
|---|---:|
| int8 tensor-API GEMM (2 x 2 simdgroups of 64 x 32 tiles, K in steps of 128, bands of 16 row tiles) | 59-61 |
| the tensor unit itself, on tiles that stay in the cache: int8 / F16 | 66 / 33 |
| ggml-metal `MUL_MAT`, Q4_K and Q6_K weights over F32 activations | 19.8-21.4 |
| ggml-metal `MUL_MAT`, Q8_0 / F16 weights | 21.8-23.7 / 20.5-23.7 |

`eng/validation/MetalW8a8/run.sh` reproduces the table (tile variants, exact against a CPU sum, and ggml's own products).

A weight's int8 rows (20.0 GB for the 202 projections) are made on its first product and kept on the device for the
request, as many as the plan leaves room for; the rest are made again for each product (the same values). The plan
counts them as the denoise's working memory, so on the 48 GB Mac the text encoder is released before the denoise, and
they go when the denoise ends. One process a picture, `ggml_metal`, Q4_K_M unless named, the default and int8 in
alternating processes (base, int8, int8, base); a step is the median of the later steps, the picture is the whole
request; peak is the system's wired memory:

| M5 Pro | Rows | Step, default | Step, int8 | Picture, default | Picture, int8 | Peak, default / int8 |
|---|---:|---:|---:|---:|---:|---:|
| text to image, 2048x2048, 6 steps | 4,123 | 13.52 s | 7.42 s (-45%) | 86.3 s | 49.8 s (-42%) | 33 / 36 GB |
| the same, Q8_0 | 4,123 | 12.64 s | 7.50 s (-41%) | 83.5 s | 50.6 s (-39%) | 27 / 38 GB |
| pDMD sticker edit (3 references, masked crop) | 7,354 | 46.40 s | 31.96 s (-31%) | 131.4 s | 103.0 s (-22%) | 25 / 38 GB |
| pDMD edit, 3 references at 1024x1024, seed 1 | 4,144 | 29.13 s | 19.16 s (-34%) | 82.4 s | 63.3 s (-23%) | 38 / 37 GB |
| the same, seed 2 | 4,144 | 29.15 s | 19.14 s (-34%) | 82.4 s | 63.2 s (-23%) | 38 / 37 GB |

The pDMD rows above were measured with the update beside the int8 product (its expand written as an [N, rows] F32
delta and added, the slots concatenated). It now runs as CUDA's does, in the product's own kernel: the factors and the
activations as BF16 (the activations narrowed by the pass that rounds them to int8), the shrink `down x` rounded to BF16
from F32 sums, and `sum_r s[t, r] up[n, r]` accumulated in F32 on the tensor unit onto the scaled int8 product, read back
from the product's own tile; the update never meets the weight's int8 rounding. The same M5 Pro, fresh processes,
`TS_METAL_INT8_LORA=beside` (the earlier way, for comparison) and the kernel alternating:

| M5 Pro, pDMD | Step, beside | Step, in the kernel | Picture, beside | Picture, in the kernel |
|---|---:|---:|---:|---:|
| sticker edit (3 references, masked crop) | 32.49 / 32.52 s | 29.84 / 29.82 s (-8%) | 103.9 / 106.9 s | 101.5 / 101.3 s |
| 3 references at 1024x1024, seed 1 | 19.47 / 19.47 s | 17.68 / 17.69 s (-9%) | 63.1 / 65.7 s | 62.1 / 62.1 s |

The default's PNGs are the same bytes as before (`cfd865b2`, `83003531`), `beside` reproduces the earlier int8 PNGs byte
for byte (`e370859b`, `b0d1baba`), and both int8 ways are deterministic. With the update in the kernel the
three-reference picture is 26.4 dB from the default (22.0 dB beside), the sticker edit's selection 23.7 dB (23.5 dB).
`GraphDitInt8LoraTests` holds both backends to the same algorithm: with zero up factors the product is the plain int8
product bit for bit, with real ones it differs from it by the BF16 update.

The first step takes about 0.6 s more (the rows are made) and the decode up to 0.5 s more (the page cache makes room
for the rows); text, vision and VAE encode are the default's. With Q8_0 11.0 GB of the rows fit beside its 22 GB DiT;
the rest are made for each product. The rows raise the wired peak to 36-38 GB, under the plan's 37.7 GB working-set
budget plus the system's own (the runs' guard stops a process at 44 GB; this Mac panics near 49). A second round with
the final memory margin, on the Mac while other applications ran (every time 10-16% longer), gave the same ratios:
-41% a step for Q8_0, -31% for the sticker edit, -34% for both seeds of the three-reference edit.

int8 changes the picture as much as CUDA's int8 route does (19.2-32.6 dB from its own default on the A40); for the
three-reference edits that is about as much as Metal's and CUDA's defaults differ from each other:

| PSNR | Metal int8 against Metal default | CUDA default against Metal default | CUDA int8 against CUDA default (A40) |
|---|---:|---:|---:|
| text to image | 21.1 dB | 27.1 dB | 19.2 dB |
| text to image, Q8_0 | 19.3 dB (Q4_K_M's default is 16.0 dB from Q8_0's) | | |
| sticker edit (inside the selection) | 23.7 dB | 36.3 dB | 29.6 dB |
| 3 references, seed 1 / seed 2 | 26.4 / 20.2 dB | 21.4 / 20.1 dB | 21.4 dB / not rerun |

(Seed 2's Metal figure is the update-beside run's; CUDA's int8 column is the route of [int8 on the A40](#int8-products-on-the-a40),
which also takes the Q6_K products.) Every int8 picture keeps the composition, faces and objects; details move (in the
lantern picture a hanging banner of pseudo-characters became a small plaque; the gift's box is taller), with no artifacts.

The route serves the other diffusion programs that mark their products wide on `ggml_metal` too. Qwen-Image 2.1 Turbo
(Q5_K_S, 1024x1024, 8 steps) went from 8.95 to 7.06 s a step (77.0 to 61.1 s a picture; 9 against 15 GB wired), its picture
24.8 dB from the default; MiniMax-H3 video's DiT takes it as well and has not been run with it. Their residency plans do
not count the rows: the route keeps them while 8 GB of the working set stays free (as CUDA's route keeps its own), until
the model is released.

### int8 products on the A40

`--diffusion-products int8` on `ggml_cuda` (sm_80 or newer) runs the DiT's wide products of Q4_K, Q6_K and BF16 weights
on int8 tensor cores in one TensorSharp kernel (`tsg_cuda_int8_mma.cuh`): 128 tokens by 256 weight rows a CTA, eight warps
of 64 x 64 on `mma.sync` m16n8k32, three `cp.async` stages of 64-byte k tiles, and the two scales applied as the int32 sums
leave the registers, so the F32 product is written once. The arithmetic is the definition Metal's route is held to, bit for
bit (`CudaWideInt8Tests`: Q4_K, Q6_K and BF16 weights, partial tiles of tokens and of rows). Around the products:

- **Q6_K.** A Q4_K_M DiT keeps half its qkv and fc2 weights at six bits. They took ggml's q8_1-guarded MMQ (0.47 s of a
  1.84 s text-to-image step profiled node by node, plus 0.07 s of guard passes); now they take the route like Q4_K, without
  the guard.
- **Weight rows.** A weight's int8 rows are kept from one step to the next while 8 GB of the device stays free (as for the
  merged rows before); past that they are made for each product, from the weight's blocks.
- **SwiGLU.** A projection-only MLP (no LoRA on it) runs fc1 on the route and fc2 rounding SwiGLU(fc1's [gate | value]) to
  int8 as it reads it, so the GLU node and its F32 result leave the graph (`h3_int8_swiglu_ffn_takes`).
- **LoRA.** A LoRA'd projection is one node (`H3_FUSED_LORA_KCAT`, as on the BF16 route) whose update stays unmerged inside
  the int8 kernel: the pass that rounds the activations to int8 also narrows them to BF16, the shrink `down x` runs on
  cuBLAS BF16 (F32 sums, BF16 result), and after the int8 k loop the kernel accumulates `sum_r s[t, r] up[n, r]` in F32 on
  BF16 tensor cores (m16n8k16) onto the scaled product. A CTA's rows lie in one part's slot (a stacked qkv's q, k or v), so
  it multiplies that part's rank only. Before, the update ran beside the int8 product as the graph's own ops (its expand
  written as an F32 [N, rows] delta, concatenated over the slots and added: 1.2 s of ADD and 1.0 s of CONCAT a sticker-edit
  step against 0.5 and 0.7 s on the BF16 route). Metal's route does the same (above).

`TS_H3_INT8_GEMM=lt` puts the products back on cuBLASLt's int8 GEMM with the scale pass and the update beside (the route
as it was, for comparison). The default (`bf16`) is unchanged: the same PNG, byte for byte, as before in every case below.

The products alone, at the DiT's shapes (K x N), measured with `eng/validation/CudaW8a8/run.sh` (the median of 15 runs;
TOPS count the int8 product's own operations):

| A40, ms (TOPS) at 7,354 / 16,540 tokens | cuBLAS BF16 | cuBLASLt int8, sums only | cuBLASLt int8 + scale pass (earlier route) | fused kernel | fused, with a rank-128 update |
|---|---:|---:|---:|---:|---:|
| qkv 5376 x 21504 | 14.7 / 33.3 (115) | 8.3 / 18.8 (205) | 10.3 / 23.3 (166) | 8.0 / 18.1 (212) | 8.4 / 19.0 (202) |
| out 7168 x 5376 | 4.7 / 10.7 (120) | 2.6 / 6.0 (215) | 3.2 / 7.1 (177) | 2.4 / 5.8 (225) | 2.5 / 6.0 (218) |
| fc1 5376 x 28672 | 20.0 / 45.0 (113) | 11.2 / 25.7 (200) | 13.9 / 31.5 (163) | 10.8 / 24.2 (211) | 11.3 / 25.3 (202) |
| fc2 14336 x 5376 | 9.5 / 20.8 (121) | 5.1 / 11.4 (222) | 5.7 / 12.6 (202) | 5.1 / 11.6 (222) | 5.2 / 11.8 (216) |

The fused kernel is 1.08-1.32x the earlier route's product and 1.80-1.96x the BF16 GEMM over 4,123 to 16,540 tokens. The
A40 caps its power under these products: the SM clock fell to 1.29-1.59 GHz (reason: the power cap), so 210-235 TOPS is
close to what the int8 tensor cores give at that clock (about 240 TOPS at 1.4 GHz, 299 at the 1.74 GHz boost). A 256 x 128
CTA, four stages, 128 x 128 and other CTA orders measured the same or slower.

One process a picture, `ggml_cuda`, Q4_K_M, the default and int8 in alternating processes (base, int8, int8, base), then the
earlier route (the previous build's int8); a step is the median of the later steps, the picture the whole request; peak is
the GPU's (nvidia-smi):

| A40 (load 6-15; edit1's runs 13-43) | Tokens (conditioning + image) | Step: default / int8 / earlier int8 | Picture: default / int8 / earlier int8 | Peak: default / int8 |
|---|---:|---:|---:|---:|
| text to image, 2048x2048, 6 steps | 27 + 4,096 | 2.20 s / **1.31 s** (-41%) / 1.86 s | 20.7 s / **15.4 s** (-26%) / 18.3 s | 29.9 / 36.4 GiB |
| watercolor edit, 1 reference, 2048x2048, 6 steps | 1,059 + 4,096 | 3.84 s / **2.34 s** (-39%) / 3.24 s | 34.8 s / **25.5 s** (-27%) / 30.8 s | 32.9 / 36.4-37.2 GiB |
| pDMD sticker edit (3 references, masked crop) | 3,259 + 4,095 | 6.98 s / **5.32 s** (-24%) / 7.98 s | 34.0 s / **30.1 s** (-11%) / 35.8 s | 36.2 / 36.6 GiB |
| pDMD, 3 references at 1024x1024, seed 1 | 3,120 + 1,024 | 4.76 s / **3.58-3.81 s** (-22%) / 5.37 s | 24.8 s / **22.5-24.0 s** (-7%) / 25.9 s | 35.5 / 36.6-37.6 GiB |

Each int8 PNG is the same in both of its processes (`879597a8`, `7d55bc35`, `6e5bf4f4`, `8af41b0b`); the default's are those
of the previous build. The kept rows raise the peak by up to 7 GB; they leave 8 GB free and go with the denoise's scratch.
A step of the sticker edit, profiled node by node: the products 2.3 s (3.9 s on BF16), the attention 1.7 s, and 1.5 s of
CONCAT, ADD and MUL: this edit's modulations and gated residuals run as the graph's own ops (the fused stages took none of
them here, on either route; the next lever for edits, and not int8's). A text-to-image step, whose modulations are fused,
profiles at 1.30 s: 0.88 s of products (1.64 s on BF16 and 1.30 s on the earlier int8 route, each with another 0.13 s of
guards and GLU), 0.31 s of attention and 0.10 s of fused stages.

PSNR against the default on the same GPU: 19.2 dB for the lantern, 32.6 dB for the watercolor edit, 29.6 dB inside the
sticker edit's selection and 21.4 dB for the three references (the earlier route: 20.9, 28.1, 25.5 and 25.7 dB). Every
picture keeps the composition, the faces and the objects, with no artifacts; details move as before (the lantern's banner
became a small plaque, the cat's face is a little softer).

### H100

The H100 numbers below were measured on the earlier native path; the runtime runs the
same graphs (above).

One H100 NVL 94 GB (`ggml_cuda`, sm_90), warm (models resident, second image of a
size), the same prompt (156 tokens) and seeds, six steps. ComfyUI is 0.45.0 running
its own template ("MiniMax-H3-Image: Text to Image": the pruned INT8 DiT, the INT8
Qwen3-VL-32B encoder, the FP16 VAE); TensorSharp reads the bf16 DiT and the Q4_K_M
encoder. ComfyUI's sampling time is its progress bar; TensorSharp's phases are the
`[h3-image]` line the model prints.

| 2048x2048 (4 MP) | Text | Denoise, 6 steps | VAE decode | ComfyUI job |
|---|---:|---:|---:|---:|
| ComfyUI template | | 2.6 s (0.43 s/step) | | 3.97 s |
| TensorSharp, bf16 projections | 0.10 s | 3.09 s (0.51 s/step) | 0.28 s (121 tiles) | 4.38 s |
| TensorSharp, `--diffusion-products int8` (`minimax-h3-image-int8`) | 0.09 s | 2.55 s (0.43 s/step) | 0.27 s | 3.88 s |

| 4096x4096 (16 MP) | Text | Denoise, 6 steps | VAE decode | ComfyUI job |
|---|---:|---:|---:|---:|
| ComfyUI template | | 14.7 s (2.45 s/step) | | 19.9 s |
| TensorSharp, bf16 projections | 0.09 s | 15.8 s (2.63 s/step) | 0.95 s (441 tiles) | 19.6 s |
| TensorSharp, `--diffusion-products int8` (`minimax-h3-image-int8`) | 0.09 s | 13.1 s (2.18 s/step) | 0.9 s | 16.9 s |

The job is the ComfyUI prompt through the TensorSharp Image node: TensorSharp's picture
plus its PNG (under 0.1 s at 4 MP, 0.1 to 0.4 s at 16 MP), the node's download and
decode, and ComfyUI's SaveImage, which a ComfyUI-only job pays as well (2.0 s for a
16 MP PNG). The first job of a server (weights from the page cache) took 9.1 s with int8
and 9.5 s with bf16 at 4 MP, against 55.1 s for ComfyUI's first job.

- **Projections.** A BF16 DiT's wide products (qkv, out, fc1, fc2) run on cuBLAS with
  the weight as stored; `--diffusion-products int8` (measured as `TS_H3_INT8_MATMUL=1`, the
  same route, before stage S10 renamed it) rounds each weight row and each token
  to int8 per call and multiplies on int8 tensor cores, the precision class of
  ComfyUI's INT8 checkpoint. It is opt-in because it changes the picture: against
  the bf16 picture of the same seed it measured 17.5 to 19.8 dB PSNR (same
  composition, different detail). fc2 reads fc1's [gate | value] output and applies
  the SwiGLU as it narrows (or rounds) its input, so the SwiGLU's own pass over a
  [14336, tokens] tensor is gone (1.5 ms a block at 16 MP).
- **Attention.** cuDNN's SDPA runs the 56 x 128 attention over 16,540 tokens in 18 ms
  a block (21 ms with its prep and widening), the rate PyTorch's cuDNN backend reaches
  on the same GPU (its FlashAttention-2 took 30 ms); it is about half of a 16 MP step.
- **VAE.** The decoder runs a row of 256-pixel tiles in one program, and the row's
  attention in one cuDNN call over a batch of sequences rather than one call and one
  concat per tile: 0.7 s of decoder time at 16 MP, where per-tile attention took 1.29 s
  and per-tile calls 1.84 s.
- **PNG.** PNGs are written by the managed codec on every media provider: the Up
  filter, and bands of about 1 MiB of rows deflated at zlib level 4 in parallel (each
  band its own IDAT chunk, the pigz construction). The encode of a 16 MP picture
  takes about 0.1 s for 19.9 MB, where ImageMagick took 8.3 s at its default level 7
  and 0.9 s at level 1 (21.3 MB for the same picture); from the end of the decode to
  the written file, 1.6 s became 0.1 to 0.4 s.
- **Preview.** The TensorSharp Image node previews the finished picture at most
  1024 pixels on its long side; ComfyUI writes a preview as a full PNG, which took
  1.1 s for a 16 MP picture. The node's `image` output is the full picture.
- **Pictures, not pixels.** The two engines start from the same latent (the noise
  is ComfyUI's), and at 16 MP give the same composition, but they do not agree
  pixel for pixel: the Q4_K_M encoder against INT8, bf16 or per-call int8 against
  ComfyUI's INT8 weights and kernels move a six-step distilled sample by more than
  a few levels (9 to 12 dB PSNR between the engines; at 4 MP the composition can
  differ). Prompt adherence and the rendered text (a calendar reading "十一月 11")
  held in both.

## TensorAgent

The TensorAgent app lists two entries, under MiniMax H3 on its Models page:

| Entry | DiT | Download | Offered from |
|---|---|---|---|
| `minimax-h3-image-q4km` | Q4_K_M | 12,721,119,968-byte DiT + 18,218,065,024-byte text encoder + 1,168,505,312-byte VAE + `vocab.json`, `merges.txt`, `tokenizer_config.json` (4.46 MB); 32.1 GB | 32 GB of system memory |
| `minimax-h3-image-q8-0` | Q8_0 | 22,026,760,928-byte DiT + the same companions; 41.4 GB | 48 GB |

The files are those of `minimax-h3-image-q4km.json` and `minimax-h3-image-q8.json`, at the same
pinned revisions and SHA-256. The text encoder and tokenizer files are the MiniMax-H3 video entry's,
byte for byte: an installation that has one entry links them from it instead of downloading 18.2 GB
again. With the model loaded, a message is a description of a picture, or, with photos attached,
an edit that names them `<Picture 1>`, `<Picture 2>`, ... in order, as for Qwen-Image 2.1.

- **Tiers.** Q4_K_M's largest phase is the text encoder's (18.2 GB of weights and 0.6 GB of working
  memory); the pipeline releases it before the denoise wherever the GPU's working set cannot hold
  both, as on a 32 GB Mac (about 22.9 GB). Q8_0's denoise needs 22.0 GB of weights and 3.1 GB of
  working memory at 2048x2048, past that working set, so it starts at 48 GB (measured on an M5 Pro
  48 GB: 29.9 GB wired).
- **Not marked experimental.** Their quality against the bf16 DiT is measured
  ([Quantizations](#quantizations)) and stated on each row: Q4_K_M is the furthest of the four and
  can add stray lettering; Q8_0 is the closest.
- **Pictures and the plug-in.** A turn asks for the model's own 2048x2048 area ([Multi-turn](#multi-turn)). The LoRA
  sheet offers one plug-in for both entries, pDMD 2-step (linoyts @c07d96e5, under the Community License): with it a
  picture takes 2 steps and the turn asks for 1024x1024, the size it was distilled at. It is a Model Derivative under
  the same license, so it downloads only once that license is accepted: an acceptance of the current text for either
  entry covers it (the one their own download asked for), and without one its download is refused before anything is
  fetched (`POST /api/agent/loras/{id}/download` answers `409` with `licenseRequired`, the entry to accept it for and
  its terms; a decline of that entry withdraws the cover). The other MiniMax-H3-Image
  plug-in configs (akhaliq's ComfyUI conversion, the Seedreamstyle adapter) are for the CLI and server only (decision
  D7).
- **License acceptance.** MiniMax-H3-Image's license limits where and by whom it may be used, so
  before an entry's first download the Models page shows its terms: a summary in the interface
  language (the territory exclusion of the United States, the European Union, the United Kingdom
  and the Republic of Korea; MiniMax's written authorization past USD 1 million of annual revenue or
  for a hosted service; "MiniMax-H3-Image" shown in a commercial product; the use restrictions; a
  copy of the license and a NOTICE file with a redistribution; Hong Kong law), then the license
  text itself, verbatim, and a link to it on Hugging Face. **Accept and download** starts the
  download; **Decline**, or closing the page, starts nothing.
  - The answer is kept in `license-acceptances.json` in the app's data folder (not its cache), per
    entry and per license revision: the SHA-256 of the text the app ships
    (`0ec3bb5e...`, MiniMaxAI/MiniMax-H3-Image at `8ced6006`; Unsloth's repository carries the
    version before MiniMax's 2026-11-11 change, which differs in the authorization link only).
    Each entry asks for itself; a catalog that ships a new text asks again and says the terms
    changed; a decline withdraws an acceptance of the current text.
  - The download manager refuses an entry whose terms are not accepted, whoever starts it: the
    Models page's buttons, a resume when the app comes back, the desktop host's HTTP route.
    There, `POST /api/agent/catalog/{id}/download` answers `409` with `licenseRequired` and the
    terms, `GET /api/agent/catalog/{id}/license` returns them with the text, and
    `POST /api/agent/catalog/{id}/license` with `{"revision": "...", "accept": true}` records an
    acceptance (`409` when the revision is not the current one) and `"accept": false` a decline
    (which also stops the entry's running download). `/api/agent/catalog` describes each entry's
    `licenseTerms` (null for every entry that asks nothing).
  - Every other entry downloads as before, with no question.

## Not implemented

- A LoRA on bf16 weights on `ggml_cuda` at the cost of a quantized one: it costs about 10%
  a step now (each weight's copy into the K + R rows); the fix is a GEMM that reads the LoRA
  columns from their own pointer.
- LoRA merging (the updates always run unmerged), DoRA, LoCon, LoHa and LoKr adapters,
  and a per-module alpha or rank pattern in a PEFT config.
- The chat planner's question for this model (which picture a follow-up changes): its
  text encoder has no output head, so a follow-up changes the newest picture.
- cuDNN's attention for a reference KV reuse step on `ggml_cuda`: the default step's cuDNN SDPA takes one
  sequence for queries and keys, so a later step (fewer queries than keys) runs ggml's flash attention, and on the A40
  it costs 0.89 of a default step for 0.75 of its rows.
- Mask-aware modulation of the kept rows (modulating them as clean, as ComfyUI's H3 video
  does): designed as an off-by-default experiment, not built or measured.
- The prompt expander (MiniMaxAI/MiniMax-H3-Image-PE). ComfyUI's text-to-image
  template leaves it off by default.
- The `mlx` and `cpu` (pure C#) backends, and `--tp` on `ggml_cuda` (its ranked graph runner
  does not run the DiT offload nodes).
