# DeepSeek V4.1 Flash (`deepseek41`)

> **Multi-GPU selection:** use `--layer-split N` for whole-layer placement, `--tp N` for tensor parallelism, or both for the hybrid (`--layer-split S --tp R`: S stages of R ranks) on a multi-device backend. With neither, the default is one device. Add `--tp-node-id` and `--tp-peers` to span nodes; multi-node layer split, tensor parallelism and the hybrid run on `ggml_cuda` only. The direct `--backend cuda` multi-node layer split was removed with the direct-CUDA engine. See [Multi-GPU and multi-node](#multi-gpu-and-multi-node) and the [multi-node guide](../multi-node-inference.md).

[← back to model index](README.md) | [中文](deepseek41_zh-cn.md)

TensorSharp runs DeepSeek V4.1 on its **shared decoder runtime**
(`DeepSeek41RuntimeModel`, see [unified execution](../design/unified-execution.md)).
One graph program covers text, vision, DSpark speculation, layer split, tensor
parallelism, host experts, multi-node placement, KV reuse and concurrent
requests, and every backend's graph executor runs it:

- `ggml_cuda`, `ggml_metal`, `ggml_vulkan` and `ggml_cpu`;
- `mlx`;
- `cuda` (the CUDA graph executor);
- `cpu` (the managed executor).

The design, the per-stage gates and the measurements against the old engines
are recorded in [DeepSeek V4.1 on the unified runtime](../design/deepseek-unified.md).
The engines V4.1 used to run on were removed in stage S11 (2026-12): the native
whole-model ggml graph, the direct-CUDA engine and the pure-C# executor. Their
options and environment variables went with them
([Environment variables](#environment-variables)).

The [1214 preset](#run-the-1214-preset) has run on A40s using `ggml_cuda` and
`ggml_vulkan`. The [1017 measurements](#measured-on-real-weights) cover a
different quantization and workload. See [Validation](#validation) for the
synthetic fixtures and frozen reference outputs used across backends.

The [official model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
declares `DeepseekV41ForCausalLM`. Its text network has 40 layers, hidden size
5120, 64 query heads with 512 components, 384 routed experts with top-6 routing,
one shared expert, and a 2304-wide expert intermediate. It declares a
1,048,576-token context. V4.1 differs from DeepSeek V4 in ways that affect every
forward pass; changing the GGUF architecture name to `deepseek4` is invalid.
TensorSharp removed DeepSeek V4 (`deepseek4`) support on 2026-12-04: a `deepseek4`
GGUF is refused at load, and V4.1 is the DeepSeek family TensorSharp serves.


## Run the 1214 preset

Use [the DeepSeek V4.1 Flash preset](../../config/deepseek-v4.1-flash.json) from the repository root:

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --config config/deepseek-v4.1-flash.json
```

The preset pins seven `UD-Q2_K_XL` shards with Q5_K Engram, `mmproj-BF16.gguf`,
and the matching Q8_0 DSpark drafter. The full download is about 344 GB.
File identities, configuration expansion, and GGUF headers have been checked.
Two sets of serving measurements used the 1214 weights with host experts:

- [Four A40s on `ggml_cuda`](https://github.com/zhongkaifu/TensorSharp/pull/494)
  (unmodified ggml `bb877c0c`). Adding `--tp 4` to the command above kept
  18 of 40 layers' experts on the host. The server handled short and 8K prompts,
  four concurrent requests, an image check and DSpark drafting. In the five-round
  comparison, `--layer-split 4` decoded faster than `--tp 4` on this machine.
- [One A40 on `ggml_vulkan`](https://github.com/zhongkaifu/TensorSharp/pull/497)
  (round 4, unmodified ggml v1.3.0 `1b7fc2e`). The test used an existing routing
  profile and a 31.2 GB expert tier. It covered short text and 8K prompts,
  including four simultaneous 8K prompts. The earlier likelihood comparison
  was not repeated on v1.3.0.

These runs cover the listed setups. They leave video, the full declared context
and performance across physical hosts unverified.

## Download the repaired Q2_K/Q5_K checkpoint

To reproduce the earlier ten-shard measurements, use `Q2_K-Q5/` from
[smalinin/DeepSeek-V4.1-Flash-GGUF](https://huggingface.co/smalinin/DeepSeek-V4.1-Flash-GGUF/tree/d1de55c19f95172c882906cc83c0e55932d26a63/Q2_K-Q5),
pinned to `d1de55c19f95172c882906cc83c0e55932d26a63`. Keep all ten shards
together and give TensorSharp the first shard. The files total **335,382,014,624
bytes (312.349 GiB)**: mixed Q2_K/Q3_K backbone and experts, Q5_K Engram tables,
80 F32 mHC matrices and four BF16 Engram gates.

The original seven-shard `vcruz305` Q2_K artifact quantized those 84 sensitive
tensors to Q2_K. It is no longer recommended for quality validation; the
[publisher's repair report](https://huggingface.co/smalinin/DeepSeek-V4.1-Flash-GGUF/blob/2c525d63b9ba5319185c93637f00d70fea55b44f/Q2_K/Q2_REPAIR_REPORT.md)
explains the affected tensors. Adding Engram metadata to an old shard does not
repair its tensor precision.

The repaired package's headers have been checked for all 1,046 tensor names and
shapes, the sensitive tensor types, and matching tokenizer/Engram metadata.
All ten downloaded shards passed full-file SHA-256 verification. On the native
engine removed in stage S11, bounded plain and DSpark HTTP probes passed with both `--layer-split 2` and experimental
routed-expert TP (`--tp 2`) on `ggml_cuda`. Each of the four
processes passed three text checks and one image OCR/color check through EOS,
then shut down cleanly. Separate plain/DSpark text and image pairs matched all 24
token IDs and `max_tokens` finishes in both modes, with active DSpark and clean
exit. These bounded continuations are separate from the HTTP EOS checks. Image
DSpark was slower in both measured pairs. Short repeated warm text controls
(one warmup and three measured 69-prompt/24-output-token pairs per mode) also
completed with exact token IDs and finishes, active DSpark, and clean exit.
**These small-sample, paging-constrained checks do not establish broad quality or
performance qualification, a speedup, multi-node execution, or full-model TP.**
This package has not been measured on the runtime. Local evidence
is under `docs/validation/model-matrix-20260927/deepseek41/`
(not committed). Verify the hashes below for each new download.

**The GGUF already includes Engram.** TensorSharp reads its token map, hash
multipliers, bucket primes and offsets, and padding ID directly from the GGUF
metadata, alongside the learned Engram weight tensors. No Engram generation,
separate Engram file, or tokenizer/config download is needed for text inference.

The loader validates the embedded layout against the Engram tensor dimensions
and rejects missing or malformed constants. There is no separate Engram file or
Engram path override. Engram table placement and page warming apply to
the learned weights; they do not generate hash constants.

From the repository root, on the machine storing the model:

```bash
python3 -m venv /workspace/dsv41-tools
/workspace/dsv41-tools/bin/python -m pip install huggingface_hub
/workspace/dsv41-tools/bin/hf download smalinin/DeepSeek-V4.1-Flash-GGUF \
  --revision d1de55c19f95172c882906cc83c0e55932d26a63 \
  --include "Q2_K-Q5/DeepSeek-V4.1-Flash-EngramQ5-Q2_K-*.gguf" \
  --local-dir /workspace/models/deepseek41-q2-q5
```

`hf download` preserves the `Q2_K-Q5/` subdirectory. Verify every complete file
before inference; the SHA-256 values below are the pinned publisher LFS identities.
Run this outside timed benchmarks, since it reads all 312.349 GiB:

```bash
(cd /workspace/models/deepseek41-q2-q5/Q2_K-Q5 && sha256sum --check - <<'SHA256'
8126b49dfcfde02cb3db24b6f98d56b031f0a34eaca2509fc7b2b9d362cf0ac8  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00001-of-00010.gguf
22bb293aee509a348ce32a739e006fa41f2348c6bcfafa3be76a3ee079eadf96  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00002-of-00010.gguf
db894848b4f14d42c39e18faa907c737cd4850f2fcb9deff9d5ebd86f580aaf7  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00003-of-00010.gguf
655a3400f2c092d6e3c11b8b18bf319b29563e59b960337115266574321953e3  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00004-of-00010.gguf
4b9378c6819d1130517e8719026b34e5257f1f73bd1d50cf6f30243982100bac  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00005-of-00010.gguf
04f161084d82032c65247c02e6169784a757be7db9e068b0baba6833125b6bb8  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00006-of-00010.gguf
b1b1bf3cfbbc7388ce49b5ced69c42a13c7c5c5d3d609ac86902897a08d3c88a  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00007-of-00010.gguf
fae7f35123ae3557034a541507bb9fc24fb62c2e16ff8441c32e8e0477743d5d  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00008-of-00010.gguf
781fd69e9dd17c09676865830523a2d077a97544d6a004429aab95d2570f8534  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00009-of-00010.gguf
fa5affb1f971cd6e7effad5684b73780472b486a46330cd7c5776f87c38fea97  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00010-of-00010.gguf
SHA256
)
```

Stop if any hash fails. `eng/dsv41-verify-download.py` is a historical verifier
for the original seven-shard layout; it does not verify this ten-shard package.
The two Q5_K Engram tables total about 125.889 GiB. They cannot stay resident in
a 57.74 GiB RAM allowance, even before CPU experts. On such a host they stay
host mappings that page in on demand; report the paging costs. Choose CPU
expert offload from actual device capacity, including the optional drafter and
vision encoder.

**Historical benchmark provenance:** earlier results in the [validation report](../deepseek41_validation.md) and the complete-file SHA-256 record
`docs/validation/deepseek41/checkpoint-sha256.json` (local validation evidence, not committed)
refer to revision `8e0c4de3cb6519bfc11ed69dc87184b457a57bb5` and its older
first shard in the original `vcruz305` release. Later seven-shard examples used
`58d8ac86298fdf85a2440defee08b1abcad32e45`; the old Q4_K_M placement evidence is
also separate. Retained historical launch commands identify those files, not
the repaired package. Do not attribute their hashes, 246.35 GiB size, approximately
60 GiB Engram warming, quality results or throughput to Q2_K-Q5. Record the
revision and all shard hashes with every new validation result.

## Unsloth's DeepSeek-V4.1-Flash-1017 GGUFs

[unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/60ad3651641b5c97679c807e064ab1d7a3ca1455)
packages the 1017 checkpoint for llama.cpp. TensorSharp loads the tested
`UD-IQ2_XXS` files as published, on every backend. Their
layout differs from the one above in four ways, handled by the loader:

- The Engram tables are one tensor, `per_layer_token_embd.weight` (Q5_K, in its
  own shard), described by `deepseek41.ple.*` metadata. The loader slices it
  into the per-layer tables and compresses the raw `engram.pad_token_id`
  through the token map, as `engram.py` does.
- `blk.N.engram_gate.weight` stores Engram's `q_weight * k_weight` product, the
  only form in which the reference uses the two.
- The DSpark drafter `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` is a `dflash`
  file. Its geometry comes from its own `dflash.*` keys; its noise token and
  Markov rank come from the target's `deepseek41.dspark.*` metadata when the
  target has it (unsloth's 1017 shards), otherwise from the drafter's own
  `tokenizer.ggml.mask_token_id` and `markov_w1` rows, as llama.cpp reads them.
  So it also loads beside V4.1 targets that record no drafter, such as the
  `EngramQ5-Q2_K` shards. A drafter that disagrees with the target's
  `deepseek41.dspark.*` record is refused.
- The vision tower ships as llama.cpp's `mmproj-BF16.gguf` / `mmproj-F16.gguf`
  (`clip`, projector `deepseek41v`), which `--mmproj` loads directly; the image
  tokens' routing biases come from the text shards (`blk.N.exp_probs_b_vl.bias`).

The whole 1017 `UD-IQ2_XXS` file has run on the runtime on `ggml_cuda`
([Measured on real weights](#measured-on-real-weights)); other quantizations need
separate validation. At revision `60ad3651…`, `UD-Q4_K_XL` contains Engram type 43,
which the unchanged ggml tested then (`3612c0af…`) rejected, and its load failed;
see the [validation report](../deepseek41_validation.md).

Download one `--include` pattern per call (several patterns in one call matched
only the root files with `hf` 2.2.0):

```bash
REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF
REV=60ad3651641b5c97679c807e064ab1d7a3ca1455
DIR=/workspace/DeepSeek-V4.1-Flash-1017-GGUF
for pattern in "UD-IQ2_XXS/*" dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf mmproj-BF16.gguf; do
  hf download $REPO --revision $REV --include "$pattern" --local-dir $DIR
done
(cd $DIR && sha256sum --check - <<'SHA256'
22ad51c224e499883c1a753ad35719af44c296bbc8bcb9c931de6bdf950fa3aa  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf
6880d0483490504a530b72686d79c92daa46e58ca5b71763bbfa3778d8a6131a  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00002-of-00006.gguf
04b3ec7947255efaf789da77557da9180e93128948644828798d07b8a6e7a60a  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00003-of-00006.gguf
318762f39cd7ebf03e3d7b30feaf938fab0464a9c2d6c0e0e99fc030bbfcd820  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00004-of-00006.gguf
34fa48fbe2237b1b71a4f18a04bbe10946f6b1c76b7bbff21c76da630da677b6  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00005-of-00006.gguf
406103485a7a7193337adee38b7178d3b636940aaa3ca033bc91e0d3687e3031  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00006-of-00006.gguf
6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a  dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
9a1ef7c40d0d702c7ed8c5f863f60abae64091387ba3fce0ad19ce9beeda3bf9  mmproj-BF16.gguf
SHA256
)
```

`mmproj-F16.gguf` (`dad8ad13f1d9a25757e121592d7b4f8ca83620d1172048004998b7c0b964b18e`)
also loads; its matrices are converted back to BF16, which is exact except for
weights that fell into F16's subnormal range. The UD-IQ2_XXS shards total
300.5 GB, of which the Q5_K Engram table is 125.9 GiB. On 46 GB A40s that
table cannot be device-resident. It stays a host mapping, which the runtime
warms with parallel reads after load, so the host (or container) memory limit
should hold it. Launch commands are under [Run it](#run-it).

## Prepare the optional vision companion

With unsloth's 1017 GGUFs no preparation is needed: `--mmproj mmproj-BF16.gguf`
encodes images like a companion prepared from the official 1017
checkpoint (`mmproj-F16.gguf` differs by F16's rounding of about 0.02% of the
weights). The companion below is for conversions that carry no vision tower.
The supplied smalinin GGUF conversion omits the vision tower, aligner, learned image
delimiters and per-layer visual routing biases. The official release places
the approximately 970 MB vision/aligner weights in an isolated shard, so these
can be prepared without downloading the original text weights:

```bash
/workspace/dsv41-tools/bin/python -m pip install numpy==2.0.2 gguf
/workspace/dsv41-tools/bin/python eng/dsv41-prepare-vision.py \
  /workspace/models/deepseek41-q2-q5/Q2_K-Q5 \
  --parent-model /workspace/models/deepseek41-q2-q5/Q2_K-Q5/DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00001-of-00010.gguf \
  --repository deepseek-ai/DeepSeek-V4.1-Flash \
  --revision dba1be0a40aa45a94ad051997016db3960a90277
```

This creates `deepseek41.vision.gguf` and `deepseek41.vision.json` beside the text
shards. The `--parent-model` argument supplies the GGUF tokenizer fingerprint;
existing companions remain compatible when the tokenizer matches.
The preparer downloads the isolated vision shard and small byte ranges for
the delimiter/router tensors and preserves BF16/F32 storage. It verifies the
complete isolated vision shard against its LFS SHA-256 and records individual
range hashes for delimiter/router weights; it does not download or verify the
entire original text shards. The companion provenance record
`docs/validation/deepseek41/vision-companion.json` (local validation evidence, not committed)
contains all 306 tensors, source revisions, ranges, and the output digest.
The loader checks the parent tokenizer fingerprint and model
dimensions before attachment. To enable images, add
`--mmproj /workspace/models/deepseek41-q2-q5/Q2_K-Q5/deepseek41.vision.gguf` to the server
command in [Run it](#run-it). Image capability remains disabled without an attached companion.

The tower runs as one graph program on the model's own executor, on every
backend. Its attention is computed in F32 in query pieces under a 1 GiB score
budget, not as one whole score matrix. Products are rounded to BF16 where the
companion's patch weight is BF16. Where the companion asks for F32 products,
`ggml_cuda` runs TensorSharp's full-F32 product. With the 1017's
`mmproj-BF16`, the image rows equal the removed native encoder's bit for bit
on `ggml_metal` and `ggml_cuda`. On `ggml_cpu`, `mlx` and `ggml_vulkan` they
stay within the spread the old encoders had between backends; the old encoder
could not run on Vulkan at all. Its switches were removed with it:
`TS_DSV41_VISION_BF16_GEMM`, `TS_DSV41_VISION_FA` and
`TS_DSV41_VISION_TRACE_DIR`.

The encoder uses 32 bidirectional transformer layers, two-dimensional rotary
positions, a padded 3-by-3 spatial merge, and a two-layer projector. It emits
the complete image span, including learned start/end and per-row newline
embeddings. Image tokens use the visual MoE bias, suppress Engram injection,
and break Engram n-grams across image spans. Mixed image/text spans can cross prompt-chunk boundaries, and a call that
carries an image runs without YOCO's replay. Video frames use the same image
path.

The image check used the 1017 `UD-IQ2_XXS` with `mmproj-BF16`, on
`ggml_cuda --layer-split 4`, greedy, with six server images sent twice each:

- The runtime answered all 12 requests.
- On the ten requests the removed engine could answer, the runtime's text
  matched its answers.
- The removed engine ran out of device memory on a 1900x1100 chart; the runtime
  answered it.
- The tower reserved 4.0 GB on stage 0's device.

The official configuration does not provide an audio decoder. V4.1 rejects
audio-bearing requests, including mixed image/audio requests, instead of
ignoring the audio. Chat Completions, Responses and Web UI return HTTP 400.
The OpenAI parsers reject audio parts before reading their payloads, including
missing or malformed audio, so a later audio attachment cannot leave earlier
image uploads behind.

The OpenAI chat endpoint accepts `image_url` parts containing base64 image
data URIs, including multiple images and images in earlier turns. Its V4.1
`video_url` extension samples a base64 MP4, WebM, or MOV through the existing
video decoder. For example, a message's content array can contain:

```json
{"type":"video_url","video_url":{"url":"data:video/mp4;base64,...","fps":1,"max_frames":3}}
```

Each sampled frame becomes an image span with its source time in seconds,
computed from frame index divided by the probed frame rate. Time labels are
approximate for variable-frame-rate clips.
Frames remain in source order; this is frame sampling rather than a native
temporal encoder. `fps` must be greater than zero and at most 60, and
`max_frames` must be 1–64. The defaults use `VIDEO_SAMPLE_FPS` and a positive
`VIDEO_MAX_FRAMES`, otherwise 1 fps and 16 frames. Frames above the cap are
sampled across the clip. Remote HTTP image/video URLs are not fetched; send
data URIs. For V4.1, both `/v1/chat/completions` (`image_url`) and
`/v1/responses` (`input_image`) reject remote or malformed image URLs and
invalid/empty image base64 with HTTP 400 before streaming or writing any images
from that request.
Valid image data URIs retain their existing decoding and upload path. The text
context budget still applies after expanding every image.
Streaming and non-streaming requests return JSON 400 without SSE for remote
image URLs, malformed image base64, and valid-shaped or malformed audio parts.

## Prepare the optional DSpark companion

V4.1 needs a V4.1 drafter: the `deepseek41-dspark` artifact prepared here, or the `dflash`
file unsloth publishes with the 1017 GGUFs (see
[Unsloth's DeepSeek-V4.1-Flash-1017 GGUFs](#unsloths-deepseek-v41-flash-1017-ggufs)).
V4 drafters are incompatible.
The official revision below isolates DSpark in shards 44–46 (7,933,129,808 bytes),
so the original text model need not be downloaded:

```bash
/workspace/dsv41-tools/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash \
  --revision dba1be0a40aa45a94ad051997016db3960a90277 \
  --include config.json model.safetensors.index.json \
    model-00044-of-00048.safetensors model-00045-of-00048.safetensors \
    model-00046-of-00048.safetensors \
  --local-dir /workspace/models/deepseek41-source/DeepSeek-V4.1-Flash

(cd /workspace/models/deepseek41-source/DeepSeek-V4.1-Flash && sha256sum --check - <<'SHA256'
8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879  config.json
74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8  model.safetensors.index.json
9a6b39fb88a2510487a8efaef77aa7864e8061f6b62c95a0f010e9dd538f3b05  model-00044-of-00048.safetensors
0cc9d5f6ca3a2158ccc63ce2c70c76aeda8177d54913340481af566680329eb5  model-00045-of-00048.safetensors
e625902027b9d23d416f8818c665fab4704e0b96dc1bc778321601b700475a9d  model-00046-of-00048.safetensors
SHA256
)
```

Only after all five checks pass, convert the companion:

```bash
/workspace/dsv41-tools/bin/python -m pip install numpy==2.0.2
mkdir -p /workspace/models/deepseek41-dspark
/workspace/dsv41-tools/bin/python eng/dsv4-dspark-to-gguf.py \
  --checkpoint /workspace/models/deepseek41-source/DeepSeek-V4.1-Flash \
  --expert-type mxfp4 \
  --out /workspace/models/deepseek41-dspark/DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf
```

The audited conversion has 81 tensors, including all three visual routing biases,
and occupies 7,940,628,416 bytes. Source identity and conversion checks are complete. The runtime checks both
drafter layouts (this `deepseek41-dspark` file and the 1017's `dflash` export)
against the target's shape, and refuses one that does not fit, naming why. Its
real-weight measurements use the 1017's `dflash` drafter
([Speculation](#speculation-n-gram-and-dspark)). This MXFP4 conversion has not
been measured on the runtime.
Add `--draft-model /workspace/models/deepseek41-dspark/DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf --spec`
to a launch using the repaired ten-shard text checkpoint. Keep the same loaded
companion and use `--no-spec` for a plain-decode comparison. The drafter runs on
the head's stage, which must hold every target layer, and its bytes count in
that stage's balance; vision needs additional space.

## Run it

For new downloads, use [the 1214 preset](#run-the-1214-preset). The following server command reproduces the 1017 benchmark setup with the [1017 files](#unsloths-deepseek-v41-flash-1017-ggufs):

```bash
MAX_CONTEXT=32768 \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --model $DIR/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf \
  --draft-model $DIR/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --backend ggml_cuda --layer-split 4 --n-cpu-moe 2
```

That is the placement the DSpark measurements used on four 46 GB A40s, with
the routed experts of two layers on the host. Add `--mmproj $DIR/mmproj-BF16.gguf`
for images. The image measurements ran `--layer-split 4` without the drafter;
the drafter and the vision tower together have not been measured. CLI:

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
  --model $DIR/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf \
  --backend ggml_cuda --layer-split 4 --input prompt.txt
```

## Backends

| Backend | V4.1 on the runtime |
|---|---|
| `ggml_cuda` | The preset's default backend. TensorSharp-owned CUDA nodes run V4.1's exact F32 attention, its row-invariant products and the wide top-k on the fused-op backend; ggml stays unchanged. Local and multi-node layer split, TP and the hybrid. |
| `cuda` | The CUDA graph executor, on one device or a local layer split. Its loading and memory were measured with the full checkpoint on four A40s (design record, S9). Its serving speed has not been re-measured. |
| `ggml_metal`, `ggml_vulkan` | Text, vision and host experts. V4.1's own graph ops run between the host-expert pauses: on `ggml_metal` as TensorSharp's Metal kernels, on `ggml_vulkan` on the host ([Host experts](#host-experts)). The removed engines had no Vulkan vision. |
| `mlx` | Text, vision, DSpark and host experts. |
| `ggml_cpu`, `cpu` | Correctness and portability paths, not serving paths: every token reads six of 384 routed experts per layer from the mapped shards. `cpu` needs no native library. |

The old `TS_DSV41_ALLOW_NON_CUDA_GPU` opt-in no longer exists. Every backend
above is a supported runtime lane.

## Multi-GPU and multi-node

- **Layer split** (`--layer-split N`). Stages of whole layers. The planner
  weighs each stage's weights, a drafter's bytes on the head's stage, and the
  staging buffer of host experts. Rows, the stage carry and V4.1's stage extra
  stay on the devices and cross through a reused page-locked buffer; peer
  access is never needed. On four A40s the default plan is
  [0, 12) [12, 22) [22, 31) [31, 40).
- **Tensor parallelism** (`--tp N`). Each rank keeps V4.1's single K=V latent
  head. The grouped output projection splits by whole groups, so a degree that
  does not divide the groups is refused. The routed experts use a gathered
  layout that answers as one device would. The Engram tables split by rows over
  the ranks where they are gathered on the devices. When the devices cannot hold
  every routed expert, the first layers keep their experts on the host, planned
  from the device with the least room (rank 0 also holds the DSpark drafter).
  Each such layer runs once on the host, and rank 0 carries the result into the
  ranks' sum. `--n-cpu-moe N` overrides the plan. The 1214 preset with `--tp 4`
  on four A40s keeps 18 of 40 layers on the host.
- **Hybrid** (`--layer-split S --tp R`). Stages of tensor-parallel groups.
- **Multi-node** (`--tp-node-id` / `--tp-peers`, on `ggml_cuda` only).
  - Layer split, TP and the hybrid all span nodes; every node runs the same
    forward calls as graphs.
  - A node boundary carries what a local stage boundary carries. YOCO cuts on
    the node that holds its replay layer.
  - The nodes vote on the model and the settings before loading.
  - The driver mirrors every slot operation to the workers, so a multi-node
    server keeps sequence slots and prefix reuse.
  - DSpark works across a multi-node layer split when the driver runs the last
    stage. It is refused across multi-node TP.
  - Validated as two processes on one four-GPU machine over TCP loopback. Every
    logit vector matched one process on the same GPUs bit for bit, for layer
    split, TP and the hybrid. Nodes on separate machines have not been measured.

`--backend cuda --layer-split N` across nodes (the direct-CUDA engine's
distributed stages) was removed with that engine.

## Host experts

`--n-cpu-moe N` keeps the routed experts of the first N layers on the host and
`--cpu-moe` keeps them all there. Both use the shared MoE host path, with
V4.1's clamped SwiGLU, as other MoE families do. `--cpu-moe-threads` /
`TS_CPU_MOE_THREADS` size its pool the same way too.

On `ggml_cuda` a prompt chunk streams an offloaded layer's routed experts to
the device in expert groups, through one 512 MiB staging buffer a rank. With
`--n-cpu-moe 2` on four A40s the runtime prefilled 400-405 tok/s at 512 tokens
and 466-474 at 2,048.

On `ggml_metal` and `ggml_vulkan` V4.1's own graph ops (the trained cache
rounding and the candidate filter's pooling, which ggml has no op for) run
inside each slice between the host-expert pauses, as they do in a graph
without pauses: queued on the Metal queue as TensorSharp's kernels, or on the
host for `ggml_vulkan`. Before 2026-12-13 such a graph failed at its first
step.

The accelerator expert tiers serve V4.1's layers as they serve other MoE
families: a layer's most-routed experts in device slots (fixed slots from the
routing profile, plus a window on unified memory and on `ggml_cuda`), the GPU
computing the routes they hold and the host the rest. The tier clamps the gate and up products at
the SwiGLU limit as the host kernels do: as ggml ops on every GGML backend,
and in the arguments of Strata's tier kernels and grouped expert GEMM on
`ggml_metal`, whose decode steps then run on the event seams. Before
2026-12-13 a clamped layer took no tier and the host computed every route.
The grouped expert GEMM takes Q2_0, IQ2_XXS, IQ2_XS and IQ1_M experts (the last
three are what the GSQ-RCO files mix layer by layer); other formats' prompt
chunks stream through ggml's `MUL_MAT_ID`.

On `ggml_cuda` the window is filled from page-locked host copies of the experts
outside the fixed slots. The device copies a decode step's missed experts into
the window and streams a prompt step's, and computes every route itself; an
expert that has become hotter than a fixed one takes its slot. The copies take
the memory the host (or its cgroup) has available less a twelfth of it (4 to
8 GiB), or `TS_HOST_MOE_IO_CACHE_GB`. On Linux, experts that do not fit there stay in the
model file, least routed first, and the copies are a cache of it: a decode step
reads a missed one straight from the file into the copy routed to longest ago,
and the next layer's likely misses are read in the background meanwhile
(`TS_MOE_TIER_PREFETCH`). Elsewhere the window needs a copy of every expert.
With a window no routing profile is needed, though where experts stay in the
file a profile decides which ones. A layer split tiers each stage on its own
device, and prompt steps carry up to 4,096 rows of a sequence instead of 512.
Two A40s with 100 GB of host memory, the 1214 GSQ-RCO `IQ2_XXS` (123 GiB of
routed experts), `--layer-split 2`: decode 13.4-13.8 -> 31-34 tok/s, prefill
about 220 -> 460-575 tok/s at 2,000 tokens and 690-750 at 8,000. Two 24 GB MIG
slices of an RTX PRO 6000 Blackwell with 62 GB of host memory, the same file
(medians, two runs before and four after): decode 3.5-4.2 -> 17.9-19.0 tok/s, the
first token of a 2,000-token prompt after 30.5 -> 4.1 s and of an 8,000-token one
after 119 -> 11.0 s. `--tp 2` loads the file there too, but decodes only 4.0-4.7
tok/s: use `--layer-split`.

Two kernels of TensorSharp's own shorten those prompts on NVIDIA devices with
tensor cores. A streamed layer's IQ1_M, IQ2_XXS and IQ2_XS experts are multiplied
on int8 tensor cores; ggml-cuda has no such kernel for IQ1_M and dequantizes its
experts one by one. IQ1_M takes the tokens in two int8 parts and is closer to the
exact products than ggml's (`TS_GGML_CUDA_ROUTED_FFN=0` returns to ggml's). The
sparse MLA attention of a prompt multiplies halves and adds in F32, each F32
factor split into two halves; 4,096 rows over 8,192 keys take 41 instead of 93 ms
(`TS_GGML_CUDA_MLA_PREFILL_MMA=0` returns to the F32 kernel).

On `ggml_metal`, where the experts do not fit the memory a load may wire, prompt
steps carry up to 2,048 rows instead of 512, and the Engram rows are read from
their file with parallel `pread`s instead of page faults. An M5 Pro with 48 GB,
the 1214 GSQ-RCO `IQ2_XXS-Engram-Q3_K` (222.9 GB on the SSD), two runs before
(means) and six after (medians): a 2,000-token prompt 25.4 -> 6.7 s, an
8,000-token one 96.4 -> 25.7 s, decode 8.4-10.1 -> 13.8-15.6 tok/s on code, prose
and Chinese. Memory wired at the peak was about 38.6 GB. What brings it there,
with the Metal 4 tensor API (an M5):

- A prompt span of 9 rows or more computes its experts on the grouped GEMM from
  a 3.3 GB ring of slots. The next layer's likely experts are read into it while
  this layer computes. The host's expert cache shrinks to 256 MB, and the window
  takes the rest.
- A decode step reads its misses and the next layer's likely ones
  (`TS_MOE_TIER_PREFETCH`) in 256 KiB pieces, so a step's own reads overtake the
  guesses, and the pieces of a wrong guess nobody read yet are dropped.
- The GPU computes the experts a step has in place while the missing ones are
  still being read, then the rest.

The last two and the ring follow [Splash](https://github.com/incoai/splash).

`--tp N` keeps the shared expert of a host-served layer whole on rank 0: the
GSQ-RCO files store it in blocks that two ranks cannot split.

Without a window a discrete GPU keeps the layer plan until the routing profile
covers the model, and records every layer's routing meanwhile. The YOCO layers 20-39 prefill only
the last 140 positions of a prompt call, so they record far fewer routes than
layers 0-19 (3,636 against 58,734 a load of the engine benchmark's text_short and
prefill_8k on the 1214 UD-Q2_K_XL). Once the profile's busiest layer has 20,000
routes, each other layer needs 8 routes a routed expert, so the second load
takes the tier, where six loads had kept the layer plan first.

## Engram tables

The Engram tables stay in the checkpoint's quantization. Where they fit on the
devices, the graph gathers each layer's rows from the quantized table. Larger
tables stay as host file mappings that the runtime warms with parallel reads
after load, and the selected rows are read on the host. The 1017's 125.9 GiB
Q5_K table stays host-mapped on A40s.

Every node of a multi-node run maps the same file, and a node that holds no
Engram layer loads no table. No variable chooses the placement any more:
`TS_DSV41_ENGRAM_DEVICE`, `_WARM`, `_THREADS` and `_RANDOM` were removed.

## KV cache, context and YOCO

- **KV cache.** The KV caches are F16 on every backend. `KV_CACHE_DTYPE=q8_0`
  and `q4_0` are refused, with a message that names DeepSeek V4.1. An `f32`
  request runs F16 and prints a notice.
- **YOCO bounded replay** (on by default, `TS_DSV41_YOCO_KEEP`, default 140).
  - From the first ratio-1 layer on (layer 20 of 40), a prompt call computes
    only its last 140 positions, on every backend. That makes prefill
    approximate. `TS_DSV41_YOCO_KEEP=0` runs every layer over every position.
  - Calls that carry an image, verify windows and one-row steps always run
    every row.
  - A DSpark drafter whose target layers come at or before the replay layer
    turns YOCO off. The 1017 drafter's targets 37-39 keep it on.
  - Measured on the 1017 (paired wikitext-2 NLL), YOCO costs 0.60% perplexity
    against exact prefill.
- **Rewinds.** A rewind into a call's skipped positions re-prefills instead of
  reusing the cache.

## Speculation: n-gram and DSpark

- **n-gram.** `--spec --spec-type ngram` drafts without trained weights and
  works without a drafter loaded. V4.1's position-addressed states (the
  compressor rings and the Engram history) rewind by position after a partial
  rejection.
- **DSpark.** `--draft-model` loads a V4.1 drafter, and it works on every
  backend. Two layouts are accepted:
  - `deepseek41-dspark` (stages spelled `mtp.*` or `dspark.*`), see
    [Prepare the optional DSpark companion](#prepare-the-optional-dspark-companion);
  - the 1017's llama.cpp `dflash` export.

  The drafter runs as the shared block drafter, with the target family's own
  blocks as its stages. It sits on the head's stage, its first rank under TP.
  A greedy request's schedule does not depend on timing, so sending the same
  prompt again gives the same text.

Measured with the 1017 `UD-IQ2_XXS` and its Q8_0 drafter on `ggml_cuda
--layer-split 4 --n-cpu-moe 2` (greedy, 256 tokens, the server's gate of 0.35
and five drafts):

| Prompt | DSpark tok/s (acceptance) |
|---|---|
| code | 36.8 (0.81) |
| quote-back | 35.4 (0.85) |
| random digits | 25.6 (0.79) |
| Chinese | 24.8 (0.68) |
| prose | 24.6 (0.67) |

Plain greedy decode on the same placement ran 23.7-24.1 tok/s. On code that is
about 1.5x. Teacher-forced over the removed engine's own DSpark text, the
runtime accepted within 0.02 of its acceptance on every prompt.

## Serving and KV reuse

V4.1 serves on the shared runtime's slots, unified steps and radix prefix
cache, like every other runtime family:

- concurrent requests share batched steps;
- a follow-up turn reuses the cached prefix;
- prefix checkpoint files (format 8) carry the Engram token history and YOCO's
  skipped spans.

On four A40s the runtime reused the prefix of every second turn in 30 two-turn
conversations, where the removed engine reused 14. Four concurrent ~10K-token
prompts ran without running out of device memory.

## Chat, tools, and JSON

V4.1 uses explicit BOS and `<｜System｜>` framing, and spaced DSML tags such as
`<｜DSML｜ calls>` and `<｜DSML｜ invoke name="tool">`. The removed DeepSeek V4's
unspaced DSML format is incompatible. The renderer handles system, user, developer, assistant, and
tool history; parallel tool results are reordered by their source call IDs.
String tool arguments preserve whitespace, and incomplete invocations are not
dispatched. Inside complete DSML invokes, the parser also accepts the plain
`<parameter name="...">` and `</parameter>` variants observed from Q2_K.
Unrecognised or malformed parameter markup is rejected rather than converted
to empty or partial arguments. The OpenAI chat endpoint retains incoming tool calls, reasoning,
and tool-result IDs when rendering the next turn.

The V4.1 OpenAI chat endpoint constrains declared tool calls with a
request-local DSML grammar. `tool_choice: "auto"` leaves ordinary answers
unconstrained and activates only after the model opens a calls block. With
thinking enabled, activation also waits for `</think>`, so quoted tool syntax
inside reasoning does not start a call. `required` requires a call to a
client-declared function; a named choice restricts that call to the named
function. `none` prevents tool-call output, and `parallel_tool_calls: false`
limits a calls block to one invocation. Internal skill rounds receive fresh
grammar state. Other model families keep their existing policy behavior.

The tool grammar enforces declared names, required parameters, optional
omissions, primitive types, primitive enums/constants, and recursively typed
objects/arrays. It emits parameters and object properties in schema order.
Nested open objects with no declared properties accept arbitrary JSON maps.
For objects with declared properties, generation emits only those properties,
even when the schema permits additional keys. Function parameter schemas with
no declared properties retain the no-argument function convention. Typed
`additionalProperties` schemas are unsupported and rejected explicitly.
Declared integer `enum`/`const` values must be JSON integer literals in the
signed 64-bit range; other encodings or values are rejected before generation.
Ordinary numeric arguments retain the existing Int64-or-double parser behavior;
the lossless argument guarantee below concerns strings, not arbitrary-precision
JSON numbers.
Unsupported assertions, including type unions, schema combinators, patterns,
numeric bounds and string/array length bounds, return HTTP 400 before
generation. This supported subset applies to tool parameters; JSON response
schemas use the existing separate compiler.

Ordinary strings can use the trained raw `string="true"` representation.
Strings containing reserved DSML delimiters remain representable through
`string="false"` with a JSON string: JSON escapes such as `\u003c` preserve
the exact decoded value without closing the surrounding tool markup. The
same protection is retained when parsed calls are rendered into later tool
history, including strings and keys inside nested JSON. Ordinary history
formatting remains unchanged. Raw strings also reserve the `<param`, `</param`,
`<invoke` and `</invoke` tag families so these mistyped tool tags cannot absorb the
rest of the response as argument text. Literal strings containing those prefixes
use the same lossless JSON alternative; ordinary XML such as `<x>` and comparison
signs remain valid raw text. The strict parser is unchanged. Grammar tests establish syntax and argument
round trips; full-checkpoint tool selection and accuracy are measured
separately, with unconstrained baseline failures retained.

The reasoning renderer uses the reference default effort of 50. Ordinary chat
drops past reasoning; tool-enabled chat preserves it. Cached raw assistant
tokens cannot override this history policy. With thinking enabled, JSON grammar
enforcement starts after `</think>`; otherwise it starts at the first output
token. Prompt and parser tests establish format compatibility, not model-level
tool selection, reasoning quality, or JSON task accuracy.

The Chat Completions endpoint accepts `response_format` with thinking enabled for V4.1
because its protocol declares that delayed grammar trigger. This combination
requires JSON grammar enforcement. To request a
JSON final answer after a tool round trip, retain the tool history and catalog
and send `tool_choice: "none"`. Active tool generation and `response_format`
remain mutually exclusive. Validation checks the assistant content channel;
reasoning-only text never counts as a final answer.
These tool-policy and thinking/JSON guarantees apply to `/v1/chat/completions`.
The existing `/v1/responses` surface does not support the same V4.1 tool-history
round trips or reasoning-plus-JSON combination.

Because V4.1 renders tool declarations and parses DSML calls, it is also
eligible for skills, the code tools (`--code-exec`) and, on the server,
[sub-agent delegation](../multi_agent.md), which is on by default in the Web UI's
chat (an API request asks for it with `multi_agent: true`). No delegation results are
published for V4.1.

For V4.1, reaching `TS_THINKING_BUDGET` emits the trained `</think>` token and
continues the final answer within the original `max_tokens` limit. The default
budget is 75% when the requested output allowance is at least 512 tokens.
Smaller allowances have no automatic thinking budget; an explicit positive
`TS_THINKING_BUDGET` still applies. `0` disables that budget.
The closing token also consumes one output token. This transition has test
coverage; full-checkpoint thinking workflows are recorded in the
[validation report](../deepseek41_validation.md).
While this V4.1 policy is active, the repetition guard also requests the same
normal closing-token transition if reasoning enters a detected loop. Repetition
in the final answer still stops generation. Disabling the request or scheduler
repetition guard disables this early transition; cancellation, EOS and the
original output limit retain precedence.

## Environment variables

V4.1 reads the same variables as the other runtime families. These are the
ones that matter for it; the [environment matrix](../env_var_feature_matrix.md)
describes each one.

| Variable | For V4.1 |
|---|---|
| `TS_DSV41_YOCO_KEEP` | YOCO bounded replay: unset keeps 140 positions, `0` runs exact prefill ([KV cache, context and YOCO](#kv-cache-context-and-yoco)) |
| `KV_CACHE_DTYPE` | `f16` (default); `q8_0` / `q4_0` are refused; `f32` runs F16 and prints a notice |
| `TS_N_CPU_MOE`, `TS_CPU_MOE`, `TS_CPU_MOE_THREADS` | The environment spellings of `--n-cpu-moe`, `--cpu-moe` and `--cpu-moe-threads` ([Host experts](#host-experts)) |
| `TS_HOST_MOE_PIN*`, `TS_HOST_MOE_IO_CACHE_GB`, `TS_MOE_TIER_STATS` | The shared host-expert path's pinning, read cache and tier statistics |
| `TS_RETAINED_FUSED_CACHE_MAX` | How many finished conversations' states stay retained for their next turn |
| `TENSORSHARP_LAYER_SPLIT_DRIVER_STAGE` | Which stage of a multi-node layer split the driver runs |

`TS_BATCHED_FUSED_DECODE` no longer applies to V4.1: the runtime's unified step
always batches its slots.

**Removed with the direct-CUDA uploader.** `TS_DSV4_LOAD_THREADS`, `TS_DSV4_LOAD_CHUNK_MB`
and `TS_DSV4_LOAD_STATS` were first renamed `TS_LOAD_THREADS`, `TS_LOAD_CHUNK_MB` and
`TS_LOAD_STATS`, the settings of the direct-CUDA engines' weight uploader
(`CudaWeightArena`). Stage S11 of the GLM-5.3-Flash migration deleted that uploader with
its last user, the GLM direct-CUDA engine, so all six names now stop the host at startup:
the shared decoder runtime's loader sizes its own reads.

**Removed.** These went with the removed engines. Setting one stops the server
or CLI at startup with `<NAME> was removed: <advice> Unset it.`
(`RemovedEnvironmentVariables` in `TensorSharp.Runtime/RemovedCliFlags.cs`).

- Prefill and threads: `TS_DSV4_UBATCH`, `TS_DSV4_THREADS`.
- Diagnostics: `TS_DSV4_PERF`, `TS_DSV4_NODE_DUMP`, `TS_DSV4_NODE_DUMP_LIMIT`,
  `TS_DSV41_TRACE_DIR`, `TS_DSV4_CPU_TRACE_DIR`, `TS_DSV4_CPU_TRACE_NT`,
  `TS_DSV4_CPU_DEBUG`, `TS_DSV4_CUDA_TRACE_DIR`, `TS_DSV4_CUDA_DEBUG`,
  `TS_DSV4_CUDA_SYNCDBG`, `TS_DSV41_VISION_TRACE_DIR`.
- Device memory and the graph cache: `TS_DSV4_VRAM_RESERVE_MB`,
  `TS_DSV4_GRAPH_CACHE`, `TS_DSV4_GRAPH_CACHE_HEADROOM_MB`.
- Kernel and path selectors: `TS_DSV4_FUSED`, `TS_DSV4_FA`, `TS_DSV4_GATHER`,
  `TS_DSV41_SPARSE_FA`, `TS_DSV41_COMPACT_RAW_GATHER`, `TS_DSV41_MQA_DECODE`,
  `TS_DSV41_VISION_BF16_GEMM`, `TS_DSV41_VISION_FA`.
- Placement and the host lane: `TS_DSV41_ALLOW_NON_CUDA_GPU`,
  `TS_DSV41_KV_MIRRORS`, `TS_DSV41_TP_HOST_TOKENS`, `TS_DSV41_HOST_LANE`,
  `TS_DSV41_LOOKAHEAD`.
- Checkpoints and retention: `TS_DSV41_REWIND_CHECKPOINT`,
  `TS_DSV41_RETAINED_CACHE_MB`.
- Engram: `TS_DSV41_ENGRAM_DEVICE`, `TS_DSV41_ENGRAM_WARM`,
  `TS_DSV41_ENGRAM_THREADS`, `TS_DSV41_ENGRAM_RANDOM`.
- I/O and loading: `TS_DSV4_MMAP`, `TS_DSV4_MLOCK`, `TS_DSV4_SPINPOOL`,
  `TS_DSV4_BUFFER_SHARDS`, `TS_DSV4_LOAD_CONTIGUOUS`,
  `TS_DSV4_LOAD_DROP_CACHE`, `TS_DSV4_WARM_PREAD`, `TS_DSV4_MOE_MMAP`. The
  shared loader reads with up to 16 contiguous readers and drops an upload's
  page cache on its own when the load would not fit the host allowance.
- `TS_DSV4_SELECT_KEYS` and `TS_DSV4_GEMV_BLOCK`: the keyed MoE select and the
  block GEMV are always on, since only the slower paths remained behind them.

The removed eng tool options are refused with exit 2: `--runtime`
(`eng/TeacherForcedNll`, `eng/DsparkTeacherForced`), `--deepseek-runtime`
(`eng/StageHandOffProbe`) and `--family`
(`eng/validation/DeepSeek41DistributedProbe`).

## Validation

The synthetic suites run on each backend lane the test host has:

| Test class | What it holds |
|---|---|
| `DeepSeek41RuntimeConformanceTests` | One test per mechanism V4.1's serving contract claims |
| `DeepSeek41RuntimeGoldensTests` | Each lane's frozen outputs (text, rewinds, layer split), exact and under YOCO |
| `DeepSeekRuntimeServingTests` | Batched slots, continuous batching, the prefix cache and checkpoint files |
| `DeepSeekRuntimeDsparkTests` | DSpark equals plain greedy, rejections leave no trace, host experts and expert tiers with the clamped SwiGLU |
| `DeepSeekRuntimeTensorParallelTests` | TP, layer split and the hybrid against one device |
| `DeepSeek41VisionRuntimeTests` | The vision tower's rows and image answers |
| `DeepSeekRuntimeDecodeAdvanceTests` | Decode steps that advance a kept graph equal traced steps |
| `DeepSeekDirectCudaPathTests` | Which kernels the direct `cuda` lane runs, and that its decode steps replay |
| `MultiNodeGraphPipelineTests` | Multi-node layer split, TP, hybrid, DSpark and serving against one process |
| `KvResetGraphReuseTests` | A KV reset keeps the cached graphs |
| `GraphDeepSeekOpsConformanceTests` | V4.1's graph ops on every executor |
| `Dsv4DenseRowInvarianceTests` | Row invariance of the shared dense kernels |

## Measured on real weights

For 1214, see [the preset and its tests](#run-the-1214-preset). The table below used the 1017 `UD-IQ2_XXS` on `ggml_cuda` with four A40s and no
peer access. Each runtime arm was compared with the removed engine on the same
machine; the [design record](../design/deepseek-unified.md#7-stages) has every
table.

| Check | Result |
|---|---|
| Quality: paired teacher-forced NLL on wikitext-2, 20 x 4,608 tokens, YOCO default | `--layer-split 4` ppl 2.6841 vs the removed engine's 2.6839 (ratio 1.00006); `--tp 4` 2.6866 (1.00099); hybrid `--layer-split 2 --tp 2` 1.00037 of `--layer-split 4` |
| `--tp 4` speed (CLI bench) | pp512 612.8, pp4096 696.7, decode 37.4 tok/s (removed engine: 697.6 / 977.8 / 36.5) |
| First token after a cold launch, `--layer-split 4` | 21.3 s (ready 18.8 s) vs 22.5-24.0 s |
| DSpark, `--layer-split 4 --n-cpu-moe 2` | [Speculation](#speculation-n-gram-and-dspark) |
| Images, `--layer-split 4` | [Vision](#prepare-the-optional-vision-companion) |

## Current limits

- The real-weight serving comparisons here cover `ggml_cuda` and `ggml_vulkan` on A40s.
- On the 1017 checkpoint, prefill under `--tp 4` is below the removed engine's (x0.88 at 512 tokens,
  x0.71 at 4,096). Prefill with host experts (`--n-cpu-moe 2`) is x0.74 of it at
  2,048 tokens: the experts' host-to-device rate bounds it.
- Host experts and expert tiers on `ggml_metal` are checked on
  the synthetic fixture only (`DeepSeekRuntimeDsparkTests`), not with real weights.
- DSpark is refused across multi-node TP. Multi-node runs on `ggml_cuda` only,
  and has been tested as processes on one machine.
- Audio input is refused (the checkpoint has no audio decoder).

## History

The removed engines' measurements, profiles and placement studies (2026-09 to
2026-11) are kept as a dated record in the
[validation report](../deepseek41_validation.md). They describe code that no
longer exists, and their variables and options are gone. The stage-by-stage
comparison of the runtime with those engines is in the
[design record](../design/deepseek-unified.md).
