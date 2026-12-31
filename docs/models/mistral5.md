# Mistral 5 (`nemochonk`)

[← back to model index](README.md) | [中文](mistral5_zh-cn.md)

Mistral 5 Nano Preview ([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview))
is a hybrid mixture of experts with 95B parameters, of which a token uses about 7B. It reads text and images, writes text,
reasons before it answers and calls tools. TensorSharp runs it on the
[shared decoder runtime](../design/unified-execution.md) with every backend.

| Property | Value |
|---|---|
| GGUF architecture key | `nemochonk` |
| Source class | [`NemoChonkRuntimeModel`](../../TensorSharp.Models/Models/NemoChonk/Runtime/NemoChonkRuntimeModel.cs) on the shared decoder runtime |
| Vision tower | [`PixtralVisionTower`](../../TensorSharp.Models/Models/NemoChonk/PixtralVisionTower.cs) with [`PixtralImageProcessor`](../../TensorSharp.Models/Models/NemoChonk/PixtralImageProcessor.cs), from the model's mmproj |
| Chat format | [`ChatTemplate.Mistral5.cs`](../../TensorSharp.Runtime/ChatTemplate.Mistral5.cs) and [`Mistral5OutputParser`](../../TensorSharp.Runtime/OutputParser.Mistral5.cs) |
| Modalities | Text and images in, text out |
| Reasoning | Always on; `low`, `high` (the default) or `xhigh` |
| Tool calling | Yes; `tool_choice` is enforced by a grammar. Eligible for skills, the code tools and [sub-agent delegation](../multi_agent.md) |
| Context window | 1,048,576 tokens in the file's metadata. The longest prompts run here had 130,000 (RTX A40) and 65,000 (M5 Pro) |
| K/V cache | `f16` or `f32`, about 10 KiB a token at `f16`; a `q8_0` or `q4_0` request runs as `f16` |
| Speculative decoding | The model's MTP head (a GGUF of its own), a DFlash2 drafter, or n-gram drafts |
| Placement | One device, `--tp N`, `--layer-split N`, both together, several nodes on `ggml_cuda`, or experts in system memory |
| Licence | Mistral 5 Ecosystem Open-Weight License, [not an open-source one](#licence) |

## Quick start

Two presets download pinned files on the first run and use the files that are already there:

```bash
# Apple Silicon with 48 GB of memory: UD-IQ2_XXS, the projector and a DFlash2 drafter (31.3 GB)
dotnet run --project TensorSharp.Server.Host -c Release -- --config config/mistral-5-nano.json

# one NVIDIA GPU with 48 GB: UD-IQ2_XXS, the projector and the MTP head (33.7 GB)
dotnet run --project TensorSharp.Server.Host -c Release -- --config config/mistral-5-nano-cuda.json

# a question about a picture, from the command line
dotnet run --project TensorSharp.Cli -c Release -- --config config/mistral-5-nano.json \
  --image photo.png --input question.txt
```

`--mmproj none` leaves the projector out and `--no-spec` the drafter. TensorAgent offers the same files as
**Mistral 5 Nano 95B-A7B** in its 48 GB tier.

By hand, for another file of the same repository:

```bash
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --revision 230bd63684ec5070de38c6feecec8ce2767de429 \
  --include "UD-Q4_K_XL/*" mmproj-BF16.gguf --local-dir models/nemochonk-nano-95b-a7b
dotnet run --project TensorSharp.Server.Host -c Release -- --backend ggml_cuda --tp 2 \
  --model models/nemochonk-nano-95b-a7b/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj models/nemochonk-nano-95b-a7b/mmproj-BF16.gguf
```

## Files

[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429)
at revision `230bd636`:

| File | Size | Where it ran |
|---|---|---|
| `…-UD-IQ2_XXS.gguf` | 26.8 GB | a 48 GB Mac; one RTX A40 (48 GB) |
| `…-UD-IQ3_XXS.gguf` | 41.4 GB | one RTX A40, without the projector and a drafter |
| `UD-Q4_K_XL/` (two shards) | 53.4 GB | two RTX A40 with `--tp 2` or `--layer-split 2`; one with the experts of 8 layers in system memory |
| `…-UD-Q2_K_XL.gguf`, `…-UD-Q3_K_XL.gguf`, `UD-Q8_K_XL/` | 38.3, 49.9 and 58.0 GB | not run |
| `mmproj-BF16.gguf` | 3.4 GB | with every backend above |
| `mtp-…-Q8_0.gguf` | 3.5 GB | the model's MTP head, `--draft-model` |

[tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/tree/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6)
(1.1 GB) is a DFlash2 drafter for this model. TensorSharp reads it as published: `--draft-model` takes the `.safetensors`
file, with its `config.json` in the same directory.

Take the BF16 projector: llama.cpp reported NaN from the F16 one on Vulkan. The main files do not contain the MTP block.

## Reasoning, tools and structured output

**The model always reasons.** It opens every reply with a `[THINK]` block, which TensorSharp returns as the reasoning. A
request chooses how much with `reasoning_effort`:

| Request | Level in the prompt |
|---|---|
| `low`, `none`, `minimal`, or thinking switched off | `low` |
| nothing, `medium`, `high` | `high`, the template's default |
| `xhigh` | `max`, as the model card calls it |

The value `max` itself is refused with HTTP 400, as for every model. The command line renders `high` unless
`--reasoning-effort` names another level, with or without `--think`. A turn with a token limit keeps part of it for the answer:
when the reasoning reaches its [budget](../env_var_feature_matrix.md), TensorSharp closes the block and the model answers.

**Sampling.** The model card asks for temperature 1.0, top-p 1.0 and min-p 0.005, without a top-k or a repetition penalty. The
GGUF names the first three, and the presets also switch the default top-k of 40 off (`--top-k 0`).

**Tools.** Calls are `[TOOL_CALLS]name[ARGS]{…}`, several in a row for parallel calls. With `tool_choice` `required` or a named
function, a grammar holds the reply to a declared tool and its schema; with `auto`, the grammar takes over once the model starts
a call. Results are put in the order of their calls, whatever order the client sends them in.

**Structured output.** `response_format` with `json_object` or `json_schema` starts to hold after the reasoning. A reply that begins
without any is held to its JSON, or to the call that `tool_choice` requires, from its first token.

**Text is text.** A control token spelled out in a message, a tool result or a tool's description (`[INST]`, `</s>`) is encoded as
characters, not as the token, and a reply that spells one (`[/THINK]`, `[TOOL_CALLS]`) keeps it as text: only the token itself
ends the reasoning or starts a call. A message with an unknown role is refused with HTTP 400.

**A begun answer.** If the last message is an assistant's, the model goes on writing it, usually opens its reasoning after a few
words and then gives a whole answer. TensorSharp leaves that as it is: held back from reasoning there, the model wrote nonsense, in
llama.cpp too.

## Images

The projector takes PNG, JPEG and the other formats of the [image pipeline](../../USAGE.md). A picture keeps its proportions, is
scaled down to at most 1,540 pixels on its longer side and costs one token for each 28 x 28 pixels plus one for each row of them:
a 924 x 616 picture 748 tokens, the largest 3,080. Several pictures may stand in one conversation, and the prefix cache reuses
them.

Preprocessing gives llama.cpp's sizes (6,000 random ones compared), and the tower's rows were closer to a full-precision reference
than llama.cpp's on four of five test pictures. Questions about a receipt, a newspaper page, a grid of digits, a strip and a
large photograph were answered correctly on `ggml_metal`, `ggml_cuda`, `cuda` and `ggml_vulkan`.

| Encoding a picture of | M5 Pro, `ggml_metal` | llama.cpp there | RTX A40, `ggml_cuda` | llama.cpp there |
|---|---|---|---|---|
| 644 x 504 | 0.27-0.29 s | 0.46 s | 0.15 s | - |
| 924 x 616 | 0.51-0.55 s | 1.03 s | 0.28 s | 0.33 s |
| 1540 x 1540 | 3.9-4.1 s | 10.0 s | 2.0 s | - |

## Speculative decoding

A drafter proposes tokens that the model then checks, so it changes the speed, not the distribution of the answers. The first
load measures what a step of each width costs on the machine (5 to 10 seconds, kept on disk), and every step's length is chosen from
those costs and from how many drafts were accepted before. `--spec-pmin` turns that choice off; leave it unset.

- **Apple Silicon:** the DFlash2 drafter, as in the preset. The MTP head's own steps cost more there, and it gained less.
- **NVIDIA:** the MTP head, as in the preset. DFlash2 was about as fast on code, reasoning and Chinese text, and slower on prose. On
  Chinese text neither gained anything on an RTX A40.
- **Without a download:** `--spec --spec-type ngram` drafts from the conversation's own text.

With a `--draft-model` file that is neither, the CLI says what the model needs and decodes without a drafter; the server does not
start.

## Speed

UD-IQ2_XXS unless noted. The tables with llama.cpp b13665 put the same requests to both servers, with greedy sampling, `low`
effort and no drafter; llama.cpp ran with `-b 2048 -ub 2048`.

### Apple M5 Pro (20 GPU cores, 48 GB), `ggml_metal`

| | TensorSharp | llama.cpp |
|---|---|---|
| Prompt of 2,000 tokens | 2,404 tok/s | 633 tok/s |
| of 8,000 | 2,566 tok/s | 646 tok/s |
| of 32,000 | 2,406 tok/s | 584 tok/s |
| of 65,000 | 2,351 tok/s | 501 tok/s |
| One reply | 69 tok/s | 51 tok/s |
| 4 / 8 / 16 replies at once, together | 151 / 230 / 330 tok/s | 93 / 122 / 135 tok/s |

Replies of 1,000 tokens at the preset's sampling, in tok/s (mean of three seeds):

| Prompt | Plain | DFlash2 (the preset) | MTP head |
|---|---|---|---|
| Code | 68 | 89 | 74 |
| English prose | 68 | 82 | 72 |
| Reasoning | 68 | 107 | 79 |
| Chinese | 68 | 70 | 66 |

**Prompts round their rows to 8 bits here.** On a GPU with the Metal 4 tensor API (M5 and newer) the products of a prompt
chunk with quantized weights take INT8 activations, one scale for every 32 inputs. The steps of a reply, verify windows
included, never do. Over 55,296 tokens of real text behind prompts of 2,303 tokens the perplexity was 6.058 (6.056 with F16
activations, 6.059 computed 8 rows at a time), and the same token was the likeliest one at 98.6% of the positions (99.0% with
F16). `--prompt-products f16` turns the rounding off: a prompt of 7,300 tokens then takes 3.78 s instead of 2.84 s.

[Splash](https://github.com/incoai/splash) 1.9.3, a Metal engine with kernels written for this model, is a little faster on
prompts (2,570 tok/s at 7,300 tokens against 2,486 here) and faster with the same drafter: greedy requests to both servers ran
at 144 tok/s there and 105 here on code, 117 and 78 on prose, 94 and 83 in Chinese, 148 and 115 on reasoning (means over 16,
8, 8 and 6 prompts). On code a cycle there accepts 3.7 tokens in 25.8 ms, here 3.1 in 29.8 ms: a further row of a verify window
costs 0.6 to 0.8 ms there and 1.6 to 2.0 ms here.

On the CPU of this Mac the file decodes at 32 tok/s with `ggml_cpu` (prompts at 89 tok/s) and at 1 tok/s with the managed `cpu`
backend.

### NVIDIA RTX A40 (48 GB), `ggml_cuda`

| | TensorSharp | llama.cpp |
|---|---|---|
| Prompt of 2,000 tokens | 3,945 tok/s | 2,105 tok/s |
| of 8,000 | 4,347 tok/s | 2,304 tok/s |
| of 32,000 | 3,878 tok/s | 2,181 tok/s |
| of 65,000 | 3,257 tok/s | 1,959 tok/s |
| of 130,000 | 2,458 tok/s | 1,644 tok/s |
| One reply | 120 tok/s | 92 tok/s |
| 4 / 8 / 16 replies at once, together | 260 / 357 / 531 tok/s | 200 / 255 / 308 tok/s |
| Another question about a document of 8,000 / 32,000 / 65,000 / 130,000 tokens, first token after | 0.18 / 0.26 / 0.39 / 0.74 s | 1.0 / 1.2 / 1.5 / 2.0 s |

Replies of 1,000 tokens at the preset's sampling, in tok/s (mean of three seeds):

| Prompt | Plain | MTP head (the preset) | DFlash2 |
|---|---|---|---|
| Code | 113 | 126 | 124 |
| English prose | 113 | 123 | 114 |
| Reasoning | 113 | 133 | 136 |
| Chinese | 112 | 109 | 106 |

Larger files, 3,685 prompt tokens and 128 to 256 greedy tokens without a drafter:

| File and placement | Prompt | Decode |
|---|---|---|
| UD-IQ3_XXS, one A40 | 1.2 s | 88-89 tok/s |
| UD-Q4_K_XL, two A40, `--tp 2` | 1.8 s | 84 tok/s |
| UD-Q4_K_XL, two A40, `--layer-split 2` | 1.2 s | 72 tok/s |
| UD-Q4_K_XL, one A40, 8 layers' experts in system memory | 2.9 s (1,735 tokens) | 42 tok/s |

The same UD-IQ2_XXS file on that card decodes at 53 tok/s with `ggml_vulkan` and at 30 tok/s with direct `cuda`; the family's own
kernels exist for `ggml_cuda` and `ggml_metal` only.

## Memory

- **Experts in system memory.** A model that does not fit keeps the experts of some layers on the host, on one device, over
  `--layer-split` stages or beside `--tp`; only `--tp` and `--layer-split` together refuse it. `--n-cpu-moe N` and `--cpu-moe`
  choose the layers by hand. (Blocks 0, 1, 2 and 6 have no routed experts, so `--n-cpu-moe 7` moves three layers.)
- **`--tp N`** splits every layer over N = 2, 4 or 8 GPUs. The single K/V head and the router stay whole on each.
- **`--layer-split N`** gives each GPU a share of the layers. [Several nodes](../multi-node-inference.md) work on `ggml_cuda` for
  both; that was tested with processes on one machine, not over a network.
- **Cache.** Only 8 of the 40 layers keep keys and values, about 10 KiB a token together. The other 32 keep a recurrent state of a
  fixed size, so a long conversation costs little memory, and reuse of an earlier prompt starts from saved states.

## Architecture

40 blocks of 3,072 columns and a vocabulary of 262,144:

- **32 gated delta-product layers.** A linear attention with 24 heads. Each head keeps a 128 x 64 state; a token decays it once
  and applies three updates of one key and value each, then reads it. Queries, keys and values pass a causal convolution over four
  tokens first.
- **8 attention layers** (blocks 3, 7, 12, 17, 22, 27, 32 and 36): 16 query heads of 256 columns share one key and value head, without
  positions. Past 2,048 tokens each row attends the 2,048 cells that a small index scores highest.
- **28 layers of routed experts:** 512 experts, 10 a token, in a latent space of 768 columns, beside a shared expert. The router
  reads the residual streams as they were before the block's mixer. Four outer blocks have a dense feed-forward, eight have none.
- **Three residual streams.** Every block reads a weighted sum of them and writes to each at a weight of its own.
- **Activation:** `relu(16 tanh(x / 16))²`, without a gate.

TensorSharp builds a step as one graph on every backend. On `ggml_metal` and `ggml_cuda` kernels of its own take the parts that
these backends have no operator for or run slowly: the delta products, the reads and writes of the streams, the routed experts,
products of a few rows, and on an M5-class GPU the prompt's products with INT8 activations. `TS_METAL_STEP_KERNELS` and
`TS_CUDA_STEP_KERNELS` switch them off by group ([list](../env_var_feature_matrix.md)). The ideas come in part from other engines:
the scan that keeps a head's state in registers and the read that norms in one pass from
[DwarfStar](https://github.com/antirez/ds4) (MIT), the tiles for few rows from Splash (Apache-2.0); the
[notices](../../TensorSharp.GGML.Native/tsm/NOTICE.md) name them.

## Agreement with llama.cpp

Mean negative log-likelihood over the same mixed text (English, Chinese, code), UD-IQ2_XXS, TensorSharp minus llama.cpp b13665:

| Backend | Windows | Perplexity here / llama.cpp | Difference in nats a token | Same top token |
|---|---|---|---|---|
| `ggml_metal` | 2 of 4,608 tokens | 6.468 / 6.467 | +0.0001 ± 0.0009 | 98.7 % |
| `ggml_metal` | 6 of 1,024 | 8.570 / 8.564 | +0.0007 ± 0.0011 | 98.4 % |
| `ggml_cuda` | 2 of 4,608 | 6.483 / 6.471 | +0.0018 ± 0.0014 | 98.0 % |
| `ggml_cuda` | 6 of 1,024 | 8.582 / 8.589 | -0.0008 ± 0.0018 | 97.7 % |

The same tasks put to both servers on the A40, with greedy sampling and `low` effort:

| | TensorSharp | llama.cpp |
|---|---|---|
| Mathematics, logic, code, JSON, tools, formats and Chinese | 96 of 99 | 96 of 99 |
| Agent tasks of several turns | 31 of 31 | 31 of 31 |
| Questions about pictures | 111 of 114 | 111 of 114 |
| Replies in a given JSON schema | 60 of 60 | 60 of 60 |
| Facts from documents of 8,000 to 130,000 tokens | 28 of 28 | 28 of 28 |

Those answers about documents were limited to 48 tokens. The model reasons before it answers, so questions that join or count over
several places of a document were cut off in both engines; every answer that was finished was right. With room for 1,024 tokens
TensorSharp answered all 60 questions about documents of 8,000 and 32,000 tokens in English and Chinese (a third each look up a
fact, follow a chain of two or three, and add up or count) and all 36 questions of two conversations about documents of 24,000
tokens, on the M5 Pro with the preset. The other tasks there: 96 of 99, 30 of 31, 111 of 114 and 60 of 60. The agent task that
failed asks for the sum of eight numbers, which the model forms without a tool. In six further rounds it failed three times, and
every other task passed.

Both engines agree on the tokens of 164 test texts. Synthetic checkpoints compare every backend with a reference in double
precision written for the tests ([`NemoChonkReference`](../../InferenceWeb.Tests/NemoChonkReference.cs)).

## Not tested

- The published checkpoint on MLX, which ran synthetic checkpoints only. On a 48 GB Mac use `ggml_metal`.
- More than one short prompt of it on the CPU backends.
- Vulkan and CUDA on other cards than the A40, and Intel or AMD GPUs.
- Several nodes over a network.
- Prompts longer than 130,000 tokens (65,000 on the Mac).
- The original FP8 weights, whose activations are rounded to MXFP8 too; neither llama.cpp nor TensorSharp does that with the GGUF
  files.

## Licence

The weights, the GGUF files and the drafter come under the *Mistral 5 Ecosystem Open-Weight License*. It is based on the MIT
licence, with conditions: copies keep the copyright and permission notice, and a separate agreement with Mistral AI is needed to
offer the model as a service or with more than US$1 billion of revenue in twelve months. Read the
[text](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) before you deploy it.
