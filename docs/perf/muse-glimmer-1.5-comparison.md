# Muse-Glimmer 1.5 30B: TensorSharp, muse-inference and llama.cpp

[中文](muse-glimmer-1.5-comparison_zh-cn.md)

Meta's INT4 release of [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) on an Apple M5 Pro
and an NVIDIA RTX A5000, served by TensorSharp, by [muse-inference](https://github.com/meta-models/muse-inference) (the
publisher's engine) and by llama.cpp. Measured on 2026-12-20.

## Result

Every engine with its DFlash 2 drafter. Tokens a second; **bold** is the fastest.

| | TensorSharp | muse-inference | llama.cpp | TensorSharp before this work |
|---|---:|---:|---:|---:|
| **Apple M5 Pro** | | | | |
| Prompt, 804 tokens | **763** | 750 | 376 | 393 |
| Prompt, 4,856 tokens | **685** | 669 | 360 | 384 |
| Prompt, 20,090 tokens | 626 | **632** | 350 | - |
| Decode, six prompts | **44.6** | 37.9 | 31.0 | 22.5 |
| Decode behind 5K / 20K tokens | **34.1 / 34.1** | 32.0 / 28.8 | 28.1 / 23.0 | - |
| Four requests at once | 73.4 | **74.6** | 34.7 | - |
| **RTX A5000 24 GB** | | | | |
| Prompt, 804 tokens | **2,134** | 1,815 | 1,101 | 1,095 |
| Prompt, 4,845 tokens | **2,121** | 1,975 | 1,104 | 1,142 |
| Prompt, 20,095 tokens | **1,989** | 1,885 | 1,103 | 1,107 |
| Decode, six prompts | **113.9** | 84.9 | 87.8 | 90.2 |
| Decode behind 5K / 20K tokens | **102.3 / 91.9** | 68.9 / 61.8 | 72.2 / 68.9 | 77.2 / 116.9 |
| Four requests at once | **215.2** | 172.5 | 105.4 | 145.5 |

- **Decoding with the drafter** is 18% faster than muse-inference on the M5 Pro and 34% faster on the A5000.
- **Prompts** are level with muse-inference on the M5 Pro (within 2% either way) and 6-18% faster on the A5000.
- **Without a drafter** the engines are bound by memory bandwidth and lie within 2% of each other, but for llama.cpp on the A5000.
- **Answers** are as good as the other engines': see [Quality](#quality).
- **Since then** TensorSharp's prompts got faster on the M5 Pro: 707 -> 922 tok/s at 2,000 tokens and 704 -> 910 at 8,000 (December 30, 2026;
  the same results bit for bit, both operands of the products in registers). The tables keep the numbers of the comparison.
- "Before this work" is TensorSharp's main branch (fa9ee50f1) on the A5000 and the first version that loaded the model on the Mac.
  Main did not know the model's chat template and fell back to a generic one, so its replies are other texts: its decode rows
  compare step times, not the same tokens.

### Decode by prompt

| Tokens a second | code | math | essay | extraction | chat | translation | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| M5 Pro, TensorSharp | 42.4 | 69.5 | 28.1 | 145.7 | 29.3 | 50.2 | 44.6 |
| M5 Pro, muse-inference | 34.0 | 54.1 | 27.9 | 79.0 | 26.1 | 42.4 | 37.9 |
| M5 Pro, llama.cpp | 28.1 | 39.5 | 22.5 | 70.2 | 22.6 | 33.9 | 31.0 |
| A5000, TensorSharp | 95.9 | 164.5 | 76.4 | 345.7 | 79.2 | 131.9 | 113.9 |
| A5000, muse-inference | 75.5 | 132.6 | 52.6 | 288.2 | 56.6 | 102.1 | 84.9 |
| A5000, llama.cpp | 79.7 | 116.1 | 61.4 | 313.3 | 62.7 | 85.0 | 87.8 |

How much a drafter helps depends on the text: the engines' replies to a prompt part after some tokens, and with them the drafts
they accept. "all" is total tokens over total time.

### Without the drafter

| Tokens a second | TensorSharp | muse-inference | llama.cpp |
|---|---:|---:|---:|
| M5 Pro: decode, behind 5K / 20K tokens | **18.7**, 18.1 / 17.3 | 18.3, 17.6 / 17.1 | 18.4, 17.8 / 16.6 |
| M5 Pro: four requests at once | **62.4** | 56.7 | 46.1 |
| A5000: decode, behind 5K / 20K tokens | 44.2, 43.6 / 43.0 | **44.5**, 44.1 / 43.7 | 37.9, 37.4 / 36.9 |
| A5000: four requests at once | **149.1** | 128.6 | 124.9 |

### Memory

| | TensorSharp | muse-inference | llama.cpp |
|---|---:|---:|---:|
| A5000: loaded with drafter and projector, before a request | **14,827 MiB** | 19,271 MiB | 18,495 MiB (no drafter, 64K context) |
| A5000: peak over the speed runs, with the drafter | 22,937 MiB | 23,099 MiB | **19,979 MiB** |

TensorSharp and muse-inference keep finished conversations' caches in the memory that is free, so their peak says how much there
was, not how much they need. With its default prefix cache muse-inference ran out of memory on the A5000 in the 5K-token prompts
and had to be restarted; its rows above use `--prefix-cache-entries 0`. On the M5 Pro TensorSharp holds 17.0 GB once loaded with
the drafter.

### Pictures

Time of a request with one picture and one output token, median of five, in milliseconds:

| | TensorSharp | muse-inference | llama.cpp |
|---|---:|---:|---:|
| M5 Pro, 896 x 896 (1,024 picture tokens) | **2,944** | 3,265 | 4,412 |
| M5 Pro, 1792 x 1344 | 10,842 (3,072 tokens) | **3,117** (972 tokens) | 4,307 (972 tokens) |
| A5000, 896 x 896 (1,024 picture tokens) | **1,081** | 1,274 | 1,614 |
| A5000, 1792 x 1344 | 3,568 (3,072 tokens) | **1,283** (972 tokens) | 1,669 (972 tokens) |

A larger picture takes TensorSharp longer because it reads it finer: up to 4,096 tokens a picture, as the publisher's processor
does, where the other two stop at 1,024 by default. It shows on small print. A 1792 x 1344 page of 248 lines in 13-pixel type, 15
questions for the code and the price on one line (M5 Pro): TensorSharp answered 10 correctly, muse-inference and llama.cpp none.

## Quality

**The arithmetic.** The release was trained with INT4 weights in groups of 256 and INT8 activations. Perplexity over 5,888 tokens
of English, code and Chinese (23 windows of 512, the second half scored; `eng/TeacherForcedNll`, llama-perplexity's protocol):

| | M5 Pro | A5000 |
|---|---:|---:|
| TensorSharp, INT8 activations with one scale for each 256 values (what runs) | **8.758** | 8.764 |
| The same weights with ggml's Q4_K products, activations not rounded to one scale | 8.765 | 8.751 |
| INT8 activations with one scale a token, as trained and as muse-inference computes | 8.841 | - |
| llama.cpp | 8.715 | - |

One scale a token costs 0.9% (McNemar's test on the top-1 hits: p = 0.018); one for each group costs nothing measurable
(p = 0.89) and takes no more time, because the products are summed a group at a time anyway. llama.cpp scores the windows in one
batch and places the first token otherwise, so its value is a check on the implementation, not a ranking. Over a longer cache
(two windows of 6,144 tokens, M5 Pro) TensorSharp's attention kernel gives 7.513 and ggml-metal's 7.533.

**Tasks.** 49 tasks whose answers a script checks (`eng/validation/openai-task-eval.py`: 16 math, 8 logic, 7 programs run against
tests, 4 JSON, 5 tool calls, 5 format, 4 Chinese), greedy, reasoning effort low; 9 questions about pictures and 3 about a video
clip drawn for the purpose:

| | TensorSharp | muse-inference | llama.cpp |
|---|---:|---:|---:|
| M5 Pro: tasks | 49 / 49 | 48 / 49 | 49 / 49 |
| M5 Pro: pictures; video | 9 / 9; 3 / 3 | 9 / 9; refuses video | 9 / 9; not run |
| A5000: tasks | 49 / 49 | 49 / 49 | 49 / 49 |
| A5000: pictures; video | 9 / 9; 3 / 3 | 9 / 9; refuses video | 9 / 9; not run |

The tasks are few and easy: they show that each engine serves the model correctly, not how good the model is.

Three things that bent TensorSharp's answers were found by comparing prompts and settings with the other engines, and fixed:

- the 1.5 chat template was not recognized, and a generic one took its place;
- the system message lacked the current date, because the template engine answered that `strftime_now` is not defined (Muse-Spark
  lacked it too);
- the server sampled at temperature 0.8, top-p 0.9 and top-k 40 with a repetition penalty of 1.1 where the model's file asks for
  1.0, 0.95 and 64 with none. It now takes the file's values wherever neither the operator nor the request chose.

## What made the difference

TensorSharp ran this model at ggml's speed for Q4_K at first, about half of muse-inference's on the Mac. What closed the gap is in
the shared graph runtime and its executors; none of it is code for this model.

1. **INT8 x INT4 products on the matrix units.** A GGUF stores groups of 256 as Q4_K blocks whose eight sub-blocks repeat one scale.
   TensorSharp recognizes such files and multiplies with integer kernels of its own: Metal 4's tensor API on the M5, int8 tensor
   cores on CUDA. muse-inference's kernels showed that this pays. M5 Pro, 512-token prompt: 393 -> 780 tok/s.
2. **Weights packed in reading order.** A 16-token verify step is bound by how fast the weights arrive, and Q4_K rows lie 3.7 KB
   apart. Packed in tiles as the kernels read them, and 6% smaller, they stream at 265 GB/s instead of 216 on the M5 Pro: a verify
   step 87 -> 68 ms. On the A5000 a one-token step went from 25.6 to 22.6 ms.
3. **Query heads that share keys attend together.** In this model 16 query heads share a key and value head, and ggml-metal reads
   the cache once for each. TensorSharp's kernel reads it once for 64 queries: a verify step behind 20K tokens 97 -> 72 ms.
4. **The drafter.** It had fallen back to operator-by-operator execution on Metal because some of its tables are BF16. It runs on the
   graph now, with a top-k that does not sort all 202,048 logits: 47 -> 15 ms a block of 15 drafts.
5. **Smaller things on Metal:** shared command buffers, and the SwiGLU computed while its result is rounded to INT8.

## How it was measured

| | |
|---|---|
| Mac | M5 Pro, 20-core GPU, 48 GB, macOS 27.3, on power, nothing else running |
| GPU server | RTX A5000 24 GB (Ampere, driver 595.112.07), Xeon Gold 6342 with a quota of about 7.65 cores |
| TensorSharp | branch `feature/muse-glimmer-1.5`, ggml 1.3.0 (1b7fc2e96, unmodified), `ggml_metal` / `ggml_cuda` |
| muse-inference | 0.1.0rc7, its own ExecuTorch checkpoints (`metal-int4-text-vision`, `cuda-int4-text-vision`) |
| llama.cpp | 6a72ead81 (2026-12-20), the same GGUF files as TensorSharp, `-ub 2048 -b 2048 -np 4 --kv-unified -c 65536` |
| Drafts a block | TensorSharp 15; muse-inference its defaults (7 on the Mac, 15 on CUDA); llama.cpp 7 on the Mac and 15 on CUDA |

One client for every engine (`eng/validation/openai-engine-bench.py`) over the OpenAI chat API, greedy, reasoning effort low, 512
tokens a reply (256 without the drafter and behind long prompts), the median of three runs. Prompt speed is prompt tokens over the
time to the first token, with a nonce in front so that no cache answers it.

### Tests

The full test suite of the branch, one run a lane:

| Lane | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Mac, `ggml_cpu` | 15,910 | 0 | 1,598 |
| Mac, `ggml_metal` | 15,894 | 0 | 1,612 |
| A5000, `ggml_cuda` and direct CUDA | 17,589 | 0 | 1,218 |

The Metal and CUDA runs are of the final code. The CPU run came before two guards were added to the graph builder: one keeps an
INT4 product with two operands in place, the other concerns Metal alone. Skipped tests need a model file, a second GPU or another platform. Not validated: `ggml_vulkan` (neither machine has it), more
than one real GPU, GPUs other than the two, Windows, iOS.

### Limits

- Two machines. Nothing here says how the engines compare on Blackwell GPUs, for which the publisher has NVFP4 files, on older
  Macs, or on several GPUs.
- The drafters' speed depends on the prompts; other text gives other ratios.
- muse-inference's and, with a drafter, the other engines' greedy replies on CUDA vary from run to run.
- TensorSharp's tensor-parallel mode keeps ggml's Q4_K products for these weights and gains nothing from this work.
- Raw results are local validation evidence and not committed (`artifacts/glimmer15/`).
