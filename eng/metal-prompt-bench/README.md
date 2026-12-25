# metal-prompt-bench

A layer of routed experts at prompt widths on TensorSharp's Metal kernels
([`tsg_prompt_experts.metal`](../../TensorSharp.GGML.Native/tsm/kernels/tsg_prompt_experts.metal), the node
`TSG_GRAPH_PROMPT_EXPERTS` of a graph on `ggml_metal`) against ggml-metal's ops for the same weights, rows and routes: the
gate and up products, SwiGLU, the down product, the route weights and the sum over a row's routes. No model is needed. The
source's header has the build line and the arguments.

```bash
artifacts/metal-prompt-bench time q4_K q6_K 2048 512 256 32,512,2048,4096     # a layer of Qwen4-35B-A3B UD-Q4_K_XL
artifacts/metal-prompt-bench time q4_0 q4_0 2816 704 128 512,2048,4096        # Gemma 4 26B-A4B QAT
artifacts/metal-prompt-bench check q5_K q6_K 2048 512 256 100,2048            # how many results have ggml-metal's bits
```

M5 Pro (20 GPU cores), ggml v1.3.0, 8 routes a row, GPU ms a layer (ggml-metal -> TensorSharp):

| Rows | Q4_K gate and up, Q6_K down, 256 experts 2048 -> 512 | Q5_K, Q5_K, the same shape | Q4_0, Q4_0, 128 experts 2816 -> 704 |
|---:|---:|---:|---:|
| 32 | 1.48 -> 1.05 (1.40x) | 1.74 -> 1.13 (1.55x) | 1.51 -> 1.27 (1.19x) |
| 128 | 2.64 -> 1.91 (1.38x) | 3.05 -> 2.02 (1.51x) | 2.15 -> 1.86 (1.16x) |
| 512 | 3.87 -> 2.71 (1.43x) | 4.30 -> 2.85 (1.51x) | 3.70 -> 3.16 (1.17x) |
| 2,048 | 9.67 -> 5.83 (1.66x) | 10.78 -> 6.00 (1.80x) | 11.87 -> 8.57 (1.39x) |
| 4,096 | 17.81 -> 9.78 (1.82x) | 19.90 -> 9.97 (2.00x) | 22.98 -> 16.02 (1.43x) |

`check` finds ggml-metal's bits in every result for Q8_0, Q4_0, Q5_K and Q6_K. With Q4_K weights it finds a difference of
0.6% of the result: ggml-metal divides the scale of a block's upper nibbles by 16 as a half, a subnormal for scales below 1e-3
(every block of Qwen4-35B-A3B's Q4_K experts, whose weights come out 0.30% off, rms), where the tiles round each weight once
(0.02%). `MetalPromptExpertTests` compares both with sums in F64.

Halves end at 65,504 and lose bits below 6e-5, in ggml-metal's expert products as in the tiles: ggml-metal gives infinity, or zero,
for rows of about 100 (their products pass the limit), 1e5 or 1e-6. The tiles divide such rows and products by a power of two and
multiply back. Real rows stay far inside: over prompts of 0.5K and 8K tokens the largest value of a row was 21 in Qwen4-35B-A3B and
37 in Gemma 4 26B-A4B, and the largest value between two products 304 and 299.

Time the kernels alone on the machine and in chains. A launch of a few milliseconds runs below the clock the GPU reaches in a
model's step, which flatters the kernel that waits for memory less: launched one at a time the same layers measured 1.65 to
1.87 times ggml-metal's speed.

Two properties of the compiler cost the tiles a sixth of their time before they were known. A condition around `matmul2d`'s
`run` is flattened: a tile pays for both its fragments whether it has 16 entries or 32, so each size has its own pipeline. And
the walk over a block's eight groups of inputs has to stay a rolled loop: unrolled, a tile of two fragments took twice as long.

What did not pay on this GPU, so that nobody tries it again without a reason: weights staged in threadgroup memory as
ggml-metal stages them (1.4 to 1.6 times the time of the tiles), tiles of 64 entries (the registers spill), several tiles of the
down product a simdgroup in turn (no gain), and the gated delta net's scan in blocks of rows on the shader cores (0.7 to 0.9
times ggml-metal's speed).
