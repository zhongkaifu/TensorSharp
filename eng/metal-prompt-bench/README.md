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
| 32 | 1.36 -> 1.19 (1.14x) | 1.60 -> 1.20 (1.33x) | 1.50 -> 1.52 (0.99x) |
| 128 | 2.66 -> 2.35 (1.13x) | 3.09 -> 2.36 (1.31x) | 2.20 -> 2.23 (0.98x) |
| 512 | 3.86 -> 3.06 (1.26x) | 4.32 -> 3.09 (1.40x) | 3.71 -> 3.29 (1.13x) |
| 2,048 | 9.78 -> 6.78 (1.44x) | 10.94 -> 6.83 (1.60x) | 11.86 -> 9.68 (1.23x) |
| 4,096 | 17.84 -> 12.05 (1.48x) | 19.93 -> 12.19 (1.63x) | 22.91 -> 18.18 (1.26x) |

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

What did not pay on this GPU, so that nobody tries it again without a reason: weights staged in threadgroup memory as
ggml-metal stages them (1.4 to 1.6 times the time of the tiles), tiles of 64 entries (the registers spill), and the gated delta
net's scan in blocks of rows (0.7 to 0.9 times ggml-metal's speed).
