# metal-prompt-bench

A layer of routed experts at prompt widths on TensorSharp's Metal kernels
([`tsg_prompt_experts.metal`](../../TensorSharp.GGML.Native/tsm/kernels/tsg_prompt_experts.metal), the node
`TSG_GRAPH_PROMPT_EXPERTS` of a graph on `ggml_metal`) against ggml-metal's ops for the same weights, rows and routes: the
gate and up products, SwiGLU, the down product, the route weights and the sum over a row's routes. No model is needed. The
source's header has the build line and the arguments.

```bash
artifacts/metal-prompt-bench time q4_K q6_K 2048 512 256 32,512,2048,4096     # a layer of Qwen4-35B-A3B UD-Q4_K_XL
artifacts/metal-prompt-bench time q4_0 q4_0 2816 704 128 512,2048,4096        # Gemma 4 26B-A4B QAT
artifacts/metal-prompt-bench check q5_K q6_K 2048 512 256 100,2048            # how far the results are from ggml-metal's
```

M5 Pro (20 GPU cores), ggml v1.4.0, 8 routes a row, GPU ms a layer (ggml-metal -> TensorSharp):

| Rows | Q4_K gate and up, Q6_K down, 256 experts 2048 -> 512 | Q5_K, Q5_K, the same shape | Q4_0, Q4_0, 128 experts 2816 -> 704 |
|---:|---:|---:|---:|
| 32 | 1.50 -> 1.01 (1.48x) | 1.77 -> 1.10 (1.60x) | 1.64 -> 1.28 (1.29x) |
| 128 | 2.69 -> 1.79 (1.51x) | 3.11 -> 1.97 (1.58x) | 2.33 -> 1.76 (1.33x) |
| 512 | 3.92 -> 2.34 (1.67x) | 4.38 -> 2.56 (1.71x) | 3.77 -> 2.62 (1.44x) |
| 2,048 | 9.76 -> 5.02 (1.94x) | 10.90 -> 5.20 (2.10x) | 12.09 -> 7.84 (1.54x) |
| 4,096 | 18.01 -> 9.01 (2.00x) | 20.16 -> 9.01 (2.24x) | 23.96 -> 15.04 (1.59x) |

`check` finds results 0.02% of their size from ggml-metal's for Q8_0, Q4_0, Q5_K and Q6_K: the routes' down products stay halves
until their weighted sum, 32 columns under a power of two, where ggml-metal's are floats. As floats they were the largest rows of a
step by far, and the sums took twice the time. With Q4_K weights the difference is 0.6%: ggml-metal divides the scale of a block's upper nibbles by 16 as a half, a subnormal for scales below 1e-3
(every block of Qwen4-35B-A3B's Q4_K experts, whose weights come out 0.30% off, rms), where the tiles round each weight once
(0.02%). `MetalPromptExpertTests` compares both with sums in F64: 0.050 to 0.058% off here, 0.047 to 0.053% there (0.2 to 0.7% with
Q4_K). It also runs the node with a dense shared expert in its passes, which this bench leaves out.

Halves end at 65,504 and lose bits below 6e-5, in ggml-metal's expert products as in the tiles: ggml-metal gives infinity, or zero,
for rows of about 100 (their products pass the limit), 1e5 or 1e-6. The tiles divide such rows and products by a power of two and
multiply back. Real rows stay far inside: over prompts of 0.5K and 8K tokens the largest value of a row was 21 in Qwen4-35B-A3B and
37 in Gemma 4 26B-A4B, and the largest value between two products 304 and 299.

Time the kernels alone on the machine and in chains. A launch of a few milliseconds runs below the clock the GPU reaches in a
model's step, which flatters the kernel that waits for memory less: launched one at a time the same layers measured 1.65 to
1.87 times ggml-metal's speed.

Two properties of the compiler cost the tiles a sixth of their time before they were known. A condition around `matmul2d`'s
`run` inside the loop over the inputs is flattened: a tile pays for both its fragments whether it has 16 entries or 32, so each size
has a loop of its own. And the walk over a block's eight groups of inputs has to stay a rolled loop: unrolled, a tile of two
fragments took twice as long.

Two properties of the memory cost them another 2 to 24%. The tiles of one expert have to run one after another, whatever their size:
an expert's weights are then read once for all of them, where one list of full tiles and another of short ones read them twice. And
memory moves a 128-byte line in one piece only where one load instruction asks for both of its 64-byte halves. The tiles' own loads,
16 bytes a lane of every eighth weight row, never do, so while the tiles wait for the memory (up to 32 entries an expert) each block
of weights is first read a word of each half line at a time.

What did not pay on this GPU, so that nobody tries it again without a reason: weights staged in threadgroup memory as
ggml-metal stages them (1.4 to 1.6 times the time of the tiles), tiles of 64 entries (the registers spill), several tiles of the
down product a simdgroup in turn (no gain), and the gated delta net's scan in blocks of rows on the shader cores (0.7 to 0.9
times ggml-metal's speed). Expert stacks repacked for these tiles, so that every load instruction reads one whole line, saved 5 to 13%
more of an expert layer's time, for a second copy of the experts (20 GB in Qwen4-35B-A3B) that the system cannot drop.
