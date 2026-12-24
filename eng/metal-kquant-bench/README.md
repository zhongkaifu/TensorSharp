# metal-kquant-bench

Kernel-level measurements of block-quantized (GGUF K-quant) products on `ggml_metal`, without a model:

| File | What it runs |
|---|---|
| `expert-kernels.mm` | TensorSharp's routed-expert kernels (`TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal`) against ggml-metal's own `kernel_mul_mv_id_*`: whether every value has the same bits, and the GPU time of a product by rows of the step and pairs a distinct expert |
| `ggml-metal-rows.cpp` | ggml-metal's kernels (`ggml_mul_mat`, `ggml_mul_mat_id`) by themselves on the shapes of a decode step, through the unchanged ggml in a built `libGgmlOps` |

Build and usage are in each file's header. Both are timings: run them alone on the machine. Outputs belong in the ignored
`artifacts/` directory.

## Routed experts (M5 Pro, 20-core GPU, ggml v1.3.0 `1b7fc2e968ac`, 2026-12-24)

ggml-metal computes `ggml_mul_mat_id` of few rows with a mat-vec kernel a (row, route) pair. Two things cost it:

- over a Q5_K row of at most 512 columns (two blocks) half of its lanes find no block: its four block lanes step four blocks;
- an expert that several rows of the step pick is read and decoded again for each of them. On Qwen4-35B-A3B UD-Q4_K_XL (256
  experts a layer, 8 routes a row) a verify window's pairs pick 1.3 (2 rows), 1.5 (3), 1.6 (4), 1.8 (5) and 2.0 to 2.1 (8 rows)
  times as many experts as are distinct (`TS_METAL_MOE_GROUPED_STATS=1`).

TensorSharp's kernels put the idle lanes to work and decode an expert once for two pairs, with ggml-metal's operations in
ggml-metal's order, so every value keeps its bits. GPU time of a product of 256 experts, 8 routes a row, times faster than
ggml-metal's kernel:

| Rows (pairs a distinct expert) | 1 (1.0) | 2 (1.3) | 3 (1.5) | 4 (1.6) | 5 (1.8) | 8 (2.0) | 16 (1.6) | 16 (2.8) |
|---|---|---|---|---|---|---|---|---|
| Q5_K [512, 2048] (a down projection) | 2.1x | 2.0x | 2.2x | 2.2x | 2.3x | 2.3x | 2.3x | 2.4x |
| Q6_K [512, 2048] | 0.95x | 1.1x | 1.2x | 1.2x | 1.3x | 1.4x | 1.3x | 1.6x |
| Q5_K [2048, 512] (gate, up) | 0.95x | 0.95x | 1.0x | 1.1x | 1.1x | 1.15x | 1.1x | 1.2x |

The kernels take the shapes and row counts where that pays for a node of its own in the graph: Q5_K rows of at most 512
columns always, wider ones from 5 rows, Q6_K rows of at most 512 columns from 3 rows (`metal_kq_takes_experts`). In the model
(Qwen4-35B-A3B UD-Q4_K_XL, verify steps of a fixed width, one build with `TS_METAL_MOE_GROUPED=0` and without it, median ms):

| Rows of the step | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|
| ggml-metal's kernels | 20.9 | 23.7 | 26.7 | 28.7 | 36.9 |
| TensorSharp's | 20.4 | 22.9 | 25.1 | 26.8 | 33.7 |

What did not pay, on the same bench:

- three or more pairs a pass: with the activations of a pair in registers (32 values a lane) three pairs overflow a thread's
  128 registers and a product takes up to three times as long; read from memory a weight row at a time, two pairs are still
  the fastest;
- Q4_K [2048, 512]: 0.9x to 1.03x at every row count and in every variant (its two weight rows a simdgroup already share the
  activations, and the codes are cheap to decode);
- kernels that give a lane to a weight row, and simdgroup matrices over eight pairs (the first version of `tsg_kq.metal`,
  commit `487572888`): fewer bytes read, slower steps.

ggml-metal's order of operations is the Metal compiler's choice, not the source's. Two pairs side by side can make it choose
another order (Q6_K did); the kernel then states the order with `fma`. A new ggml, macOS or GPU should repeat "same bits" in
every line of `expert-kernels`, and `MetalBlockQuantExpertsTests` compares the products inside the runtime.

## Dense products

GB/s of weights read by ggml-metal's kernels, by rows of activations (`ggml-metal-rows.cpp`, 400 MB of weights [2048, N], wall
time, about 0.1 ms a compute included):

| Format | 1 | 2 | 4 | 8 | 9 | 16 |
|---|---|---|---|---|---|---|
| Q8_0 | 257 | 240 | 249 | 253 | 214 | 209 |
| Q6_K | 260 | 244 | 234 | 234 | 131 | 130 |
| Q4_K | 264 | 230 | 197 | 194 | 118 | 118 |
| Q5_K | 265 | 189 | 186 | 183 | 119 | 115 |

TensorSharp lowers no dense product to kernels of its own: a register kernel with a lane a weight row reached 200 to 250 GB/s
at one row and 75 to 150 at eight, and Metal 4's `matmul2d` on the neural accelerators, with the activations split exactly into
three half planes, 253 to 258 GB/s for Q8_0 at eight rows and 124 to 149 for the K-quants (commit `9b53aa27c` has the probes).
The same register kernel over weights repacked into tiles of 32 rows read 292 to 296 GB/s at one row: the row-major GGUF layout
costs the last 15 to 20%, but every consumer of a weight would have to read tiles, or the weight be held twice.
