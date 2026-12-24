# metal-kquant-bench

Kernel-level measurements of block-quantized (GGUF Q8_0 / Q4_K / Q5_K / Q6_K) products on `ggml_metal`, without a model:

| File | What it runs |
|---|---|
| `metal-kquant-bench.mm` | TensorSharp's routed-expert kernels (`TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal`) and the dense few-row probe kernels in `dense-rows.metal`: error against exact F64 products, whether a row's or a (row, route) pair's bits depend on the ones beside it (`check`), and weight bytes a second in GPU time (`time`) |
| `ggml-metal-rows.cpp` | ggml-metal's own kernels (`ggml_mul_mat`, `ggml_mul_mat_id`) on the same shapes, through the unchanged ggml in a built `libGgmlOps` |

Build and usage are in each file's header. `check` is a small job; `time` and `ggml-metal-rows` are timings: run them alone
on the machine. Outputs belong in the ignored `artifacts/` directory.

## What it showed (M5 Pro, 20-core GPU, ggml v1.3.0 `1b7fc2e968ac`, 2026-12-24, one run each, 400 MB of weights [2048, N])

Dense products, GB/s of weights read, by rows of activations:

| Kernel | Format | 1 | 2 | 4 | 8 | 9 | 16 |
|---|---|---|---|---|---|---|---|
| ggml-metal (wall time, includes about 0.1 ms a compute) | Q8_0 | 257 | 240 | 249 | 253 | 214 | 209 |
| | Q6_K | 260 | 244 | 234 | 234 | 131 | 130 |
| | Q4_K | 264 | 230 | 197 | 194 | 118 | 118 |
| | Q5_K | 265 | 189 | 186 | 183 | 119 | 115 |
| `dense-rows.metal` (a lane a weight row, an F32 chain a row; GPU time) | Q8_0 | 221-251 | 210-235 | 199-215 | 142-149 | | 77-87 |
| | Q6_K | 231-242 | 145-218 | 126-175 | 80-106 | | 49-63 |
| | Q4_K | 196-208 | 178-185 | 128-134 | 75-76 | | 39-41 |
| | Q5_K | 184-190 | 166-178 | 127-136 | 80-84 | | 45-46 |

(ranges: 1, 2, 4 and 8 simdgroups a tile.) ggml-metal's few-row kernels read a dense weight as fast or faster at every row
count, so TensorSharp lowers no dense product to kernels of its own. Two more probes, not kept in the tree:

- the same register kernel over weights repacked into 32-row tiles read 292-296 GB/s at 1 row and 286-289 at 4 (Q8_0):
  the row-major GGUF layout, not the kernel, costs the last 15-20%; using it means every consumer of a weight (one row,
  few rows, prompt width) reads tiles, or the weight is held twice;
- Metal 4 `matmul2d` runs on the GPU's neural accelerators only with half, bfloat or int8 operands (a float operand gets
  the simdgroup-matrix lane layout, the shader cores). With the activations split exactly into three half planes
  (`x 2^-e = hi + 2^-11 lo + 2^-22 lo2` a 32-column step) and int8 codes, a tile of 8 rows read Q8_0 at 253-258 GB/s
  and one of 16 rows at 200-212; Q4_K / Q5_K / Q6_K 124-149 and 94-115. Error against F64 2.1-3.3e-7 worst, 3.2-10e-8
  rms of the sums' mass, rows bit-identical across tile sizes. No gain over ggml-metal's kernels either.

## Routed experts: one read per distinct expert of a step (`TS_METAL_MOE_GROUPED`, off by default)

ggml-metal computes `ggml_mul_mat_id` of few rows with a mat-vec kernel per (row, route) pair, so an expert that several
rows of a verify window pick is read once for each of them. Measured on Qwen4-35B-A3B UD-Q4_K_XL (256 experts a layer, 8
routes a row; `TS_METAL_MOE_GROUPED_STATS=1`, one launch, 128 tokens a case, 600 to 10,900 expert products a cell), pairs
per distinct expert of a product:

| Rows of the step | code | prose | zh | edit | bst |
|---|---|---|---|---|---|
| 2 | 1.33 | 1.30 | 1.35 | 1.33 | 1.35 |
| 3 | 1.52 | 1.46 | 1.55 | 1.50 | 1.57 |
| 4 | 1.60 | 1.59 | 1.67 | 1.55 | 1.62 |
| 5 | 1.77 | 1.80 | 1.82 | 1.51 | 1.74 |
| 8 (fixed windows) | 2.03 | 2.13 | | | |

TensorSharp's two kernels read each distinct expert once (`tsg_kq.metal`; exactness in `MetalBlockQuantExpertsTests` and this
tool's `check`). By themselves (GPU time of one product of 34 distinct experts in 64 pairs, [2048, 512]): Q4_K 0.12 ms
(matrix kernel) and 0.13 ms (per-row kernel), Q6_K 0.14 and 0.20 ms, where ggml-metal's 2.8 ms a row of a verify step
comes to about 0.18 ms a product. In the model the step did not get faster (same build, `code` case, median of 71-86
verify steps, min-p90):

| Verify step | ggml-metal | matrix kernel | per-row kernel |
|---|---|---|---|
| 5 rows | 29.3 ms (29.1-29.8) | 32.1 (30.4-33.0) | 33.4 (31.4-36.9) |
| 8 rows | 37.8 ms (37.5-38.4) | 37.8 (34.6-39.1) | 40.0 (38.4-43.4) |
| preset, 2 / 3 / 4 / 5 rows | 21.1 / 24.1 / 27.2 / 29.5 | | 23.7 / 27.0 / 29.9 / 33.6 |

Decode with the preset, per-row kernel against ggml-metal: 71.4 against 76.8 tok/s (code), 54.3 / 60.0 (prose), 61.6 / 65.9
(zh), 92.2 / 101.5 (edit), 86.5 / 94.9 (bst); the 128-token texts are the same in four cases of five (the fifth takes
plain decoding's text). The loss is about 3 ms a step whatever the rows, while the kernels' own GPU time is lower, so it
is in how such a graph runs. A graph that holds nodes of TensorSharp's own (123 expert products a step here) goes through
the Metal stream (`tsg_metal_stream.mm`), which encodes the stretches of ggml's nodes between them on the calling thread,
where ggml-metal's own graph compute encodes on several: the suspected cause, not isolated yet. One thing is ruled out:
one shared compute encoder for all stretches and kernels (instead of some 250 a step) changed nothing (40.0 against
39.1 ms at 8 rows). Until that path is as cheap as ggml-metal's own, the kernels stay off; they are kept, with their tests, because the bytes they save are real: 43% of a 5-row window's expert bytes and
51% of an 8-row window's.
