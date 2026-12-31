# metal-step-bench

One dense product of a decoder step on TensorSharp's Metal kernels, by the number of simdgroups that share the inputs of a
threadgroup's columns: [`tsg_step_dense.metal`](../../TensorSharp.GGML.Native/tsm/kernels/tsg_step_dense.metal) for up to 16
rows of Q8_0, [`tsg_step_rows.metal`](../../TensorSharp.GGML.Native/tsm/kernels/tsg_step_rows.metal) for more rows and for the
other formats. More simdgroups keep more reads of the weights under way, and each adds to the sum at the end; how many are best
depends on the matrix, the rows and the GPU. `dense_simdgroups` and `rows_simdgroups` in
[`tsg_metal_step.mm`](../../TensorSharp.GGML.Native/tsg_metal_step.mm) hold the choice: run this on a new GPU before changing
either. No model is needed. The source's header has the build line and the arguments.

```bash
artifacts/metal-step-bench q8_0 2048 2816 1,8,16      # an output projection of a decode or verify step
artifacts/metal-step-bench q6_K 2048 248320 8         # Qwen4-35B-A3B's output head
artifacts/metal-step-bench q8_0 2048 2048 512,4096    # the same product in a prompt step
```

M5 Pro (20 GPU cores), GPU µs a product by simdgroups, medians of three runs; bold is what TensorSharp picks:

| Product | Rows | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8_0, 2,048 to 2,816 | 1 | 35.9 | 30.7 | 26.8 | 24.3 | **23.5** | 23.8 |
| | 8 | 35.6 | 30.6 | 26.7 | 24.7 | **23.7** | 24.4 |
| | 16 | 44.0 | 31.9 | 28.8 | 25.6 | **25.0** | 26.8 |
| Q6_K, 2,048 to 248,320 | 1 | 1,701 | 1,574 | **1,530** | | | |
| | 8 | 1,799 | 1,607 | **1,571** | | | |
| | 16 | 1,994 | 1,677 | **1,621** | | | |
| | 32 | 2,356 | 1,880 | **1,854** | | | |
| Q4_K, 3,072 to 9,216 | 16 | 83.1 | **73.7** | 82.3 | | | |
| | 32 | 91.2 | **81.0** | 96.6 | | | |
| | 64 | **139** | 145 | 146 | | | |
| Q6_K, 1,536 to 3,072 | 32 | 36.8 | **26.6** | 30.5 | | | |
| | 512 | 217 | **211** | 245 | | | |
| | 4,096 | **1,554** | 1,685 | 1,914 | | | |
| Q8_0, 2,048 to 2,048 | 64 | 37.5 | 28.8 | **26.9** | 31.1 | | |
| | 512 | 155 | **153** | 156 | 173 | | |
| | 4,096 | **1,124** | 1,184 | 1,238 | 1,351 | | |

A launch multiplies the same rows by one copy of the matrix after another, for about 30 ms, and the copies together are far
larger than the GPU's cache. Both matter: a single short launch runs below the clock the GPU reaches in a model's step, and a
matrix that stays in the cache makes the kernel that waits for memory look as fast as the one that does not.

The number it prints in brackets is the distance of the results from sums in F64 as a share of their size (root mean square): 1e-7 is the
precision of F32, 1e-3 to 1e-4 that of halves. Up to 16 rows of Q8_0 keep F32's, as each row is split in two halves; the
products of `tsg_step_rows.metal` round their inputs to one.
