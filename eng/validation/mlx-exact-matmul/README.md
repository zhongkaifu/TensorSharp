# Exact MLX FP32 matmul probe

Compare the scalar and tiled FP32 kernels using the same resident inputs. Requires Apple Silicon, the built MLX native libraries, and .NET 10. Run from the repository root, using the same resource lock as other local benchmarks:

```sh
mkdir -p docs/validation
python3 eng/validation/exclusive-resource.py --lock artifacts/mac-compute.lock --label mlx-exact-matmul \
  -- dotnet run --project eng/validation/mlx-exact-matmul -c Release \
  -p:TensorSharpSkipMlxNative=true -p:UseSharedCompilation=false \
  > docs/validation/mlx-exact-matmul.log 2>&1
```

Each matrix shape has two warm-up pairs and nine measured pairs, alternating the scalar (`TS_MLX_TILED_EXACT_MATMUL=0`) and tiled (`=1`) paths. Output is JSON with all timings and their medians, in milliseconds. A single output read forces evaluation and copies the result into host storage, so these are synchronized operation timings **including readback**, not isolated GPU kernel durations. The process does not download a model or change any quantization setting.

Correctness is checked separately by `MlxSparseQsaTests.ExactFloatMatmulKeepsItsFusedSumAcrossMatrixShapes`, which compares each kernel against sequential FP32 fused multiply-add, including partial tiles and repeated shapes. Model benchmarks must retain their own source, binary, weights and prompt fingerprints.
