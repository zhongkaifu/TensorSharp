# Direct CUDA NVFP4 routed-product diagnostic

This standalone probe builds a public `GraphProgram` with a GPU `MoeSelect` region and one `MulMatId` projection. Synthetic NVFP4 expert weights use Qwen4's geometry: 256 experts, 8 selected experts, input width 2048 and output width 512. The default row counts are 1024 and 4096. No model checkpoint is loaded.

It alternates the existing CPU route planner and the opt-in device route planner, using five warmup pairs followed by seven measured pairs. Every pair changes router logits, checks every output bit, and checks diagnostic counters to reject a silent fallback. Both arms use the same resident inputs, weights, output layout and host synchronization. Reflection reads internal diagnostic counters only; graph construction and execution use public APIs.

The timer covers graph dispatch, GPU router, route planning, gathering, activation quantization, one expert projection, row restoration and the final host wait. Weight/input uploads and output downloads for validation are outside the timer. Results are synchronized graph wall times, **not** CUDA-event kernel times, model TTFT, inference throughput or model-quality scores. CUDA graph capture is not used. Cold load, paging, KV cache, attention and the remaining model layers are outside this diagnostic.

The product's `TS_CUDA_NVFP4_DEVICE_PREFILL=1` switch normally covers eligible 32–4,096-row groups. A separate `TS_CUDA_NVFP4_DEVICE_PREFILL_SHORT=1` switch extends it to 2–31 rows only when the shared runtime identifies more rows than sequences and the existing activation policy permits the product. Both default to off; the short extension requires the main switch. Ordinary one-row-per-sequence decode and unknown sequence contexts keep their existing dispatch. Prefill tails and speculative verification windows can both satisfy the guards. The per-expert Q8/FP4 arithmetic and module v10 kernels are unchanged. This probe's 1,024/4,096-row measurements do not measure that short extension; use the dedicated short-row/capture tests and paired full-model requests to validate it. Whole-model validation in this round disables speculation; multi-token speculative verification has not been evaluated.

Build with the normal CUDA backend prerequisites and current TensorSharp CUDA images:

```sh
dotnet build eng/validation/CudaNvfp4PrefillProbe/CudaNvfp4PrefillProbe.csproj -c Release
```

Serialize execution with other jobs on the device:

```sh
python3 eng/validation/exclusive-resource.py --lock artifacts/gpu-compute.lock \
  --label cuda-nvfp4-prefill-probe -- \
  dotnet eng/validation/CudaNvfp4PrefillProbe/bin/Release/net10.0/CudaNvfp4PrefillProbe.dll \
  --rows 1024,4096 --warmup 5 --pairs 7 --device 0 \
  --output artifacts/cuda-nvfp4-prefill/results.json
```

Keep generated JSON/logs and hardware, source, DLL and CUDA image fingerprints under ignored `artifacts/` or `docs/validation/`. The probe requires a compatible SM120/SM121 FP4 tensor-core image. Unsupported devices and absent kernels are failures or unavailable scenarios, never passing measurements. The device route remains opt-in in the product.
