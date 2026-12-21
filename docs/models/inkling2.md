# Inkling 2 Mini

[← Model index](README.md) | [中文](inkling2_zh-cn.md)

Inkling 2 Mini is a looped mixture of experts. It stores 24 layers and runs layers
6–17 three times, for 48 layer applications per token. TensorSharp recognizes
`inkling2_loop` for Mini and `inkling2` for the unlooped stack. The
[shared decoder](../../TensorSharp.Models/Models/Inkling2/Inkling2RuntimeModel.cs)
supports continuous batching, reasoning, tool calls and prefix reuse at saved turn boundaries.

## Run a local checkpoint

Choose a Q8_0 or IQ4_NL file from
[ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF).
Set `INKLING_MODEL` to its local path. For still images, add
`--mmproj /path/to/mmproj-Inkling-2-Mini-BF16.gguf` from the same repository.

```bash
dotnet run --project TensorSharp.Server.Host -c Release -- \
  --backend ggml_cuda --model "$INKLING_MODEL"
```

- Use one device with `ggml_cuda`, `ggml_metal`, `ggml_vulkan`, `ggml_cpu`, `mlx` or `cpu`.
  [The loader](../../TensorSharp.Models/Models/Inkling2/Inkling2Architecture.cs)
  excludes direct `cuda`, multi-GPU placement and expert offload.
- For optional block drafting, pass a matching DFlash2 or DSpark GGUF with
  `--draft-model`. The [DSpark converter](../../eng/inkling2/dspark_to_gguf.py)
  uses the publisher's `mtp.safetensors`, target weights and configuration.

## Recorded checks

The [implementation and validation report](../design/inkling2-on-shared-runtime.md)
covers Q8_0 against vLLM's NVFP4 outputs, projector rows against llama.cpp and
server checks on an M5 Pro and A40. The two weight formats differed at some
token positions. Batching can also change a greedy reply at a near tie.
