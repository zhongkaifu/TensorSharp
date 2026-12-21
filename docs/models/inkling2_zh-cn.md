# Inkling 2 Mini

[← 返回模型索引](README_zh-cn.md) | [English](inkling2.md)

Inkling 2 Mini 是循环执行部分层的混合专家模型。权重包含 24 层，其中第 6 至 17 层各运行三遍，每个 token 共经过 48 层计算。
Mini 的 GGUF 架构标识为 `inkling2_loop`，无循环版本为 `inkling2`。
[共享解码器](../../TensorSharp.Models/Models/Inkling2/Inkling2RuntimeModel.cs)支持连续批处理、思考、工具调用和从已保存的轮次末尾复用前缀。

## 运行本地模型

从 [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) 选择 Q8_0 或 IQ4_NL 文件，
将 `INKLING_MODEL` 设为文件的本地路径。输入静态图片时，另加 `--mmproj /path/to/mmproj-Inkling-2-Mini-BF16.gguf`，投影器来自同一仓库。

```bash
dotnet run --project TensorSharp.Server.Host -c Release -- \
  --backend ggml_cuda --model "$INKLING_MODEL"
```

- 可在单设备上使用 `ggml_cuda`、`ggml_metal`、`ggml_vulkan`、`ggml_cpu`、`mlx` 或 `cpu`。
  [加载器](../../TensorSharp.Models/Models/Inkling2/Inkling2Architecture.cs)不支持直接 `cuda`、多卡放置或专家卸载。
- 如需块级投机解码，可用 `--draft-model` 指定匹配的 DFlash2 或 DSpark GGUF。
  [DSpark 转换脚本](../../eng/inkling2/dspark_to_gguf.py)读取上游的 `mtp.safetensors`、目标模型权重和配置。

## 验证范围

[实现与验证记录](../design/inkling2-on-shared-runtime.md)（英文）包含 Q8_0 与 vLLM NVFP4 输出对比、投影结果与 llama.cpp 的对比，
以及 M5 Pro 和 A40 上的服务端检查。两种权重格式在部分 token 位置存在差异。候选概率接近时，批处理也可能改变贪心回复。
