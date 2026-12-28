# Gemma 4

[← 返回模型索引](README_zh-cn.md) | [English](gemma4.md)

| 属性 | 值 |
|---|---|
| 提供方 | Google |
| GGUF 架构标识 | `gemma4` |
| 模型类 | 共享解码器运行时上的 [`Gemma4RuntimeModel`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.cs)（`StandardDecoderModel`；所有执行器上的计算图程序） |
| 视觉编码器 | [`Gemma4VisionTower`](../../TensorSharp.Models/Models/Gemma4/Gemma4VisionTower.cs)（SigLIP 风格 ViT，在所有后端上作为一个计算图程序运行） |
| 音频编码器 | [`Gemma4AudioEncoder`](../../TensorSharp.Models/Models/Gemma4/Gemma4AudioEncoder.cs)（USM 风格 chunked transformer） |
| 音频前端 | [`Gemma4AudioPreprocessor`](../../TensorSharp.Models/Models/Gemma4/Gemma4AudioPreprocessor.cs)（16 kHz 单声道 → 128 bin log-mel） |
| 图像处理器 | [`Gemma4ImageProcessor`](../../TensorSharp.Models/Models/Gemma4/Gemma4ImageProcessor.cs) |
| 示例模型 | gemma-4-E4B（8B 等效）、gemma-4-12B、gemma-4-31B、gemma-4-26B-A4B（MoE） |
| 模态 | 文本、图像、视频（帧栈）、音频 |
| 思维链模式 | 是（`<\|channel>thought ... <channel\|>`） |
| 工具调用 | 是（`<\|tool_call>call:name{...}<tool_call\|>`） |
| 批处理 / 分页前向 | 共享运行时的连续批处理：请求在各自槽位上以批处理步骤运行（prompt 分块与 decode 行同在一步），并带前缀缓存与检查点。见 §10。 |
| MTP 投机解码 | 可选 —— 通过 `--draft-model`（`TS_SPEC_DRAFT_MODEL`）加载独立的 `gemma4-assistant` EAGLE 风格草稿 GGUF；指定该文件本身就会启用投机（显式 `--no-spec` 可否决）。该标志在**两个宿主上都可用**：`TensorSharp.Cli` 与 `TensorSharp.Server` 共用同一个 [`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs)。详在所有计算图执行器上运行。见 §12。 |
| 输出解析器 | `Gemma4OutputParser` |

## 下载

已验证的 GGUF 下载指引：

| 模型 | HF 仓库 | 推荐文件 | mmproj（图像 / 视频 / 音频） | MTP 草稿 |
|---|---|---|---|---|
| gemma-4-E4B-it | [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) | `gemma-4-E4B-it-Q8_0.gguf`（8.031 GB；另有 `gemma-4-E4B-it-Q4_0.gguf`，4.588 GB） | `mmproj-gemma-4-E4B-it-Q8_0.gguf`（0.560 GB；同仓库；备选：[unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) 中的 `mmproj-F16.gguf`，0.990 GB） | 来自 [AtomicChat/gemma-4-E4B-it-assistant-GGUF](https://huggingface.co/AtomicChat/gemma-4-E4B-it-assistant-GGUF) 的 `gemma-4-E4B-it-assistant.Q8_0.gguf`（0.100 GB） |
| gemma-4-12B-it（QAT） | [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) | `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`（6.716 GB） | `mmproj-BF16.gguf`（0.175 GB；同仓库） | `mtp-gemma-4-12B-it.gguf`（0.254 GB；同仓库根目录；量化变体位于 `MTP/` 下） |
| gemma-4-26B-A4B-it（MoE，QAT） | [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`（14.249 GB） | `mmproj-BF16.gguf`（1.195 GB；同仓库） | `mtp-gemma-4-26B-A4B-it.gguf`（0.252 GB；同仓库），或来自 [AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF](https://huggingface.co/AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF) 的 `gemma-4-26B-A4B-it-assistant.Q8_0.gguf`（0.462 GB） |
| gemma-4-26B-A4B-it（MoE） | [ggml-org/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF) | `gemma-4-26B-A4B-it-Q4_K_M.gguf`（16.796 GB）或 `gemma-4-26B-A4B-it-Q8_0.gguf`（26.860 GB） | `mmproj-gemma-4-26B-A4B-it-Q8_0.gguf`（0.806 GB）/ `mmproj-gemma-4-26B-A4B-it-bf16.gguf`（1.195 GB） | 与 QAT 行相同的草稿 |
| gemma-4-31B-it | [ggml-org/gemma-4-31B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) | `gemma-4-31B-it-Q4_K_M.gguf`（18.687 GB）或 `gemma-4-31B-it-Q8_0.gguf`（32.636 GB） | `mmproj-gemma-4-31B-it-Q8_0.gguf`（0.810 GB）/ `mmproj-gemma-4-31B-it-bf16.gguf`（1.201 GB） | — |

Hugging Face 元数据将上述每一行标记为派生自对应的 Google Gemma 4 基础模型。
部分转换仓库的模型卡未声明许可证；可匿名下载不等于重新授权，
再分发前请同时阅读基础模型与转换仓库的条款。

MTP 草稿头以独立的 `gemma4-assistant` GGUF 发布，其 backbone 维度必须等于
目标模型的 hidden size —— 请始终按相同规格配对草稿与目标（E4B 草稿 ↔ E4B 目标、
12B ↔ 12B、26B-A4B ↔ 26B-A4B）。草稿不匹配会在服务端启动时快速失败（§12.2）。

命令行下载（每个文件一行；需要先 `pip install -U huggingface_hub`）：

```bash
python -m pip install -U huggingface_hub
hf download ggml-org/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q8_0.gguf --local-dir models
hf download ggml-org/gemma-4-E4B-it-GGUF mmproj-gemma-4-E4B-it-Q8_0.gguf --local-dir models
hf download unsloth/gemma-4-12B-it-qat-GGUF gemma-4-12B-it-qat-UD-Q4_K_XL.gguf --local-dir models
hf download unsloth/gemma-4-12B-it-qat-GGUF mtp-gemma-4-12B-it.gguf --local-dir models
```

### 已验证的 Gemma 4 E4B 原生 GGML 快速路径

这是 TensorSharp 的快速开始路径。已验证的是 E4B Q8_0
家族与执行路径：模型推荐使用公开的
[`ggml-org/gemma-4-E4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)
文件，完成正常原生构建后选择原生 GGML GPU 后端。这里不声称基准输入对应某个公开文件的
特定校验和。下面的可复制命令面向 Linux + NVIDIA；其他平台的后端选择见代码块之后。
全新机器请先按平台安装并验证完整的 [.NET 11 SDK](../../DEVELOPMENT_zh-cn.md#安装-net-11-sdk)；
仅安装 Runtime 无法执行构建命令。

```bash
python -m pip install -U huggingface_hub
hf download ggml-org/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q8_0.gguf --local-dir models
TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON dotnet build TensorSharp.slnx -c Release -p:TensorSharpSkipMlxNative=true
printf '%s\n' '用一句简短的话回答：TensorSharp 是什么？' > prompt.txt
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/gemma-4-E4B-it-Q8_0.gguf \
  --input prompt.txt --max-tokens 64 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/gemma-4-E4B-it-Q8_0.gguf \
  --backend ggml_cuda --max-tokens 128
```

Windows/Linux + NVIDIA 使用 `ggml_cuda`；Apple Silicon 使用 `ggml_metal`；
Windows/Linux 上带 Vulkan 驱动的 AMD、Intel 或 NVIDIA GPU 使用 `ggml_vulkan`。
纯文本请求不需要 `mmproj-gemma-4-E4B-it-Q8_0.gguf`；图像、视频或音频输入需要从
同一仓库下载它，并通过 `--mmproj` 传入。

每一步都以整前向计算图程序在后端执行器上运行（§7、§8）；同一宽度的 decode 步以前一步推进的方式重放。


多模态 CLI 单次推理（文本提示词通过 `--input` 从文件读取；只给 `--image` 而不给
`--input` 时会使用默认的描述图片提示词；CLI 采样默认为 greedy，
`--max-tokens` 默认为 100）：

```bash
dotnet run --project TensorSharp.Cli -c Release -- --model models/gemma-4-E4B-it-Q8_0.gguf \
  --mmproj models/mmproj-gemma-4-E4B-it-Q8_0.gguf \
  --image photo.png --max-tokens 512 --backend ggml_cuda
```

带 MTP 投机解码。`--draft-model` 由同一个
[`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs)
在**两个宿主上**解析，因此 `TensorSharp.Cli` 与 `TensorSharp.Server` 的拼写完全一致。
指定草稿 GGUF 本身就会启用投机 —— 不需要再写 `--spec`（显式 `--no-spec` 可否决）。
它必须出现在*加载*模型的那条
命令行上 —— 草稿 GGUF 在启动时挂到目标模型上，而无法激活的 `--draft-model` 会在启动时
立即失败，而不是静默地不做投机（§12.2）：

```bash
# 服务端
dotnet run --project TensorSharp.Server.Host -c Release -- --model models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  --backend ggml_cuda --draft-model models/mtp-gemma-4-12B-it.gguf

# CLI —— 投机在 --input、--input-jsonl、--multi-turn-jsonl 与 --interactive 下均会启用
dotnet run --project TensorSharp.Cli -c Release -- --model models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  --backend ggml_cuda --draft-model models/mtp-gemma-4-12B-it.gguf --input prompt.txt --max-tokens 512
```

然后打开 `http://localhost:5000` 使用聊天 UI。

## 1. 来源与目标

Gemma 4 是 TensorSharp 当前支持的功能最丰富的架构。它把 Google Gemma 系扩展到：

- **per-layer 异构性**：每一层可独立选择注意力模式（SWA / 全局）、head 维度、KV head 数，以及是否与某个早期「donor」层共享 KV。
- **Per-Layer Embedding（PLE）**：从 `per_layer_token_embd.weight` 取出的小型 side embedding 在每个 block 内混入 residual stream。
- **MoE 变体**（如 `gemma-4-26B-A4B`）：每个 block 同时跑一个密集 MLP 与一个稀疏 MoE 分支，分别经过各自的 post-norm 后求和。
- **真正的多模态**：图像、视频帧栈与音频共用同一 residual stream。

SWA mask 与 RoPE 表会跨层缓存，SWA 缓存为环形（内存与上下文长度无关），整套 transformer 在 decode 时可以一次 GGML 图调度完成。

## 2. 模型架构

```
                              tokens (int[])
                                   │
                              token_embd.weight × sqrt(hidden)
                                   │
                       [可选]  InjectVisionEmbeddings (图像 / 视频帧)
                       [可选]  InjectVisionEmbeddings (音频 embedding，同算子)
                                   │
                       [若 PLE] ComputePLE(tokens, hidden) ──► perLayerInputs
                                   │
              ┌────── × NumLayers ─────────────────────────────────────┐
              │ HeadDim, KVHeads, SWA/全局模式 per layer              │
              │  RMSNorm(attn_norm)                                    │
              │  QKV (融合，或 KV 共享层只走 Q)                         │
              │  per-head RMSNorm(Q,K) + 无权 RMSNorm(V)                │
              │  RoPE (NeoX local 或 global+比例/部分)                  │
              │  Attention（SWA 或全因果）                              │
              │  attn_output ─► RMSNorm(post_attn_norm) + 残差          │
              │                                                        │
              │  if MoE 层:                                            │
              │     RMSNorm(ffn_norm)  ─► GeGLU(密集 MLP) ─► PostNorm1  │
              │     RMSNorm(pre_ffw_norm_2) ─► MoE(route+experts)       │
              │                              ─► PostNorm2               │
              │     残差 += PostNorm(PostNorm1 + PostNorm2)             │
              │  else:                                                  │
              │     RMSNorm(ffn_norm) ─► GeGLU ─► RMSNorm(post_ffw)     │
              │     残差 += branch                                       │
              │                                                         │
              │  if PLE:                                                │
              │     残差 += proj(GELU(inp_gate(hidden)) * pleInput)     │
              │                                                         │
              │  hidden *= layer_output_scale[layer]                    │
              └─────────────────────────────────────────────────────────┘
                                   │
                              RMSNorm(output_norm)
                                   │
                              LM head (output.weight 或 tied)
                                   │
                              [可选] tanh-softcap
                                   │
                                   ▼
                                logits
```

## 3. 前向计算图

### 3.1 Per-layer（密集）

```
hidden ─► RMSNorm(attn_norm)
       ─► QKV matmul（融合权重）─► 拆为 Q [seq, qDim], K [seq, kvDim], V [seq, kvDim]
       ─► per-head RMSNorm(Q) * attn_q_norm.weight
       ─► per-head RMSNorm(K) * attn_k_norm.weight
       ─► 无权 RMSNorm(V)                              // V-norm: weight ≡ 1
       ─► RoPE(Q, K, freqs[layer])
            • local 层：标准 NeoX RoPE，全 headDim
            • global 层：NeoX RoPE 仅旋转前 _partialRotaryDims 维，使用 rope_freqs.weight 中的比例频率因子
       ─► Q ← Q * (1/sqrt(headDim))
       ─► append (K, V) 到 per-layer cache（SWA 走环形）
       ─► attention(Q, K_cache, V_cache,
                    window = slidingWindow if SWA else totalSeq)
       ─► attn_output matmul → o
       ─► RMSNorm(post_attn_norm)
       ─► residual = hidden + o
       ─► h2 = RMSNorm(ffn_norm) on residual
       ─► ffn_gate_up matmul → [gate ‖ up]
       ─► g = GELU(gate)
       ─► h3 = ffn_down × (g * up)
       ─► RMSNorm(post_ffw_norm)
       ─► residual += h3
       ─► (PLE 分支 — 见 § 4.4)
       ─► hidden = residual * layer_output_scale[layer]
```

### 3.2 Per-layer（MoE）

```
... 同上的 attention block ...

# 密集 MLP 分支
b1 = RMSNorm(ffn_norm) on residual
b1 = GeGLU(b1) using ffn_gate_up.weight + ffn_down.weight
b1 = RMSNorm(post_ffw_norm_1) on b1

# MoE 分支
b2 = RMSNorm(pre_ffw_norm_2) on residual
logits = ffn_gate_inp.weight × b2
logits = unweighted_RMSNorm(logits) * ffn_gate_inp.scale   # 学到的 scale
weights, idx = topK(softmax(logits), _numExpertsUsed)
b2 = weighted_sum_experts(SwiGLU on b2 using ffn_gate_up_exps[idx] +
                          ffn_down_exps[idx])
b2 = RMSNorm(post_ffw_norm_2) on b2

# 合并
combined = RMSNorm(post_ffw_norm)(b1 + b2)
residual += combined
```

### 3.3 Decode vs prefill

两者是同一计算图程序的不同宽度（§8）：prompt 分块注意已缓存的前缀与自身的行，decode 行在因果（或滑窗带状）掩码下注意填充后的
缓存窗口，多模态 soft token 按检查点对应的掩码注意（§4.9“图像行如何注意”）。

## 4. 组件细节

### 4.1 per-layer 异构性

- `_slidingWindowPattern[layer]` 来自 `gemma4.attention.sliding_window_pattern`。`IsLocalLayer(layer)` 返回该项。`true` ⇒ SWA，`false` ⇒ 全因果。
- `_localHeadDim` 来自 `gemma4.attention.key_length_swa`（默认 256），`_globalHeadDim` 来自 `gemma4.attention.key_length`（默认 512）。`HeadDimForLayer(layer)` 选择具体值。
- `_numGlobalKVHeads` 来自 `gemma4.attention.global_head_count_kv`。Local 层使用 `Config.NumKVHeads`。`KVHeadsForLayer(layer)` 解析 KV head 数。
- `DetectHeadDimsFromWeights()` 在 GGUF 元数据与实际 attention 权重形状不一致时把 head dim 重新对齐。

### 4.2 KV 共享

最后 `_sharedKVLayers` 层（来自 `gemma4.attention.shared_kv_layers`）复用其他层的 KV cache。`BuildKVDonorMap()` 生成 `_kvDonorMap[layer] → donorLayer`；共享层只投影 Q，跳过 K/V matmul 与 cache 写入。共享 cache 实现：

- `_kvCacheK[shared] = _kvCacheK[donor]`（别名）。
- 分块 prefill 时，donor 当前 chunk 内刚算出的 K/V 会暂存到 `_prefillSWAKV`，让 KV 共享的 SWA 层 attend 到完整 chunk 的 K/V，而不是滚动 cache 中的不完整窗口。

### 4.3 Per-Layer Embedding（PLE）

当 `gemma4.embedding_length_per_layer_input > 0`：

```
perLayerEmbeddings = lookup(per_layer_token_embd.weight, tokens)
perLayerEmbeddings = RMSNorm(per_layer_proj_norm.weight) on perLayerEmbeddings
perLayerEmbeddings = perLayerEmbeddings × per_layer_model_proj.weight^T

# 每层内：
ple = GELU(inp_gate.weight × hidden) * extract_layer_slice(perLayerInputs, l)
ple = proj.weight × ple
ple = RMSNorm(post_norm.weight) on ple
residual += ple
```

`ComputePLE()` 在每次 forward 中跑一次完整 PLE 流水线，输出 `[seqLen, NumLayers * pleDim]`，每层在内部 `Narrow` 自己那一片。

### 4.4 RoPE 变体

- **Local 层**：标准 NeoX RoPE，全 headDim，base `_ropeLocalBase`（来自 `gemma4.rope.freq_base_swa` 或 `gemma4.rope.local.freq_base`，默认 10000）。`ApplyNeoXRoPEDecode` / `ApplyNeoXRoPEPrefill` 实现，含向量化 cos/sin 表。
- **Global 层**：partial NeoX RoPE 只作用在 headDim 的前 `_partialRotaryDims` 维（其余直通）。频率向量为标准 NeoX schedule × 来自 `rope_freqs.weight` 的 per-frequency 因子。完整 cos/sin 查表跨全局层缓存到 `_neoXRopeCos` / `_neoXRopeSin`，每个 chunk 节省 ~35M 次 `MathF.Cos`/`MathF.Sin`。

### 4.5 V-norm

V 投影后，`ApplyUnweightedRMSNorm()` 用全 1 权重张量（`_onesForVNorm`）对每个 value 向量做 RMSNorm。这是 TensorSharp 矩阵中 Gemma 4 独有的特性。

### 4.6 MoE

`HasMoE(layer)` 在 `blk.{L}.ffn_gate_inp.weight` 存在时为 true。MoE 分支：

1. `RMSNorm(pre_ffw_norm_2)` on residual。
2. router matmul → 无权 RMSNorm → 乘学到的 scale `ffn_gate_inp.scale`。
3. softmax → TopK(`_numExpertsUsed`)。
4. 每个被选中的专家：SwiGLU(`ffn_gate_up_exps.{e}.weight`, `ffn_down_exps.{e}.weight`) + 加权累加。
5. `RMSNorm(post_ffw_norm_2)`。

密集分支与 MoE 分支求和后再过 `post_ffw_norm`。

### 4.7 per-layer 输出缩放

`_layerScalars[layer]` 来自 `blk.{L}.layer_output_scale.weight`（标量 `[1]`）。每层在返回到下一层前把 hidden 输出乘以这个 scalar。

### 4.8 Logit softcap

当 `gemma4.final_logit_softcapping > 0` 时走 `tanh(logits / cap) * cap`。

### 4.9 视觉管线（图像与视频帧）

`Gemma4VisionTower` 是 SigLIP 风格 ViT：2D 位置 embedding、门控 GELU-tanh MLP（`gelu_pytorch_tanh`，与视觉配置声明一致；早期构建用的是 QuickGELU），以及到 LM hidden 维的池化投影：先在视觉 hidden 维上做无权 RMSNorm（`embedding_pre_projection_norm`），再做线性投影。早期构建是在投影之后才做归一化；现在的顺序与上游 `Gemma4MultimodalEmbedder` 一致。

视觉塔是一个计算图程序，由后端的计算图执行器运行：GGML（cpu、metal、cuda、vulkan）、MLX、直连 CUDA 与托管 `cpu` 执行器。直连 CUDA 现在在设备上运行它；早期构建在那里把它移到 CPU 上。量化投影器的权重按 F32 保存（与逐算子视觉塔一致），因此没有执行器会把激活舍入到 8 位。Gemma 4 投影器的 QAT 激活截断是每个线性层前后的图截断。轴向 2-D 旋转位置编码是一次 VISION 模式的旋转：加载器把每个 q、k 头的中间两个四分之一（权重行与归一化权重）互换，注意力分数不变，列与行的配对正好落在该旋转处理的位置上。在 `ggml_cpu` 后端上，GELU 由 TensorSharp 的 F32 内核计算（ggml-cpu 的 GELU 查 F16 表）。

各后端的算术依据独立参考实现（每个视觉塔的 numpy 转写版；768x768 收据图，2,304 个 patch）选定，目标是在更短的时间内至少达到逐算子视觉塔的精度：

- `ggml_cuda` 以 F32 计算乘积（TensorSharp 的精确 F32 乘积；ggml-cuda 对 F32 权重按 TF32 相乘），注意力拆成 softmax 前后两次精确 F32 乘积（ggml-cuda 的 flash attention 会把 query 与概率舍入为 F16，72 宽头的内核还以 F16 累加）。
- 直连 CUDA 使用其 F32 视觉注意力内核（K、V 经共享内存流式读取），原先的通用注意力会把每个头的分数全部物化。
- M5 上的 MLX 会把 F32 乘积的操作数截断为 TF32。视觉塔把乘积权重存为最近的 TF32 值，并先把每个乘积的输入舍入到最近的 TF32 值，消除截断带来的向零偏差。
- `ggml_metal` 的 flash attention 保留 F16 的 key 与 value，与逐算子视觉塔的 Metal block 一致。
- EmbeddingGemma 2 在所有后端上都以 F32 乘积与 F32 注意力构建视觉塔。在 MLX 上这些运算走其 F32 SIMD 内核：量化权重每行多一个全零分组，浮点权重拆成三次 TF32 精确的 GEMM，注意力的头补零到 MLX F32 注意力支持的宽度。

| 视觉塔、后端（机器） | 逐算子视觉塔 | 计算图视觉塔 |
|---|---|---|
| E4B Q8_0，`ggml_cuda`（A40） | 209 ms，7.4e-4 | 119 ms，3.1e-6 |
| E4B Q8_0，`cuda`（A40） | 2,254 ms，1.5e-6 | 97 ms，3.9e-6 |
| 26B，`ggml_cuda`（A40） | 547 ms，1.9e-3 | 271 ms，6.7e-6 |
| 26B，`cuda`（A40） | 667 ms，5.1e-6 | 245 ms，1.0e-5 |
| E4B Q8_0，`ggml_metal`（M5 Pro） | 132 ms，9.2e-4 | 101 ms，1.1e-3 |
| E4B Q8_0，`mlx`（M5 Pro） | 546 ms，1.8e-3 | 102 ms，1.0e-3 |
| 26B，`ggml_metal`（M5 Pro） | 417 ms，3.0e-3 | 351 ms，3.1e-3 |
| 26B，`mlx`（M5 Pro） | 477 ms，2.2e-3 | 311 ms，1.9e-3 |
| 26B，`cpu`（M5 Pro） | 6,519 ms，8.8e-6 | 4,305 ms，9.9e-6 |
| 12B（`gemma4uv`），`ggml_cuda`（A40） | 400 ms，1.1e-4 | 8.7 ms，7.3e-7 |
| EmbeddingGemma 2，`ggml_cuda`（A40） | 109 ms，2.5e-4 | 105 ms，4.6e-6 |
| EmbeddingGemma 2，`cuda`（A40） | 105 ms，4.0e-6 | 91 ms，4.0e-6 |
| EmbeddingGemma 2，`mlx`（M5 Pro） | 199 ms，1.9e-4 | 200 ms，2.7e-6 |

每格为编码时间的中位数，以及与参考实现的相对 L2 距离。`ggml_cpu` 的时间与逐算子视觉塔相差不到 1%，与参考实现的距离相同（2e-6 到 8e-6）。在 Metal 上，计算图视觉塔的距离在逐算子视觉塔的 ±15% 之内浮动：两者都经过 ggml-metal 以 F16 中转的矩阵内核。在温度 0 下，Gemma 4 E4B 与 12B 在 `ggml_metal`、`mlx`、`ggml_cuda` 与 `cuda` 上的服务器回答不变，首 token 时间更短。

视觉塔可以从 mmproj GGUF 加载，也可以通过同一个 `--mmproj` 选项，从 HuggingFace `.safetensors` 分片加载——分片中的塔位于 `model.encoder.vision_tower.*`，投影器为 `model.encoder.embed_vision.embedding_projection.weight`（[`Gemma4VisionTower.Load.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4VisionTower.Load.cs)）。几何尺寸由张量形状推出；池化因子与 RMSNorm epsilon 取自分片旁 `config.json` 中宽度与该塔一致的 `vision_config`，否则使用 Gemma 4 默认值并打印一次警告。这条路径是为没有发布 mmproj 的检查点准备的（最初就是为 [DiffusionGemma](diffusiongemma_zh-cn.md) 编写的）。分片里没有音频塔，因此音频输入仍需要 mmproj GGUF。

视频帧按时间采样从 MP4 中提取（默认通过 OpenCV 每秒一帧，可用 `VIDEO_SAMPLE_FPS` 调整；`VIDEO_MAX_FRAMES` 可额外设置帧数上限），每帧独立编码，最终的 embedding 串联起来按顺序注入到连续的 `<|image>` 占位上。

静态图像的尺寸处理取决于投影器类型。`gemma4v`（SigLIP）视觉塔（例如 E4B 或 DiffusionGemma 的塔）采用参考实现 `Gemma4ImageProcessor` 的尺寸处理：把图像放大或缩小到 280 软 token 预算内、边长为 48 像素倍数（patch 16 × pooling 3）的最大画布，再用带抗锯齿的 bicubic 滤波拉伸填满，不加 letterbox 黑边。早期构建使用的是 llama.cpp smart resize 的 letterbox 移植版，会给图像补黑边；因此连同上面的激活函数与归一化修复，升级后这些视觉塔上的图像回答会发生变化。缩放后的像素与参考实现的 numpy 转写版做过比对（`Gemma4VisionOracleTests`，需要本地 fixture 目录，没有时跳过）。12B 使用的 `gemma4uv` 统一 embedder 是一条无 block 的路径（一个大 patch 卷积、若干 LayerNorm、学习的二维位置 embedding、一次 RMSNorm 与线性投影），而不是上面的 SigLIP 堆叠，它保留了经过验证的旧 letterbox 尺寸处理。视频帧使用固定的 70 软 token 预算，同样采用旧的尺寸处理。

#### 图像行如何注意

视觉塔输出的行替换 prompt 中的占位行。它们在语言模型里能读到哪些行，取决于检查点。发布方的实现（transformers
`modeling_gemma4.py` 的 `Gemma4Model.forward` 与 `create_masks_for_vision_model`）读取
`text_config.use_bidirectional_attention`：

| 检查点 | 发布的取值 | 参考实现的掩码 | TensorSharp |
|---|---|---|---|
| E2B、E4B | `null` | 所有层都是因果掩码，与文本相同 | 相同 |
| 12B、26B-A4B、31B | `"vision"` | 滑动窗口层：一行还能读到同一张图像中位于它之后的行（仍受窗口限制）；全局层：因果 | 同一个 prompt 步中的每个多模态行在所有层上互相可见；带多模态输入的 prompt 的各步落在固定的 512 行网格上（不是参考实现的掩码） |

在参考实现中，一张图像或一个视频帧是一个 block：起止标记之间的 soft token。不同 block 之间不会读到对方靠后的行，
音频行是因果的，prompt 之后生成的行也是因果的。GGUF 不携带这个键。已发布的配置中，取值为 `null` 的恰好是带
per-layer 输入嵌入的两个检查点（`hidden_size_per_layer_input` 为 256），其余三个为 `"vision"`，因此 TensorSharp 读取
`gemma4.embedding_length_per_layer_input`（llama.cpp 按投影器宽度区分同样的两个检查点）。加载时的日志行会写明所用的掩码：
`image rows attend causally` 或 `image rows attend every media row of their prompt step on every layer (a media prompt's
steps lie on a fixed grid of positions)`。

在对照参考实现做测量之前，E2B 与 E4B 使用的是表中第二行的掩码。测试集为 42 个由程序评分的图片、帧序列、音频和视频问题，
每个问题 3 个变体（共 126 个回答；M5 Pro，`ggml_metal`，贪心解码，`gemma-4-E4B-it-Q8_0.gguf` 及其 BF16 投影器，
llama.cpp b13665 使用同样的两个文件）：

| Gemma 4 E4B | 此前的掩码 | 因果掩码（参考实现） | llama.cpp b13665 |
|---|---|---|---|
| 全部 126 个回答 | 109 | 117 | 118 |
| 图表（15）、计数（6）、帧序列（9） | 12、1、3 | 15、5、5 | 15、5、6 |
| 图像请求的首 token 时间，114 次的中位数 | 0.254 s | 0.253 s | 0.243 s |

改为因果掩码后，每个静态图像问题的回答都与 llama.cpp 相同，包括答错的那些；仍然不同的一个帧序列回答，这里每帧是
256 个 soft token（参考处理器的尺寸），llama.cpp 是 121 个。用此前掩码的构建为 E2B 或 E4B 写下的前缀缓存不会被复用。

12B、26B-A4B 与 31B 保持原有掩码。参考实现的掩码已为它们实现并测试（DiffusionGemma 使用的就是这一种），并在同一批
问题（不含音频，共 120 个回答；QAT UD-Q4_K_XL 文件）上测量过：

| 掩码 | 12B | 26B-A4B |
|---|---|---|
| TensorSharp 的（所有多模态行、所有层） | 113 | 118 |
| 参考实现的（每张图像各自、滑动窗口层） | 116 | 112 |
| 因果 | 36 | 112 |
| llama.cpp b13665（参考实现的掩码） | 113 | 111 |

12B 的图像行必须能读到自己所在的图像：它的视觉塔只是一个嵌入层，其余处理由语言模型完成。在 26B-A4B 上，参考实现的
掩码给出与 llama.cpp 相同的回答，比 TensorSharp 少答对 6 个，其中 5 个是关于帧序列的问题。

在这些掩码下，哪些行互相可见是回答的一部分，因此它不能取决于服务器同时在做什么。它由 prompt 决定：prompt 位置上同一个 512 行窗口内的
多模态行互相可见。prefill 步不会在它们之间结束，前缀缓存也只在到窗口末尾为止多模态内容都相同的 prompt 之间共享一张图片的行
（见[带多模态输入的 prompt](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md#带多模态输入的-prompt分步不落在模型一起读取的行之间)）。
在此之前，与其他请求的 decode 步并行的 prompt 每步 prefill 256 个 token，落在哪里就在哪里切开，26B-A4B 因此在繁忙的服务器上
给出不同的回答。同样的 120 个问题，每种情形运行一次，分别为单独服务和另一个客户端的文本请求持续解码时（M5 Pro，
`ggml_metal`，贪心解码，关闭草稿器）：

| Gemma 4 26B-A4B | 分步可在任意位置结束 | 分步保持这些行在一起 |
|---|---|---|
| 单独服务答对 | 118 | 118 |
| 与解码请求并行时答对 | 113 | 118，120 个回答的文本都与单独服务时相同 |
| 并行时的首 token 时间，120 个的中位数 | 0.726 s | 0.746 s |
| 同上，超过 1,000 token 的 prompt，9 个的中位数 | 3.83 s | 3.70 s |
| 解码请求在整个运行中的速率 | 21.8 token/s | 21.5 token/s |
| 它的 token 间隔：中位数、第 99 百分位、最长 | 12.5、372、406 ms | 12.5、373、410 ms |

启用预设的草稿器时，与解码请求并行的 120 个回答仍然完全相同。E4B 的因果掩码没有这样的行：单独服务与并行解码请求时它都答对
126 个中的 117 个，回答完全相同。

### 4.10 音频管线

`Gemma4AudioPreprocessor` 解码 WAV / MP3 / OGG，重采样到 16 kHz 单声道，输出 128-bin log-mel（10 ms hop），并 pad 到编码器的 chunk size（12 帧 × 12 chunks）。

`Gemma4AudioEncoder` 是 chunked-attention USM 风格 transformer：

- 时间维 conv 子采样。
- per-chunk 因果 attention，past context 12 帧。
- attention logits 上 `logit_cap = 50`（与 LM logit softcap 思想一致）。
- residual 缩放因子 `0.5`。
- 最终线性投影到 LM hidden。

输出走与图像 embedding 相同的 `InjectVisionEmbeddings` 路径；从语言模型视角，audio 与 image token 是预计算 embedding 的可互换载体。

## 5. 参数与配置（GGUF 元数据）

| Key | 类型 | 含义 |
|---|---|---|
| `gemma4.attention.sliding_window_pattern` | bool[] | per-layer SWA 模式 |
| `gemma4.attention.sliding_window` | uint32 | SWA 窗口大小（默认 512） |
| `gemma4.attention.key_length` | uint32 | 全局 head dim（默认 512） |
| `gemma4.attention.key_length_swa` | uint32 | local head dim（默认 256） |
| `gemma4.attention.global_head_count_kv` | uint32 | 全局层 KV head 数 |
| `gemma4.attention.head_count_kv` | int32[] | per-layer KV head 数 |
| `gemma4.attention.shared_kv_layers` | uint32 | 末尾共享 KV 的层数 |
| `gemma4.rope.dimension_count` | uint32 | partial rotary 维数 |
| `gemma4.rope.partial_rotary_factor` | float32 | head dim 旋转比例 |
| `gemma4.rope.freq_base_swa` | float32 | local RoPE base |
| `gemma4.embedding_length_per_layer_input` | uint32 | PLE 维度（0 关闭） |
| `gemma4.expert_count` | uint32 | MoE 专家数（0 ⇒ 密集） |
| `gemma4.expert_used_count` | uint32 | TopK 路由专家数 |
| `gemma4.final_logit_softcapping` | float32 | LM head softcap |

## 6. 权重命名约定

```
token_embd.weight
output_norm.weight
output.weight                              # （可选，若 tied 到 token_embd）

blk.{L}.attn_norm.weight
blk.{L}.attn_qkv.weight                    # 融合 QKV（非共享层）
blk.{L}.attn_q.weight                      # 仅 Q（KV 共享层）
blk.{L}.attn_q_norm.weight
blk.{L}.attn_k_norm.weight
blk.{L}.attn_output.weight
blk.{L}.post_attention_norm.weight         # 或 attn_post_norm.weight
blk.{L}.ffn_norm.weight
blk.{L}.ffn_gate_up.weight                 # 融合 gate+up（ggml_cuda 上 Q8_0 与 Q4_K 的 gate 和 up 保持分开，见 §8）
blk.{L}.ffn_down.weight
blk.{L}.post_ffw_norm.weight               # 或 ffn_post_norm.weight
blk.{L}.layer_output_scale.weight          # 标量 [1]

# 仅 MoE：
blk.{L}.ffn_gate_inp.weight                # router
blk.{L}.ffn_gate_inp.scale                 # 学到的 router scale
blk.{L}.ffn_gate_up_exps.{E}.weight        # 融合的 expert gate+up
blk.{L}.ffn_down_exps.{E}.weight           # expert down
blk.{L}.pre_ffw_norm_2.weight              # MoE 输入 norm
blk.{L}.post_ffw_norm_1.weight             # 密集 MLP post-norm
blk.{L}.post_ffw_norm_2.weight             # MoE post-norm

# 仅 PLE：
per_layer_token_embd.weight
per_layer_model_proj.weight
per_layer_proj_norm.weight
blk.{L}.inp_gate.weight                    # PLE gate
blk.{L}.proj.weight                        # PLE 投影
blk.{L}.post_norm.weight                   # PLE post-norm

# 全局 RoPE：
rope_freqs.weight                          # 比例频率因子
```

## 7. 在共享解码器运行时上的实现

Gemma 4 运行在共享解码器运行时上：[`Gemma4RuntimeModel`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.cs) 派生自
[`Gemma4DecoderModel`](../../TensorSharp.Models/Models/Gemma4/Gemma4DecoderModel.cs)（它与 [DiffusionGemma](diffusiongemma_zh-cn.md) 共享的配方），是一个
[`StandardDecoderModel`](../../TensorSharp.Models/SharedDecoder/StandardDecoderModel.cs) 家族，因此槽位、统一步骤、连续批处理、前缀缓存、
检查点、放置策略与投机解码都由运行时提供，每一步都是由后端执行器（GGML、托管 CPU、直连 CUDA、MLX）运行的整前向计算图程序。
家族通过运行时的钩子提供模型配方：

| 部分 | 位置 | 内容 |
|---|---|---|
| 逐层注意力几何 | `Gemma4DecoderModel.cs`（`LayerKeyDim`、`LayerKvHeads`、`SlidingWindow`、`AttentionScale`） | 宽 256 的滑窗 head 与宽 512 的全局 head、逐层 KV head 数、缩放为 1 |
| KV 共享 | `KvSourceLayer`；运行时的 `EmitSharedKvAttention` | 最后 `shared_kv_layers` 层读取同一步中其来源层的操作数，只投影 query |
| Q/K/V | `Gemma4DecoderModel.Graph.cs`（`EmitAttentionProjections`、`EmitQueryKey`） | 带权重的 Q/K RMSNorm、无权重的 V norm；没有 `attn_v` 的全局层取 V = K |
| 旋转位置编码 | 带 `rope_freqs` 因子的 `RotarySpec`（带因子输入的 `GraphOp.RopeExt`） | 局部层 NeoX、基数 10 000；全局层在 512 维上按比例因子旋转 |
| 前馈 | `EmitFeedForward`、`EmitRoutedExperts` | GeGLU；MoE 层：稠密分支与基于融合 `ffn_gate_up_exps` 的路由 GeGLU 专家并列，带路由缩放与逐专家输出缩放 |
| Per-layer embedding | `EmitStreamInput` / `EmitPerLayerInputs` / `EmitBlockOutput` | `per_layer_token_embd` 的 token 行加上归一化的模型投影，在每层之后经门控加入残差流 |
| 多模态 | [`Gemma4RuntimeModel.Multimodal.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Multimodal.cs) | 编码器的 soft token 行在 `sqrt(n_embd)` 缩放之前替换占位行（缩放跳过它们），并按检查点对应的掩码注意（§4.9） |
| MTP 草稿头 | [`Gemma4RuntimeModel.Assistant.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Assistant.cs) | gemma4-assistant 草稿器（§12） |

Gemma 4 为运行时新增、所有家族可用的部分：逐层的 key/value 宽度与 KV head 数、KV 共享层、所有执行器上的旋转频率因子
（`Ops.RoPEExFactors`、CUDA kernel、带频率的 MLX `fast.rope`）、按检查点选择的多模态行掩码（因果、滑动窗口层上的逐图像 block，
或同一次前向的所有多模态行）、在流水线阶段之间随残差流传递的 stage carry、
对主干层缓存的只读注意力（`EmitCacheReadAttention`），以及逐 token 的家族草稿器（`FamilyTokenDrafter`）。

## 8. Prefill 与 decode

prompt 分块与 decode 行是同一个计算图程序的不同宽度。同一宽度的 decode 步以“前一步推进一个位置”的方式重放（位置、掩码、写入行
与 per-layer embedding 的 token id 原地刷新），在直连 CUDA 上以录制的 kernel 序列重放。滑窗层保留窗口加一个 prompt 步行数的环形缓存。
在直连 CUDA 上，decode 行的路由专家作为一个融合区域运行（`GraphFusion.GegluRoutedExperts`：融合 stack 的 MoE decode kernel，dp4a），
在 A40 上把 26B-A4B 的 decode 从 34 提高到 80 tok/s。

只读取各序列最后一行的 prompt 步，只在这些行上运行 E 系列的 KV 共享尾部层，与 llama.cpp 计算图从 `n_layer_kv_from_start` 起的做法相同（`StandardDecoderModel.PrunesKvSharedRows`）：E2B 35 层中的后 20 层、E4B 42 层中的后 18 层只读取更早层的缓存、不写入缓存，其余行在这些层上的计算没有任何读者。尾部之前，残差流、per-layer embedding 与位置都裁到最后一行，每个共享层读取其源层掩码的最后一行。在 M5 Pro（`ggml_metal`）上，E2B Q8_0 的 pp512 从 4,439 提高到 10,529 tok/s（llama.cpp 9,867），E4B IQ4_XS 从 2,231 提高到 3,662（llama.cpp 3,660），所有检查提示的贪心输出逐字节不变；3.3K token 提示的首 token 时间 E2B 771 -> 319 ms，E4B 1,449 -> 927 ms。decode 步、验证窗口、起草步以及读取每一行 logits 的步保留全部行。

prompt 最后一步之前的各步（环形缓存的 512 行步与调度器的分块）只为写入缓存而运行：计算在 KV 共享尾部层之前结束，不运行最后一层的前馈，也不运行输出头（`StandardDecoderModel.UnreadStreamFrom`）；在 `ggml_cuda` 与 `ggml_vulkan` 上这些步相互重叠：设备运行上一步时，主机完成下一步的 embedding、trace 与构图（`OverlapsPromptSteps`）。在 `ggml_cuda` 上，因果掩码在设备上生成；Q8_0 与 Q4_K 的 gate 和 up 保持为两个权重，由 ggml-cuda 用一个 kernel 完成两个乘积及其 GeGLU。E4B Q8_0 在 A40 上的 prompt tok/s（改动前 / 改动后 / llama.cpp b13665）：2K 7,982 / 9,641 / 6,993；8K 7,982 / 10,424 / 9,410；32K 7,203 / 9,923 / 8,799；128K 4,367 / 5,965 / 5,431。

单设备上，MoE 层对 dense 与路由两路输出分别做 norm 后相加，与 llama.cpp 计算图一致；张量并行的各 rank 仍保留 `[dense | routed]`，以便只做一次 all-reduce（此前单设备也先拼接，再把两半各复制出来）。26B-A4B `ggml_metal` 的 pp512 从 2,088 提高到 2,228 tok/s（llama.cpp 2,218），贪心输出不变。

在 GPU 支持 Metal 4 tensor API 的 Mac（M5 及更新）上，`ggml_metal` 用 TensorSharp 自己的 kernel 计算 26B-A4B 处理 prompt 时的一部分工作
（[设计文档](../design/unified-execution.md)）：路由专家及其路由器，以及使用 F16 缓存时 25 个滑动窗口层的注意力，合计占 512 个 token 的
一步 GPU 时间的 45%。其余部分和生成回答的步骤使用 ggml 的 kernel。
在 48 GB M5 Pro 上向服务器发送请求，使用 QAT `UD-Q4_K_XL` 文件（专家为 Q4_0）及其 MTP 草稿器，取中位数，2026 年 12 月 26 日：

| | `0e0c7deee` | 本版本 |
| --- | ---: | ---: |
| 0.5K / 2K / 8K token 的 prompt（tok/s） | 1,758 / 2,107 / 1,999 | 2,180 / 2,555 / 2,321 |
| 32K / 64K / 128K token 的 prompt（tok/s） | 1,462 / 1,048 / 590 | 1,606 / 1,132 / 626 |
| 解码：代码 / 散文 / 改写（tok/s） | 149 / 104 / 259 | 151 / 112 / 276 |
| 16 个请求同时：首 token 中位数（秒） / 总速度（tok/s） | 1.09 / 290 | 0.88 / 296 |
| 31 个智能体任务：完成数 / 每个任务用时的中位数（秒） | 30 / 4.09 | 31 / 4.13 |

`0e0c7deee` 已经包含 prompt 路由专家的 kernel（它让 0.5K 到 8K token 的 prompt 快 5–8%）。

在 MLX 上，属于 MLX 自有布局的路由专家（26B-A4B 的 QAT Q4_0、Q4_K、Q8_0 等）从每个 stack 的**一份**设备副本运行，由加载器代替各成员的副本创建：decode 行的 top K 及其权重留在设备上，专家以 gather 乘积运行（`MlxGraphExecutor.TryGegluRoutedExperts`，MLX 的 `gather_qmm`，激活为 F16，避免每次调用都把整个 stack 的 F16 scale 扩宽），prompt 的专家乘积则使用 stack 的切片。26B-A4B 的 decode 从 31.2 提高到 73.5 tok/s（`ggml_metal` 80.3），峰值 wired 内存不变（22 GB）。在 MLX 上 per-layer token 表保留为文件中的块，在主机上精确 gather（少用 2.3-2.8 GB MLX 内存）；主机块已释放的表从执行器的副本 gather（`MlxGraphExecutor.QuantizedRows`），此前第一步就会失败。

## 9. 内存与 KV cache

KV 共享层没有自己的缓存。运行时支持的所有缓存类型都可用，包括块量化类型（`q8_0`、`q4_0`；旧模型会拒绝它们并回退到 `f16`）：
E4B 在 `ggml_cuda` 上，`q8_0` 缓存在 96 个 teacher-forced 步中与 `f16` 参考的 cos 为 0.9999。路由专家可以留在主机内存
（`--n-cpu-moe` / `--cpu-moe`），所有后端都支持：GGML 的主机 MoE 段与张量执行器的专家宿主都在原生主机专家 kernel
（`TSGgml_HostExpertRowsAct`）中对融合 stack 运行 GeGLU；26B-A4B 在 `ggml_cuda` 上把 12 层专家放在主机时，与旧模型全设备运行
在 96 个 teacher-forced 步中有 95 步一致（另一步是 0.06 nat 的近似平局）。

## 10. 连续批处理、前缀缓存与检查点

请求在各自槽位上以批处理步骤运行（prompt 分块与 decode 行同在一步）；前缀缓存、保留会话、检查点及其导出 / 导入都由运行时提供
（见[分页注意力与连续批处理](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md)）。

## 11. 与旧模型的对照验证

运行时模型取代了旧的 `Gemma4Model`，后者连同其原生整模型计算图（`TSGgml_Gemma4ModelDecode`、`...Verify`、`...DecodeBatched`、
MoE 变体与 `TSGgml_Gemma4DraftStep`）一并删除。在一张 A40 上测得（ggml 为 d9fe7bff），旧模型与运行时由同一份源码构建：

| 检查 | 结果 |
|---|---|
| Teacher-forced argmax 一致性（E4B Q8_0、12B UD-Q4_K_XL、26B-A4B UD-Q4_K_XL；ggml_cuda、cuda、ggml_cpu、cpu） | 除近似平局外每一步都一致（不一致处旧模型的最大 margin 为 0.29 nat） |
| 验证窗口与普通步对比（E4B，窗口 4，含回滚） | ggml_cuda relL2 1.43e-2（旧模型 1.42e-2）；直连 CUDA 逐位一致（旧模型 1.3e-2） |
| 经 CLI 的图片（E4B、12B、26B；ggml_cuda 与 cuda）与语音（E4B） | 与旧模型给出相同的描述与相同的转写 |
| 服务端，5 个提示、3 个并发（ggml_cuda） | E4B 102 tok/s，旧模型 90；26B-A4B 74，旧模型 56 |
| Prefill（ggml_cuda，预热后） | 旧模型的 1.5-2.4 倍 |

两种模型的贪心输出会在某个 token 的前两个 logit 差距落在后端舍入误差之内时分叉；合成夹具上冻结的旧模型 logits
（`InferenceWeb.Tests/Fixtures/Gemma4/LegacySynthetic`）在 [`Gemma4RuntimeTests`](../../InferenceWeb.Tests/Gemma4RuntimeTests.cs) 中
约束运行时与旧模型的数学一致。此处未运行：Metal、Vulkan、MLX 与多 GPU（张量并行与流水线阶段在托管执行器上用模拟设备测试）。

## 12. MTP 投机解码（gemma4-assistant 草稿头）

Gemma 4 在两个宿主上都支持为单序列（无并发）请求做**多 token
预测（MTP）投机解码**。与 Qwen 3.6 把 NextN 块内嵌在主干 GGUF 不同，Gemma 4 的草稿头
作为一个**独立的小 `gemma4-assistant` GGUF** 发布，通过 `--draft-model`
（环境变量 `TS_SPEC_DRAFT_MODEL`）加载，
并由 [`SpeculativeDraftHeadLoader`](../../TensorSharp.Models/SpeculativeDraftHeadLoader.cs)
在启动时挂到目标模型上。源码：
[`Gemma4RuntimeModel.Assistant.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Assistant.cs)，
由共享的
[`SpeculativeExecution`](../../TensorSharp.Runtime/Speculative/SpeculativeExecution.cs)
起草 / 验证 / 回滚核心驱动 —— Gemma 4 对应可插拔 `--spec-type` 层中的 `draft-head` 算法，
`auto` 会依据 checkpoint 自动选中它。

### 12.1 EAGLE 风格递归草稿器

草稿头是 EAGLE 风格的递归草稿器（对应 llama.cpp 的 `gemma4-assistant.cpp` +
`speculative.cpp` draft-mtp）。每起草一个 token：

```
x      = target.tok_embd[token] * sqrt(n_embd_backbone)   // backbone 嵌入（例如 3840）
xh     = concat(x, h_prev)                                 // [2*backbone]
cur    = nextn.pre_projection @ xh                         // -> 草稿隐藏维（例如 1024）
for il in 0..n_nextn-1:                                    // 若干个 Gemma 风格解码块
    Q   = rope(q_norm(wq @ attn_norm(cur)))               // 草稿只计算 Q
    a   = attn(Q, target_KV)                               // 读取目标模型最后一个 local（N-2）
                                                          //   / global（N-1）层的 K/V
    cur = block_residuals(a, ffn, out_scale)
cur    = output_norm(cur)
logits = draft.tok_embd @ cur                             // 草稿自己的 LM 头
h_next = nextn.post_projection @ cur                      // -> backbone，串接下一个草稿步
```

草稿头**自身不保存任何 K/V**（没有 `wk`/`wv` 张量）：每个草稿层都查询目标模型已有的逐层
KV 缓存，并对每个起草 token 复用相同位置（递归只通过 `h` 流动）。因此在给定 `(token, h)`
时草稿器是无状态的，被拒时唯一的回滚就是注意力 KV 位置回退——无需递归状态快照（与 Qwen 3.6
的 GatedDeltaNet 主干形成对比）。

### 12.2 草稿 / 目标配对（快速失败）

草稿的输出 backbone 维度（`{arch}.embedding_length_out`）**必须等于目标的隐藏维度**——
12B 目标配 12B 草稿，而非 26B-A4B 草稿。当给了 `--draft-model` 但草稿无法激活（文件缺失、
隐藏维不匹配、或缺少必要的草稿张量）时，服务端会在启动时**立即失败**并给出修复提示
（[`SpeculationStartupValidation`](../../TensorSharp.Chat/Hosting/SpeculationStartupValidation.cs)），
而不是静默地不做投机继续运行。

### 12.3 运行时上的草稿器

assistant 是一个逐 token 的家族草稿器（[`Gemma4RuntimeModel.Assistant.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Assistant.cs)）：
每一步是活动槽位上的一个计算图程序，其各块经 KV 共享映射，以 `EmitCacheReadAttention` 在主干已提交长度处读取主干的 donor 缓存，
因此无需追赶，草稿可在任意位置恢复。它在所有计算图执行器上运行。`--tp` 下会拒绝该草稿头（它读取完整缓存，而张量并行按 KV head
切分缓存）；n-gram 投机仍然可用。A40 上的测量（贪心，128 token，3 个草稿）：

| 模型、后端 | 普通 tok/s | 使用草稿头 | 接受率 | 旧模型使用其草稿头 |
|---|---|---|---|---|
| E4B Q8_0，ggml_cuda | 86-89 | 1.0-2.2 倍 | 22-83 % | 0.9-1.8 倍 |
| E4B Q8_0，cuda | 69-74 | 1.0-2.1 倍 | 21-83 % | 0.9-1.8 倍 |
| 12B UD-Q4_K_XL，ggml_cuda | 65-72 | 1.5-2.3 倍 | 52-86 % | 0.7-1.4 倍 |
| 26B-A4B UD-Q4_K_XL，ggml_cuda | 114-141 | 0.9-1.4 倍 | 44-89 % | 0.6-0.9 倍 |

在 Apple silicon（M5 Pro；贪心，400 token 的散文与代码模块）上，草稿头的默认草稿窗口为 `ggml_metal` 3、MLX 5（`Gemma4RuntimeModel.SpecPreferredDraftWindow`）。投机器默认的 8 个草稿会产生 9 行验证，恰好超出 ggml-metal 少行乘积核（`mul_mv_ext`，2-8 行；IQ4_XS 没有）一行，每次验证花费 2.2-2.9 个普通步，草稿头反而变慢：

| 模型 | `ggml_metal` 3 个草稿（8） | MLX 5 个草稿（8） |
|---|---|---|
| E2B Q8_0 | 1.25 / 1.98 倍（0.91 / 1.72） | 0.92 / 1.59 倍（0.89 / 1.34） |
| E4B IQ4_XS | 1.14 / 1.83 倍（0.91 / 1.33） | 0.92 / 1.46 倍（0.92 / 1.15） |
| 12B UD-Q4_K_XL | 1.68 / 2.32 倍（1.01 / 2.02） | 1.57 / 2.70 倍（1.28 / 2.47） |
| 26B-A4B UD-Q4_K_XL | 1.25 / 1.64 倍（散文 0.90） | 0.93 / 1.26 倍（0.80 / 0.87） |

（散文 / 代码，相对普通贪心的解码速度；除近似平局外输出与普通贪心一致。）MLX 上 26B-A4B 的验证窗口以及并发请求的 decode 行在设备上路由专家（`MlxGraphExecutor.TryDeviceRoutedExperts`，最多 16 行）；此前每层都把路由读回主机（任何窗口都只有 0.85-0.92 倍，4 个并发请求合计 63 tok/s，而单个请求为 68，现在为 120）。

启用方式就是 `--draft-model` 文件本身；关闭（`--no-spec`）与调参（`--spec-draft` / `--spec-pmin`）使用共享标志，`TensorSharp.Cli`
与 `TensorSharp.Server` 都由同一个 [`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs) 解析；其他算法见
[投机解码](../../FEATURES_zh-cn.md#投机解码)（`--spec-type ngram` 完全不需要草稿 GGUF）。

### 12.4 贪心一致性

每个输出 token 都取自主干的某一行，因此投机不会改变 token 所依据的前缀，只会改变计算这一行的
kernel。用 `AgentTurnBench --spec-diagnostic --spec-diagnostic-teacher-force` 实测有两点后果：

* **已修复：** 在不带逐层嵌入的稠密检查点（实测 12B；31B 走同一路径）上、ggml 与 CPU 后端下，越过滑动窗口的
  一次**全部接受**的验证，过去会把被挤出的位置写回到已提交的行上，于是下一次验证偏差 30-47 个
  logit，12B 的输出流在十个 token 内就与普通贪心分叉。现在 `SpecOnVerifyAccepted` 只对执行器会
  重新前向的窗口恢复槽位；A40 上 12B 的 spec 与检查点克隆输出流重新与普通贪心一致，spec 提示上的
  n-gram 接受率从 57% 升到 89%。
* **容差：** K+1 行验证与单行 decode 是不同的 kernel。在 `ggml_cuda` 上两者的行在 E4B 上相差
  中位数 0.5 个 logit（其 BF16 逐层嵌入投影在 ggml-cuda 中依赖 batch 形状），在 12B/26B-QAT 上为
  1.7-2.2；Metal 上为 0.003（E4B）与 0.15（12B）；`ggml_cpu` 上为 0。若某个贪心 token 的前两名
  logit 之差落在这一误差之内，它就可能不同：E4B 的 512 个散文 token 中出现了 4-5 次，每次的差都小于 0.25。

细节与完整表格见：[What greedy parity delivers](../speculative_decoding.md#what-greedy-parity-delivers)。

## 13. 输出解析器与聊天模板

`Gemma4OutputParser` 处理两种结构化包装：

- **思维链** —— `<|channel>thought ... <channel|>` 的 chain-of-thought，再跟最终答案。
- **工具调用** —— `<|tool_call>call:function_name{...args...}<tool_call|>` 块，由 `OutputParser` 解出结构化的 tool call。参数使用 Gemma 自己的语法（裸键名，字符串用 `<|"|>` 包裹），而模型经常把看起来像标识符的字符串值直接裸写——`call:read_invoice{invoice_id:INV-472}`、`{path:src/main.py}`、`{ids:[INV-1, INV-2]}`。转换器会给每个不是 JSON 数字 / `true` / `false` / `null` 的裸值加引号（数组内也一样；数字保持数字）。参数仍无法解析的调用会以原文作为 content 返回，而不是一条空消息；多调用轮次中每个调用都带自己的 `index`，流式客户端可据此配对参数增量。

聊天模板在 GGUF 没带 Jinja2 模板时回退到内置 Gemma 4 模板。

### 关闭思考时的思维通道

关闭思考时，没有任何 Gemma 4 模板会在工具结果之后预置内容：E2B/E4B 的 canonical 模板以及 12B/26B/DiffusionGemma 模板都让 prompt 停在 `<tool_response|>`，由模型继续自己的轮次（较大模型的模板只在新的 `<|turn>model` 之后预置闭合的 `<|channel>thought\n<channel|>`）。渲染器保持这个 prompt。我们在 E4B（Metal，Q8_0，带 skills 前导）上实测过在工具结果之后强行预置闭合块，结果更糟：模型不加标记地写出推理，再次关闭通道后才回答，推理因此进入了 `content`。

E4B 在该边界上的行为（2026-09-16 验证活动，B10）改为在采样阶段处理，依据协议的 `ThinkingBudgetOpenToken` / `ThinkingBudgetEndToken` / `SuppressUnopenedThinkingEndAfter`：

- **关闭思考时模型自行打开的通道会被限长。** 预算从 `<|channel>` 开始计，在超过 `max_tokens` 四分之一（最多 64 token，两倍处强制关闭）后的第一个换行处以 `<channel|>` 关闭通道。解析器隐藏思考内容，随后是答案。此前 `agentic` 的最后一轮把 256 个 token 全部花在通道里，content 为空。我们也实测过恰好在 16 或 64 token（句子中间）关闭：模型会泄漏推理或把被截断的句子续写成工具调用；而在超过 16、32、48、64 token 后的第一个换行处关闭，每次都给出了正确答案。
- **工具结果之后，没有打开通道的 `<channel|>` 会被屏蔽。** E4B 先写出答案，关闭一个从未打开的通道，然后再写一遍答案；流式响应已经发出了第一份，客户端因此收到两份。屏蔽后模型在第一份答案后结束轮次。屏蔽需要 host logits，因此这类请求不走 device-argmax 路径。屏蔽只限于该边界：其他位置的孤立关闭标记仍由解析器用来分隔推理与答案。
- 开启思考时，同一预算从模型的 `<|channel>` 开始计（若 prompt 在工具结果后预置了 `<|channel>thought\n`，则从第一个 token 开始计），并恰好在 `TS_THINKING_BUDGET` 处关闭。此前 Gemma 4 没有声明训练过的结束 token，通用的硬停止在寻找 Gemma 从不输出的 `</think>`。`TS_THINKING_BUDGET=0` 同时关闭两个上限。

`response_format` 可以与 `"think": true` 同时使用：JSON 语法在思维通道内保持休眠，在 `<channel|>` 之后启用（`ThinkingGrammarActivationTrigger`）。关闭思考时语法从第一个 token 起生效，这同时排除了 `<|channel>`。

## 13a. 张量并行与整层流水线阶段

`--tp N` 运行每 rank 的计算图：Q/K/V 与 gate/up 按列并行，注意力输出与 down 按行并行；MoE 层的融合 `[gate | up]` 专家按两半切分
（每个 rank 的切片为 `[gate_r | up_r]`，在 GGML 上是它自己的专家 stack）；`[dense | routed]` 两部分在各自的 norm 之前用一次 all-reduce
合并。每一层的 KV head 数都必须能被 N 整除。`--layer-split N` 每个阶段运行一个计算图；per-layer embedding 随残差流在阶段之间传递，
阶段规划器不会在 KV 共享层与其来源层之间开始新的阶段。张量并行的流水线阶段（混合放置）是已声明的缺口：这个只走计算图的家族
目前还没有对应的计算图。

## 14. 待办

- 在 A40 上，直连 CUDA 的 E4B decode 在 512/128 时为 72-78 tok/s，旧模型为 77.5-79（12B：39-40.5 对 34；26B-A4B：80-85 对
  66-67）。decode-once kernel 在 Ampere 上每个输出行使用四个 warp（按 RTX 5090 的宽度为 69-72 tok/s）；其余差距来自 d256 decode
  注意力的分段 flash kernel 及其逐层的 mask cells（每个局部层比旧模型的 partition kernel 多约 5 us）。其他检查点与后端都快于旧模型。
- 新进程中 12B / 26B-A4B 在 `ggml_cuda` 上的第一次长 prefill 需要为其步骤形状编译计算图（以及惰性上传专家）；预热后的 prefill 是
  旧模型的 1.5-2.4 倍。
- 本次迁移没有在 Vulkan 与多 GPU 放置的真实硬件上运行。之后在 M5 Pro（48 GB，ggml `bb877c0c` / v1.1.1）上运行了 Apple silicon（`ggml_metal`、`mlx`）：E2B Q8_0、E4B IQ4_XS、12B UD-Q4_K_XL 与 26B-A4B UD-Q4_K_XL 在两个后端上都正确回答 6 个贪心提示（事实、算术、中文、代码、列表、2.5K 词的 needle），MLX 的输出与 Metal 相同；在第 8、9 节的修复之前，E2B 与 E4B 在 MLX 上第一步就失败。MTP 起草、图片与音频未在该机器上重跑。
