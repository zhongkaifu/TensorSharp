# Mistral 3

[← 返回模型索引](README_zh-cn.md) | [English](mistral3.md)

| 属性 | 值 |
|---|---|
| 提供方 | Mistral AI |
| GGUF 架构标识 | `mistral3`；以及 llama.cpp 尚无 `mistral3` 时转换的 Mistral Small 3.x 文件所用的 `llama`（见[标记为 llama 的文件](#标记为-llama-的文件)） |
| 模型类 | [`Mistral3Model`](../../TensorSharp.Models/Models/Mistral3/Mistral3Model.cs)（YaRN 旋转、视觉）建立在共享解码运行时 [`StandardDecoderModel`](../../TensorSharp.Models/SharedDecoder/StandardDecoderModel.cs) 之上（前向、`IBatchedPagedModel`、TP / 按层切分 / 混合） |
| 视觉编码器 | [`Mistral3VisionEncoder`](../../TensorSharp.Models/Models/Mistral3/Mistral3VisionEncoder.cs)（Pixtral） |
| 图像处理器 | [`Mistral3ImageProcessor`](../../TensorSharp.Models/Models/Mistral3/Mistral3ImageProcessor.cs) |
| 示例模型 | Mistral-Small-3.1-24B-Instruct、Ministral-3-14B-Instruct |
| 模态 | 文本、图像 |
| 思维链模式 | 否 |
| 工具调用 | 否 —— 渲染器不声明工具，也会丢弃 `role: "tool"` 消息，因此不提供代码工具和子智能体委派，skills 退回到内联指令 |
| 投机解码 | 否 —— Mistral 3 没有投机主干，因此 `--spec`（包括无权重的 n-gram 草稿器）只提供普通解码 |
| 批处理 / 分页前向 | **默认启用** —— `IBatchedPagedModel.ForwardBatch` 的参考实现。已在 Ministral-3-14B 上完成端到端验证；原生分页注意力内核在长上下文下比旧路径快约 21%。详见 §11。 |
| 输出解析器 | `PassthroughOutputParser` |

## 下载

已验证的 GGUF 下载指引（Pixtral `mmproj` 位于同一仓库）：

| 模型 | HF 仓库 | 推荐文件 | Pixtral mmproj |
|---|---|---|---|
| Mistral-Small-3.1-24B-Instruct-2503 | [bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF) | `mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf`（14.334 GB）或 `mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q8_0.gguf`（25.055 GB） | `mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf`（0.878 GB；同仓库） |

### 标记为 llama 的文件

上面的 bartowski 文件声明 `general.architecture = llama`，全部超参数都在 `llama.*`
下：它们是在 llama.cpp 拥有 `mistral3` 架构之前转换的。修复之前，这些文件在加载时
报 `Unsupported architecture: llama` 而失败。

`llama` **不是** `mistral3` 的别名，因为同一个标记也指 Llama 2/3、Mixtral 等模型，
用 Mistral 的计算图跑它们只会得到流畅的乱码。注册表改为把标记为 `llama` 的文件交给
`Mistral3Architecture.IsLlamaLabelledMistral3`
（`ModelArchitectureDescriptor.RecognizeRelabelledFile`）判断，只有下列条件全部成立时
才接受：

| 检查 | 拒绝的对象 |
|---|---|
| `tokenizer.ggml.pre = tekken` | SentencePiece 的 Mistral 7B / Mixtral、Llama 3 BPE |
| 词表含 `[INST]`、`[/INST]`、`[SYSTEM_PROMPT]`、`[/SYSTEM_PROMPT]`（渲染器会输出它们） | 缺少这些控制 token 的 Tekken 词表 |
| 没有 `llama.expert_count`，没有 `blk.0.ffn_gate_inp.weight` | MoE 文件 |
| 没有 `rope_freqs.weight`，且 `llama.rope.scaling.type` 缺省、为 `none` 或 `yarn` | 本模型不实现的 Llama 3.1 式频率缩放 |
| 没有 `attn_q_norm` / `attn_k_norm`；稠密注意力与 SwiGLU 张量齐全 | 其他块结构的系列 |

被接受的文件以 `Mistral3Model` 加载。`Config.Architecture` 仍为 `mistral3`，因此对话
渲染器、输出解析器和能力表都选择 Mistral 3；超参数与上下文长度则按文件实际使用的
`llama.*` 前缀读取（`ModelBase.MetadataArchitecture`）。启动时打印
`GGUF labelled 'llama' is served as mistral3`。未通过检查的 `llama` 文件仍被拒绝，
且错误信息会说明 `mistral3` 接受什么样的文件。

配套投影器文件名 `mmproj-mistralai_Mistral-Small-3.1-...-f16.gguf` 匹配自动发现规则
`*mmproj*istral*.gguf`，因此 CLI 无需 `--mmproj` 即可在模型旁找到它；服务端仍通过
`--mmproj` 传入。

### llama.cpp 投影器文件

bartowski 的 `mmproj-...-f16.gguf` 是 llama.cpp 的 `clip` 文件（`clip.projector_type
= pixtral`）。编码器原本按 Ollama 的投影器编写，在这个文件上，每个图像请求起初都报
HTTP 500（`KeyNotFoundException: 'v.patch_conv.weight'`）。修掉这一点之后模型仍然“看
不见”：写着 `4821` 的红色卡片被读成蓝色的 `2975`。用真实投影器和图像，把编码器与
Hugging Face Pixtral 视觉塔及 `Mistral3PatchMerger` 的转写实现逐一对比，找出了全部差异：

| 差异 | 修复 |
|---|---|
| 张量名：`v.patch_embd`、`v.pre_ln`、`v.blk.N.ln1`/`ln2`/`attn_out`、`mm.input_norm`、`mm.patch_merger`、`mm.1`、`mm.2` | 加载时改名（`Mistral3VisionEncoder.CanonicalTensorName`）；Ollama 命名照常加载 |
| llama.cpp 转换器把视觉 Q/K 的行重排为交错 RoPE 对（`LlamaModel.permute`） | llama.cpp 文件的 Q/K 行还原为 Hugging Face 的 rotate-half 布局（`UnpermuteInterleavedRows`） |
| 视觉 MLP 写死为 SiLU。Mistral Small 3.1 的视觉塔用 GELU 门控（`hidden_act = "gelu"`，存为 `clip.use_gelu`） | 激活函数取自 `clip.use_gelu` / `clip.use_silu`。两者都没有的文件用 GELU，这也是 `PixtralVisionConfig` 的默认值 |
| 2D RoPE 表按频率优先写入、按 patch 优先读取，每个 patch 拿到的是别的 patch 的角度 | 按 patch 优先构建（`BuildVisionRopeAngles`） |
| patch merger 按 patch 逐个收集每个 2x2 窗口。`torch.nn.functional.unfold` 是通道优先 | 改为通道优先（`MergePatches`） |
| Mistral 3 渲染器（总是使用自己的模板）跳过了媒体占位符处理。提示词里没有 `[IMG]`，编码好的图像被丢弃 | `RenderMistral3` 在文本前为每张图像输出一个 `[IMG]` |
| 注入器把 `rows x cols` 个 patch 嵌入连续拷贝到一段 token 区间上，而这段 token 在每行之后都有一个 `[IMG_BREAK]`。越往后的行，错位越多，逐行滑到标记 token 上 | 嵌入按 token 的排布构建：每行 patch 之后接 `[IMG_BREAK]` 的 token 嵌入，最后一行之后接 `[IMG_END]`（`LayOutMistral3ImageRows`），与 llama.cpp 一致 |

修复后，一张 640x480 图像的 391 个合并嵌入与参考实现的逐 token 余弦最小为 0.99999
（托管 CPU 路径）。把 SiLU、旧的合并顺序或重排的 Q/K 中任意一项单独改回去，逐 token
余弦均值分别降到 0.69、0.08、0.37。缺少编码器所需张量，或带有编码器不会应用的线性
bias 的投影器，现在在加载时就被拒绝，错误信息会列出两种可接受的布局。此前编码器会
静默跳过缺失的 norm，并在第一张图像时因缺失的 linear 崩溃。

在发布媒体夹具上（`validate_deepseek41_media.py --scenarios image_ocr,multi_image,image_follow_up
--concurrency 1,4`，Q4_K_M + f16 mmproj，`ggml_cuda`），TensorSharp 的 `image_ocr`
5/5、`image_follow_up` 5/5 通过，`multi_image` 0/5 失败：在双图 prompt 上两个编码都少读
最后一位（`482`、`936`）。同样文件上 llama.cpp 的 `llama-server` 得分为 `image_ocr` 2/5、
`image_follow_up` 3/5、`multi_image` 2/5；它失败的那几次给出同样的三位答案
（`["482", "936"]`），单图时还会把 `4821` 读成 `0482`。双图少读一位是这个检查点本身的
读法，不是注入错误：TensorSharp 的日志显示第二张图紧接在第一张图的 `[IMG_END]` 之后。

只有 llama.cpp 投影器与参考实现做过对比；手头没有 Ollama 布局的投影器，它按同样的规则加载：
不还原 Q/K 行，除非声明 `clip.use_silu`，否则用 GELU。

转换仓库将 [mistralai/Mistral-Small-3.1-24B-Instruct-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)
标记为官方上游；两个模型卡都声明 Apache-2.0。

命令行下载（每个文件一行；需要先 `pip install -U huggingface_hub`）：

```bash
python -m pip install -U huggingface_hub
hf download bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf --local-dir models
hf download bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf --local-dir models
```

CLI 单次推理带图像（Pixtral 视觉需要投影器；CLI 会自动找到模型旁的
`*mmproj*istral*.gguf`，否则请传 `--mmproj`；只给 `--image` 而不给
`--input` 时会使用默认的描述图片提示词；CLI 采样默认为 greedy，
`--max-tokens` 默认为 100）：

```bash
dotnet run --project TensorSharp.Cli -c Release -- --model models/mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf \
  --mmproj models/mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf \
  --image photo.png --max-tokens 512 --backend ggml_cuda
```

服务端（聊天 Web UI 以及 OpenAI/Ollama 兼容 API，位于 `http://localhost:5000`）：

```bash
dotnet run --project TensorSharp.Server.Host -c Release -- --model models/mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf \
  --mmproj models/mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf \
  --backend ggml_cuda --max-tokens 4096
```

## 1. 来源与目标

Mistral 3 是 Mistral 第三代 LLaMA 风格密集 transformer，带两个显著扩展：

- **YaRN 校正 RoPE** —— 在原 RoPE 调度与外推调度之间做 per-frequency 部分插值。能让模型在远超原始训练上下文的长度上仍然干净 attend。
- **位置相关 Q 缩放** —— 一旦位置超过原始上下文长度，Q 乘以 `1 + β · log(1 + ⌊pos / origCtx⌋)`，让 attention 幅度在长上下文上保持良态。
- **Pixtral 视觉编码器** 用于图像输入。

其余架构是标准 LLaMA / Mistral 配方：GQA、无 QK-norm、SwiGLU FFN、RMSNorm、GPT-J 风格 RoPE 配对、可选 tied LM head。

## 2. 模型架构

```
                    tokens (int[])
                          │
                    token_embd.weight
                          │
        [可选]  InjectVisionEmbeddings (image tokens)
                          │
        ┌──── × NumLayers ──────────────────────────────┐
        │  RMSNorm(attn_norm)                            │
        │  Q, K, V 投影（或融合 QKV）                    │
        │  RoPE_GPT-J(Q, K), ggml YaRN (rope_yarn)       │
        │  Q ← Q * (1 + β · log(1 + ⌊pos / origCtx⌋))    │
        │  attention(Q, KCache, VCache) (全因果)         │
        │  attn_output ─► residual                        │
        │  RMSNorm(ffn_norm)                              │
        │  ffn_gate_up ─► [gate ‖ up]                    │
        │  SwiGLU: SiLU(gate) * up                        │
        │  ffn_down ─► residual                           │
        └────────────────────────────────────────────────┘
                          │
                    RMSNorm(output_norm)
                          │
                    LM head (output.weight 或 tied)
                          │
                          ▼
                       logits
```

## 3. 前向计算图

每层 L：

```
hidden ─► RMSNorm(attn_norm.weight, eps)
       ─► QKV (加载时融合则用 attn_qkv.weight，
                否则三次独立的 attn_q/k/v matmul)
       ─► RoPE_GPT-J(Q, K, ropeFreqs[]) at positions startPos..startPos+seqLen-1
            • GPT-J 风格: 配对相邻元素 (x[2i], x[2i+1])
            • ropeType == "yarn" 时频率经 YaRN 校正
       ─► [if _ropeOrigCtx > 0]:
            scale = 1 + _ropeScalingBeta * log(1 + floor(pos / _ropeOrigCtx))
            Q ← Q * scale
       ─► Q ← Q * (1/sqrt(headDim))
       ─► append (K, V) 到 KV cache
       ─► attention(Q, KCache, VCache)        # 标准因果 GQA
       ─► attn_output.weight matmul → o
       ─► hidden = hidden + o
       ─► h2 = RMSNorm(ffn_norm.weight, eps) on hidden
       ─► ffn_gate_up.weight matmul → [gate ‖ up]
       ─► g = SiLU(gate)
       ─► h3 = ffn_down.weight × (g * up)
       ─► hidden = hidden + h3
```

所有层完成后：

```
hidden ─► narrow(seq_len-1) if prefill
       ─► RMSNorm(output_norm.weight, eps)
       ─► matmul against output.weight (tied 时为 token_embd.weight)
       ─► 拷贝到 float[VocabSize]
```

## 4. 组件细节

### 4.1 Attention

- **GQA**，`Config.NumKVHeads < Config.NumHeads`。支持独立的 `key_length` 与 `value_length`（`_attnKeyLen`、`_attnValLen`），未设置时缺省为 `Config.HeadDim`。
- **可选融合 QKV**。`FuseQKVWeights()` 在 GGUF 分散存放 Q / K / V 时构建 `attn_qkv.weight`。Decode 用 `_layerQkvFused[l]` per-layer 选择融合 matmul 还是三次独立 matmul。
- **没有 QK-norm** —— Mistral 3 跳过 Q、K 的 per-head RMSNorm。

### 4.2 RoPE —— GPT-J 风格 + YaRN

- **配对**：相邻元素 `(x[2i], x[2i+1])` 一起旋转（GPT-J 约定），与 NeoX 的 `(x[i], x[i + halfDim])` 配对相反。
- **YaRN**：`mistral3.rope.scaling.type == "yarn"` 时，旋转就是 ggml 的 `rope_yarn`（`ggml_rope_ext`，使用检查点的外推因子、`yarn_beta_fast` / `yarn_beta_slow` 与原始上下文）：每个旋转对 `theta = interp * (1 - ramp) + extrap * ramp`，ramp 在两个校正维之间按对序号线性变化。
- **注意力因子**（llama.cpp 的 `yarn_attn_factor`）：只要开启 YaRN，ggml 就会把 cos/sin 乘以 `1 + 0.1 ln(factor)`，因此运行时传入 `mscale(factor, m) / mscale(factor, m_all) / (1 + 0.1 ln(factor))`，其中 `m_all` 取 `rope.scaling.yarn_log_multiplier`（或 `mscale_all_dim`），`m` 取 `rope.scaling.mscale`（缺省 1）。Ministral 3 的 `yarn_log_multiplier = 1`，所以旋转保持单位幅度。
- **所有路径同一个旋转**：prompt、解码 token 与批处理计算同一个函数（`StandardDecoderModel.RotarySpec`）；单序列的解码 token 在 GGML 后端与托管 CPU 上于主机端旋转（那里一次设备调度比这点运算更贵），其余后端走 `Ops.RoPEEx`。

  2026-11-10 之前，prompt 路径保留了 `1 + 0.1 ln(16)` 因子（q、k 被放大 1.28 倍），而解码用不带该因子的 Llama-3.1 式波长平滑，prompt 的 key 与解码的 query 不一致。Ministral-3-3B Q4_K_M 在本仓库文档的四个 512 token 块上的 teacher-forced 困惑度：修复前 49.20，修复后 42.91；llama.cpp `llama-perplexity` 在相同块上为 42.37。

- **位置相关 Q 缩放**：`_ropeOrigCtx > 0` 时，
  ```
  q *= 1 + _ropeScalingBeta * log(1 + floor(pos / _ropeOrigCtx))
  ```
  让 attention 幅度在超过原始上下文长度后仍然良态。

### 4.3 FFN —— SwiGLU

`ffn_gate_up.weight` 拼成 `[gate ‖ up]`。`Ops.SiLUMul` 计算 `SiLU(gate) * up`，再过 `ffn_down`。无 bias。

### 4.4 Embedding 与 LM head

`token_embd.weight` 是输入 embedding。LM head 当 `output.weight` 存在时使用它，否则与 `token_embd.weight` tied（`_hasTiedOutput`）。

### 4.5 视觉管线（Pixtral）

`Mistral3VisionEncoder` 是 Pixtral 架构：

- **Conv2D patch embedding**：`v.patch_conv.weight`（形状 `[hidden, channels, patchSize, patchSize]`）+ 可选 bias。
- **RMSNorm** 在 encoder 输入。
- **2D RoPE** 空间位置编码。
- **门控 MLP transformer block**：RMSNorm + 多头 attention + residual + RMSNorm + 门控 MLP + residual。Mistral Small 3.1 的门控激活为 GELU（`clip.use_gelu`）；`clip.use_silu` 时为 SiLU。
- **Spatial patch merging**：在 projector 边界把相邻 patch 合并为一个 token。
- **多模态 projector**：RMSNorm → PatchMerger → Linear → GELU → Linear，映射到 LM hidden 维。

`Mistral3ImageProcessor` 保比例 resize 图像：

1. RGBA 合成到白底。
2. 保持比例 resize，使最长边等于 `longest_edge`。
3. Pad 到 `patch_size` 的整数倍。
4. 使用 CLIP 默认 mean / std 归一化。

家族的提示展开（`Models/Mistral3/Mistral3MultimodalPrompt.cs` 中的 `ProcessMistral3History`，运行在多模态注入器共享的缓存与 span 之上）走聊天历史，每张唯一图像跑一次 encoder，并把 `PreparedEmbeddingSpan` 入队，让 embedding 在 `Forward()` 之前落到 prompt 中正确位置。

## 5. 参数与配置

| Key | 类型 | 含义 |
|---|---|---|
| `mistral3.rope.dimension_count` | uint32 | RoPE 维数 |
| `mistral3.rope.scaling.type` | string | RoPE scaling 类型（如 `yarn`） |
| `mistral3.attention.temperature_scale` | float32 | 位置相关 Q scaling β（默认 0.1） |
| `mistral3.rope.scaling.original_context_length` | uint32 | YaRN 原始上下文长度 |
| `mistral3.rope.scaling.extrapolation_factor` | float32 | YaRN 外推因子（默认 1.0） |
| `mistral3.rope.scaling.yarn_beta_fast` | float32 | YaRN 快速 rotation 阈值（默认 32.0） |
| `mistral3.rope.scaling.yarn_beta_slow` | float32 | YaRN 慢速 rotation 阈值（默认 1.0） |
| `mistral3.rope.scaling.yarn_log_multiplier` | float32 | llama.cpp 读取的 YaRN `mscale_all_dim`（默认 0 = 缺省） |
| `mistral3.rope.scaling.mscale` | float32 | YaRN mscale（缺省时为 1） |
| `mistral3.rope.scaling.mscale_all_dim` | float32 | YaRN mscale_all_dim，在没有 `yarn_log_multiplier` 时使用 |
| `mistral3.rope.scaling.attn_factor` | float32 | 额外的旋转幅度因子（默认 1.0） |

Pixtral 视觉 projector（`mmproj` GGUF）使用标准 `clip.vision.*` keys 与 `mm.*` keys 描述编码器维度与 projector 层。

## 6. 权重命名约定

```
token_embd.weight                          # [vocab, hidden]
blk.{L}.attn_norm.weight                   # 注意力前 RMSNorm
blk.{L}.attn_q.weight                      # Q 投影 (融合前)
blk.{L}.attn_k.weight                      # K 投影 (融合前)
blk.{L}.attn_v.weight                      # V 投影 (融合前)
blk.{L}.attn_qkv.weight                    # 融合 Q+K+V (融合后)
blk.{L}.attn_output.weight                 # 输出投影
blk.{L}.ffn_norm.weight                    # FFN 前 RMSNorm
blk.{L}.ffn_gate.weight  }                 # 融合前
blk.{L}.ffn_up.weight    }
blk.{L}.ffn_gate_up.weight                 # 融合后: [2*intermediate, hidden]
blk.{L}.ffn_down.weight                    # FFN down 投影
output_norm.weight                         # 最终 RMSNorm
output.weight                              # LM head (tied 时可选)
```

### 视觉编码器权重（Pixtral）

```
v.patch_conv.weight                        # Conv2D patch embedding [hidden, C, P, P]
v.patch_conv.bias                          # Conv2D bias (可选)
v.encoder_norm.weight                      # encoder 输入 RMSNorm
v.blk.{L}.attn_norm.weight                 # 注意力前 RMSNorm
v.blk.{L}.attn_q.weight                    # Q 投影
v.blk.{L}.attn_k.weight                    # K 投影
v.blk.{L}.attn_v.weight                    # V 投影
v.blk.{L}.attn_output.weight               # 输出投影
v.blk.{L}.ffn_norm.weight                  # FFN 前 RMSNorm
v.blk.{L}.ffn_gate.weight                  # gate（GELU；clip.use_silu 时为 SiLU）
v.blk.{L}.ffn_up.weight                    # up 投影
v.blk.{L}.ffn_down.weight                  # down 投影
mm.norm.weight                             # projector RMSNorm
mm.patch_merger.merging_layer.weight       # 空间 patch merger
mm.linear_1.weight                         # projector linear 1
mm.linear_2.weight                         # projector linear 2
```

以上是 Ollama 的命名。llama.cpp 投影器把同样的张量命名为 `v.patch_embd`、`v.pre_ln`、
`v.blk.{L}.ln1` / `ln2` / `attn_out`、`mm.input_norm`、`mm.patch_merger` 和
`mm.1` / `mm.2`，并以重排后的形式存储 Q/K 行；见
[llama.cpp 投影器文件](#llamacpp-投影器文件)。

## 7. TensorSharp 实现走读

构造函数（`Mistral3Model(string ggufPath, BackendType backend)`）：

1. `ParseBaseConfig()`。
2. 从 `KeyLength` / `ValueLength` 读 `_attnKeyLen` / `_attnValLen`（缺省 `HeadDim`）。读 `_ropeDim`。
3. 读 YaRN 参数。
4. `ParseTokenizer()`、`LoadWeights()`。
5. `FuseQKVWeights()`、`FuseGateUpWeights()`。
6. `PrepareCudaQuantizedWeightsForInference()`。
7. `InitKVCache(maxSeqLen)` 为每层分配 K、V tensor，形状 `[NumKVHeads, maxSeqLen, headDim]`（独立 `_attnKeyLen` / `_attnValLen` 会被尊重）。
8. `PrecomputeConstants()` 构建：
   - per-layer 权重名数组 —— 形状取决于该层的 QKV / gate-up 是否融合。
   - 旋转参数（`RotarySpec`：GPT-J 配对、YaRN 参数与上述注意力因子）。

`Forward(int[] tokens)` 跑 per-op 托管循环：

- Embedding lookup。
- 在展开后的 `[IMG]` 行所在位置可选视觉注入。
- 每层：RMSNorm，QKV（融合或拆开），YaRN RoPE，可选位置相关 Q 缩放，attention，输出投影 + residual，FFN，residual。
- prefill 时 residual 在 `output_norm` 之前 narrow 到最后一个 token，让 LM head matmul 只产出一行。
- 最终 RMSNorm、LM head、拷贝到 `_logitsBuffer`。

## 8. Prefill 优化

- **融合 QKV 与 gate / up** 减少 per-layer GEMM 数。
- **末行 narrow** 在 `output_norm` 之前，让 LM head matmul 只输出 `[1, vocab]`。
- **加载时构建一次旋转描述**（`RotarySpec`）；prompt、解码与批处理都据此计算 ggml 的 YaRN 旋转。
- **后端算子** 通过 `Ops.RoPEEx` 与 `Ops.SiLUMul` 派发，GGML / CUDA 后端上以原生 kernel 运行。

Mistral 3 没有分块 prefill（只有全因果 attention，没有 SWA），没有融合 per-layer prefill kernel，也没有 whole-model 原生 decode。任何一项都能进一步压低 decode latency 与 TTFT。

## 9. Decode 优化

- 在 `PrecomputeConstants()` 中预分配的 per-layer 权重名数组（`_layerWeightNames[L][]`）让热循环零分配。
- `_layerQkvFused[]` 标志 per-layer 选择融合 / 拆开 QKV 路径，无分配。
- 单序列的解码 token 在 GGML 后端与托管 CPU 上于主机端旋转（一次设备调度比 2 x 64 次旋转更贵）；MLX 与直连 CUDA 在设备上旋转。
- 量化权重保留在 `_quantWeights`；matmul 通过后端的原生量化 matmul 调用。

## 10. 内存与 KV cache 策略

- 每层 K、V tensor，形状 `[NumKVHeads, maxSeqLen, headDim]`，per-head 维度使用 `_attnKeyLen` / `_attnValLen`。
- `ResetKVCache()` 全部清零并调用 `InvalidateTensorDeviceCache()` 同步 GPU 状态。
- `TruncateKVCache(int tokenCount)` 支持（服务器多轮 KV cache 复用使用）。
- Pixtral 视觉编码器在加载时把权重 dequantize 到 F32；语言模型权重当后端支持时保持量化。

## 11. 批处理 / 分页前向（连续批处理）

Mistral 3 是 TensorSharp 中 `IBatchedPagedModel.ForwardBatch` 的**参考实现**
（现由共享解码运行时提供：[`StandardDecoderModel.Batched.cs`](../../TensorSharp.Models/SharedDecoder/StandardDecoderModel.Batched.cs)），
通过 [`docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md`](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md)
中描述的共享连续批处理栈（`InferenceEngine` + `ContinuousBatchScheduler` +
`BatchExecutor`）执行。

关键特性：

- **默认启用，无需 opt-in 环境变量。** Mistral 3 的连续批处理始终可用；
  `--no-continuous-batching`（服务端与 CLI 均支持）会强制所有模型（包括 Mistral 3）
  走旧的单序列 KV 交换路径。
- **每层分页 K/V 缓冲区**，布局 `[numBlocks * blockSize * numKvHeads * headDim]`，
  由 `EnsurePagedBuffersAllocated` 按需扩容。"扩容"路径会把已有 K/V 拷贝到新
  缓冲区，避免已经在调度中的序列丢失状态。
- **逐层选择融合 vs 非融合 QKV**：`ForwardBatch` 根据 `_layerQkvFused[layer]`
  决定走融合的 `attn_qkv.weight` matmul 还是三次独立的 `attn_q/k/v.weight`
  matmul。两条路径都按 token 轴批量计算，每层只发起一次 GEMM。
- **逐 token YaRN RoPE**。`Ops.RoPEEx` 使用模型的 `RotarySpec`，
  并传入显式 `positions[]` 数组；逐 token 的 YaRN 位置相关 Q 缩放
  （`q *= 1 + beta * log(1 + floor(pos / orig_ctx))`）在批处理循环中执行，
  每个 token 取各自的缩放因子。
- **基于 `slotMapping` 的 K/V 写入** 把新的 K 与 V 写入层的分页缓冲区在
  `blockId * blockSize + offset` 位置。批处理路径下不再有序列间的 KV 状态
  extract / inject。
- **按后端选择的分页注意力**：
  - GGML 后端：`TSGgml_PagedAttentionForward` —— 在 C++ 中按序列对分页缓冲区做
    memcpy gather，然后派发 `ggml_flash_attn_ext`（即单序列路径使用的同一融合
    Metal/CUDA flash 注意力内核）。
  - 其他后端：`ManagedPagedAttention.Forward` —— 纯 C# 在线 softmax 循环，按
    `(seq, head)` 并行化。
- **视觉嵌入注入** 仍在 per-layer 循环之前（与单序列 forward 路径一致）。多模态
  请求会被多模态注入器在 prompt 准备阶段串行化；纯文本请求可以并行准备。

**在真实 GGUF 上验证的一致性**
（[`Mistral3BatchedForwardTests`](../../InferenceWeb.Tests/Mistral3BatchedForwardTests.cs)）：
- `Mistral3_BatchSize1_ForwardBatchMatchesLegacyTop1` —— 6 token 探针 prompt
  上 legacy top-1 = 批处理 top-1 = 1091。
- `Mistral3_BatchSize2_DistinctSequencesProduceDistinctLogits` —— 一次批处
  理中的两个不同 prompt 产生不同的 top-1 token，证明 K/V 被正确分隔。

**Ministral-3-14B-Instruct-2512-Q4_K_M（Apple M4 Pro、GgmlMetal、4 个并行
聊天 prompt）实测吞吐**：

| 路径 | 长上下文（~800 tok/seq）墙钟 | tokens/sec | vs 旧路径 |
|---|---|---|---|
| 批处理 + 原生内核（默认） | **42.37 s** | **0.6** | **1.21×** |
| 单序列 KV 交换（旧 GGML） | 53.95 s | 0.4 | 1.0× |
| 批处理 + Tensor 内核 | 71.42 s | 0.3 | 0.76× |
| 批处理 + Managed 内核 | 111.02 s | 0.2 | 0.49× |

在长上下文下原生内核比旧 GGML 单序列路径快约 21% —— 这是整个连续批处理工作
的关键里程碑。

**前缀缓存验证**：在同一组长上下文运行中，引擎在 4 个序列间共享了 6 个完整
prompt 块（`reused=1536`、`hashedCached=3`），首次在真实 GGUF 上端到端验证
前缀缓存路径。该运行早于 Radix 前缀缓存；Radix 取代了当时测到的块级哈希共享（Mistral 3 以
分页家族的身份参与）。

## 12. 输出解析器与聊天模板

- `PassthroughOutputParser` —— Mistral 3 没有思维链 / 工具调用 wire 格式。
- 聊天模板始终使用 TensorSharp 自己的 `ChatTemplate.RenderMistral3`（协议优先于 GGUF 的 Jinja）：开头的 system 消息渲染为 `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`，每个 user 轮次渲染为 `[INST]...[/INST]`，assistant 轮次以纯文本追加。工具声明与 `role: "tool"` 消息都不会被渲染。
- 每张图像在用户文本之前是一个 `[IMG]` 占位符。注入器（`ProcessMistral3History`）把它展开为该图像按行排列的 `[IMG]` token，每行之后跟 `[IMG_BREAK]`，最后一行之后跟 `[IMG_END]`（见 [llama.cpp 投影器文件](#llamacpp-投影器文件)）。

## 13. 优化机会

- **原生 whole-model decode** —— 旧单序列 forward 仍是托管 C# + 后端派发
  matmul。原生单调用 decode 路径能消除单序列路径上的大部分托管开销。
- **融合单调用 decode** —— `Mistral3ModelDecode` GGML kernel 能通过把
  per-layer 派发合并显著提升旧单序列路径上的 Metal / CUDA 吞吐。
- **量化视觉编码器** —— Pixtral 权重当前在加载时 dequantize 到 F32，图像繁
  重负载下显著增加内存占用。直接支持量化视觉权重能压低常驻内存并加快加载。
- **融合 prefill attention** —— 引入 Qwen 3.5 的 `FusedPrefillAttention` 思
  路能减少 GGML / CUDA 上 per-layer prefill 往返次数。
- **整批一次 ggml 计算图** —— `ForwardBatch` 当前为每个序列每层各建一张
  分页注意力计算图。把它们合并为一张 per-layer 计算图能在短序列多的批量中
  摊销编译 / 启动开销。
