# Muse-Glimmer

[English](muse-glimmer.md) | [中文](muse-glimmer_zh-cn.md)

[← 返回模型索引](README_zh-cn.md)

| 属性 | 值 |
|---|---|
| GGUF 架构标识 | `muse-glimmer`（也接受 `muse_glimmer`） |
| 源码类 | [`MuseGlimmerRuntimeModel`](../../TensorSharp.Models/Models/MuseGlimmer/MuseGlimmerRuntimeModel.cs)，运行在[共享解码运行时](../design/unified-execution.md)上（2026-11 起；[迁移设计](../design/muse-glimmer-unified.md)） |
| 投机草稿模型 | 运行时共享的块草稿器（[`StandardDecoderModel.BlockDraft.cs`](../../TensorSharp.Models/SharedDecoder/StandardDecoderModel.BlockDraft.cs)）+ [`DFlashConfig`](../../TensorSharp.Models/Speculative/DFlashConfig.cs)；n-gram 无需草稿模型 |
| 视觉编码器 | [`MuseGlimmerVisionTower`](../../TensorSharp.Models/Models/MuseGlimmer/MuseGlimmerVisionTower.cs)（在每个执行器上以图程序运行，与 Muse Spark 共用） |
| 图像预处理 | [`MuseGlimmerImageProcessor`](../../TensorSharp.Models/Models/MuseGlimmer/MuseGlimmerImageProcessor.cs) |
| 示例模型 | Muse-Glimmer-30B、[Muse-Glimmer-1.5-30B](#muse-glimmer-15) |
| 模态 | 文本、图像；1.5 还支持视频 |
| 思维链 | 支持（聊天模板会输出 `assistant to=self` 推理通道） |
| 工具调用 | 支持（聊天模板中的 ATEM XML 标记）；可使用 skills、代码工具以及服务端的[子智能体委派](../multi_agent.md) |
| 批处理前向、连续批处理 | 支持（运行时的统一步：每请求槽位、前缀缓存、检查点与检查点文件） |
| 整步图 | GGML CUDA / Vulkan / Metal / CPU、MLX、直接 CUDA（`--backend cuda`）；托管 CPU 逐算子 |
| 张量并行 | 支持 —— 最高 `--tp 2`（30B 只有 2 个 KV 头），GGML CUDA / Vulkan 上每 rank 一张图；`--layer-split N` 以及 TP x 分层混合放置由运行时提供 |

## 快速开始

```bash
# 文本（按你的机器选择后端：ggml_cuda、ggml_metal、ggml_cpu、mlx）
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --input prompt.txt --backend ggml_metal --max-tokens 256

# 图像理解（需要 mmproj）
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --mmproj models/mmproj-Muse-Glimmer-30B-Q8_0.gguf \
  --image photo.png --input question.txt --backend ggml_cuda --max-tokens 300

# DFlash 投机解码（每个 token 取自主干行；除浮点近平局外与普通贪心一致，见第 3 节）
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --draft-model models/dflash-kquant.gguf \
  --spec-draft 15 --input prompt.txt --backend ggml_cuda

# 无草稿模型的 n-gram 投机解码（回答引用提示时最有效）
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --spec --spec-type ngram --input prompt.txt --backend ggml_metal
```

`--draft-model` 也可以用环境变量 `TS_SPEC_DRAFT_MODEL` 指定。没有草稿模型时，
`--spec --spec-type ngram` 按上下文后缀匹配起草（回答引用提示时效果最好）。
`--tp` 下会拒绝草稿模型（CLI 给出警告并普通解码；服务端以退出码 2 退出）。

### 结构化输出

模板的生成 prompt 停在 `<|start|>assistant`，回复在这里写出自己的路由头（推理为 ` to=self<|message|>`，答案为 ` to=user<|message|>` 或 `<|message|>`）。关闭思考且没有工具时，TensorSharp 把 prompt 一直补到答案开头，因此第一个 token 就是答案文本，`response_format` 的 JSON 语法从它起生效（`response_format` 不能与工具同时使用）。如果 prompt 停在空的标记处，受语法约束的模型会直接写出对象而没有任何头部。`MuseGlimmerOutputParser` 把不可能是头部开头的回复（JSON 的 `{`、`[`、`"` 或数字）视为答案内容，并在流结束时返回未加框架的文本而不是丢弃。此前解析器一直等待被语法排除的 `<|message|>`：流式响应返回 `content: null`，`json_schema` 在生成正确对象后返回 HTTP 422（2026-09-16 验证活动，B6）。非流式路径现在也对解析后的 content 而不是原始输出做校验。`response_format` 也可以与 `"think": true` 同时使用。模型先在 ` to=self<|message|>` 消息中推理，再以 `<|start|>assistant to=user<|message|>` 开始答案，因此协议把 `to=user<|message|>` 声明为 `ThinkingGrammarActivationTrigger`，语法在那里启用。此前该组合返回 HTTP 400（首次复测中每个 `--thinking` json 用例都是如此）。用 `validate_inference.py --thinking` 实测（json / json_schema / json_unicode，c1 与 c4，重复三次，Q4_K_XL，单张 RTX PRO 6000）：38/45，模型写出的 41 个答案头全部是 `to=user<|message|>`。7 个失败都停在 `max_tokens` 256：推理会先复述 prompt 再作答，而 Muse-Glimmer 没有声明可以提前关闭推理的思考预算结束 token。

## Muse-Glimmer 1.5

[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) 的网络结构和 GGUF 架构标识都与 1.0 相同，
因此属于同一个运行时家族，跑在同一个共享解码运行时上。TensorSharp 通过聊天模板识别这个版本，并显示为 `muse-glimmer-1.5`。
差异以及 TensorSharp 的处理：

| | Muse-Glimmer 1.5 | TensorSharp 的处理 |
|---|---|---|
| 权重 | 以 256 为组的 INT4，量化感知训练得到，以 Q4_K 无损存储 | GPU 有相应单元时，打包后用 TensorSharp 自有的 INT8 x INT4 乘法（见下文）；其他情况用各后端的 Q4_K |
| 推理强度 | `low`、`medium`、`high`、`xhigh`（reasoning strength 8 / 32 / 256 / 512；模板默认 `xhigh`） | `reasoning_effort`，以及 CLI 与 Web UI 的强度选项 |
| 关闭思考 | 模板没有开关，`low` 是最低档 | 推理强度为 8；没有工具时，prompt 还会先写出一条空的推理消息并将其关闭，再打开答案。如果像 1.0 的 prompt 那样直接打开答案，贪心解码的回答常常把同一句话重复到结尾（6 篇文章中有 5 篇，llama.cpp 为 4 到 5 篇，部分对话轮次也会）；现在都不再出现。代价是，只交给模型一段文本的 prompt 可能原样得到这段文本：14 个这类 prompt 中有 2 个，llama.cpp 中也是同样的 2 个。直接打开答案时没有出现过，开启思考并使用 `low` 时也没有。有工具时 prompt 保持开放：模型先简短推理，再回答或调用工具 |
| 通道 | `to=self`（推理）、`to=commentary`（工作过程中的说明）、`to=user` | commentary 作为正文返回 |
| 工具 | 每条消息一个 ATEM 调用，并行调用为连续多条消息 | 按发布格式处理 |
| 媒体 | 图像与视频：一段视频是带时间的帧对，每对帧是视觉塔的一个时间块 | `image_url` 与 `video_url`；带时间戳的帧算一段视频，不带的算静态图 |
| 提示文本 | 模板会转义用户文本中的控制标记（`<|` 变为 `< |`） | 由模板完成，不重复转义 |
| 草稿模型 | DFlash 2（5 层，15 个草稿），卷积投影与选择器表为 BF16 | 在每个后端上都以运行时的图来起草 |
| 采样 | 文件中为 temperature 1、top-p 0.95、top-k 64 | 操作者和请求都未指定时，CLI 与服务端采用这些值，且不加重复惩罚 |

```bash
# 下载固定版本的文件（权重、投影器、草稿模型）并启动服务
dotnet run --project TensorSharp.Server.Host -c Release -- --config config/muse-glimmer-1.5-30b.json --backend ggml_metal

# 或手动指定
dotnet run --project TensorSharp.Server.Host -c Release -- --backend ggml_cuda \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --max-context 32768
```

**INT8 激活。** INT4 版本是配合 INT8 激活训练的。GGUF 没有「256 一组的 INT4」这种类型：转换器把每组写成一个 Q4_K 块，
其中八个子块共用一个比例和一个偏移。TensorSharp 会识别这样的文件，在 `ggml_metal`（M5 及以后）和 `ggml_cuda` 上把权重重新
打包（每组 135 字节，原为 144），再与 INT8 激活一起在 GPU 的整数矩阵单元上相乘。每个 token 每 256 个值各有一个 INT8 比例；
训练时是每个 token 一个，那样会让困惑度升高 0.9%，TensorSharp 的做法则没有损失。这套机制属于共享的图构建器，不是本家族
专用：见[统一执行](../design/unified-execution.md)。`TS_GROUPED_INT4=0` 可保留 ggml 的 Q4_K 乘法。

在 Apple M5 Pro 与 NVIDIA RTX A5000 上，与 muse-inference（发布者的引擎）和 llama.cpp 的速度、内存和回答对比，见
[Muse-Glimmer 1.5 对比报告](../perf/muse-glimmer-1.5-comparison_zh-cn.md)。

[`config/agent-muse-glimmer-1.5-30b.json`](../../config/agent-muse-glimmer-1.5-30b.json) 在 Mac 上用同样的文件启动服务，并打开技能与
代码执行。TensorAgent 从 32 GB 内存档位起提供 **Muse-Glimmer 1.5 30B**，投影器和草稿模型可选下载：
[App 内的实测结果](../../TensorAgent/README.md#the-desktops-larger-models)。

## 共享解码运行时（2026-11 起）

Muse-Glimmer 运行在[共享解码运行时](../design/unified-execution.md)上（`MuseGlimmerRuntimeModel`），与 Qwen 3.5、LFM3
相同；迁移完成后，旧模型及其原生图已被删除（2026-11-20）。迁移过程与证据见
[docs/design/muse-glimmer-unified.md](../design/muse-glimmer-unified.md)。它带来：

* **所有放置与执行器：** GGML CUDA / Vulkan / Metal / CPU、MLX 与直接 CUDA（`--backend cuda`，旧实现在此逐算子运行，现为整步图）
  上的单设备，`--tp 2`、`--layer-split N` 与混合放置。
* **服务：** 连续批处理（并发请求在同一步中执行，而非轮流）、Radix 前缀缓存的精确 token 复用（包括跨图像片段）、
  提示末尾检查点以及可跨重启保留的检查点文件。
* **投机解码**走共享层：DFlash 搭配 `dflash-kquant.gguf` 草稿模型（也可与批处理同时使用；ggml_metal 上 7 个草稿、
  不设置置信门限，MLX 上起草整个块），以及无需草稿模型的 n-gram。
* **内存：** 39 个滑动窗口层保留 2560 个单元的环（窗口 2048 加一个 512 行的提示步），旧实现为 4352 行；
  每个序列的提示步最多 512 行。MLX 上提示步为 1024 行、环为 3072 个单元：4K-16K 的 prefill 快 5.0-5.4%，解码不变，
  峰值 wired 内存仍低于旧实现。直接 CUDA（单 GPU）上同样如此：4K / 16K 的 prefill 为原来的 1.25 / 1.22 倍
  （UD-IQ2_XXS；UD-Q4_K_XL 为 1.26 / 1.23 倍），解码不变，各场景的峰值显存不超过旧实现的 +5%
  （最接近的是处理 4K 提示的服务器，+2.9-4.7%）。

在 M5 Pro（48 GB）上的测量（除注明外为 UD-IQ2_XXS，运行时与旧模型在同一个二进制中 ABBA 对比；括号内为旧模型）：

| 后端 | prefill 512 / 4K / 16K（tok/s） | 解码（深度 512 / 4K / 16K） | 真实生成（CLI，93 token 提示 x 512） | 峰值内存 |
|---|---|---|---|---|
| ggml_metal | 401 / 392 / 369（399 / 385 / 355） | 21.5 / 21.2 / 19.9（21.4 / 21.2 / 19.8） | TTFT 415 ms（423），21.8 tok/s（21.8） | wired 13.8-15.0 GB（15.9-17.0） |
| ggml_metal，UD-Q4_K_XL | 401 / 387 / 367（391 / 375 / 357） | 18.0 / 17.5 / 16.9（17.9 / 17.5 / 16.8） | 383 ms（418），18.0 tok/s（17.9） | 19.2-19.6 GB（20.1-21.3） |
| MLX | 439 / 416 / 414（425 / 396 / 372） | 21.2 / 20.4 / 19.9（20.5 / 19.5 / 17.8） | 375 ms（456），21.4 tok/s（20.7） | 15.9-18.3 GB（16.0-19.9） |
| ggml_cpu | 8.7 / 8.6 / -（8.6 / 8.5 / -） | 6.8 / 6.5 / -（6.9 / 6.2-6.7 / -） | 10.8 s（11.0 s），6.9 tok/s（6.8） | 常驻 13.4 GB（21.8） |

在 ggml_cuda（RTX PRO 4500）上，两种 UD 量化的运行时 prefill 比旧实现快 3.6-28%、解码快 2.8-7.0%；ggml_vulkan 上解码快
18-22%；直接 CUDA（旧实现逐算子）prefill 快 3.4-13 倍、解码快 2.1-3.7 倍。质量门槛（与 llama.cpp 的对齐、每个后端上
困惑度与旧实现相差 0.06% 以内、跨环回绕的 teacher-forced 探针）见设计文档。下面第 2-6 节保留历史：其中的性能数字和
工程说明描述的是当时测量的旧模型，其中提到的文件、类和开关已随旧模型一并删除。

## 1. 文本架构

52 层稠密层，`n_embd` 6656，`n_ff` 19968，32 个查询头 / 2 个 KV 头，
`head_dim` 128，词表 202048。

* **交错滑动窗口注意力。** `muse-glimmer.attention.sliding_window_pattern`
  是一个标量周期 P（30B 为 4）。当 `l % P < P - 1` 时第 `l` 层是滑动窗口层，
  因此每第 P 层（l = 3, 7, 11, … 51）是完整因果注意力 —— 30B 共 39 个 SWA 层
  + 13 个全注意力层。这与 `llama_hparams::set_swa_pattern(P)`（`dense_first = false`）
  一致。窗口判定采用 llama.cpp 的标准 SWA 规则：位置 `p0` 的 key 对位置 `p1`
  的 query 可见当且仅当 `p1 - p0 < n_swa`（2048）。
* **只有滑动窗口层使用 RoPE**，全注意力层是 NoPE。RoPE 风格是 ggml 的 NORM
  （相邻元素成对，`mode 0`），不是 NeoX —— 转换时已经把 transformers 的
  rotate_half 排布还原回来。
* **逐头 QK RMSNorm。** Q 的 norm 权重在转换时被合成，用来承载模型的
  `qk_scale_factor`；K 的 norm 权重全为 1。
* **注意力输出门控。** `attn = attn * sigmoid(W_gate @ attn_norm(x))`，
  在 `o_proj` 之前施加。门控与 Q/K/V 一样从同一个 post-norm 张量投影而来。
* **每层 4 个 RMSNorm。** `attn_norm` 与 `ffn_norm` 使用模型的
  `f_norm_rms_eps`（1e-5）；`post_attention_norm` 与 `post_ffw_norm` 使用
  **硬编码的 1e-8**（见 `llama.cpp/src/models/muse-glimmer.cpp`）。这个 epsilon
  写错会造成静默的数值偏差。
* **输入 embedding 上的无权重 RMSNorm** —— 它取代了其他 Gemma 类模型使用的
  `sqrt(hidden_size)` 缩放。
* **稠密 SwiGLU FFN**（没有 MoE）。
* **输出路径：** `logits = lm_head(h)`，然后 `logits *= logit_scale`（0.19612），
  再做 `final_logit_softcapping`（20.0）的 tanh 软上限。缩放在软上限**之前**。

## 2. 视觉塔

50 层 ViT，`n_embd` 1536，`n_ff` 8960，16 个头（`head_dim` 96），patch 14，
带 bias 的 LayerNorm，普通的 2 层线性 MLP，使用精确的 **erf** GELU（不是 tanh
近似），以及可学习的 32x32 位置 embedding。

* **预处理是纯拉伸** —— 不填充、不切块。合并 token 的网格由 llama.cpp 的
  `muse_glimmer_grid_size` 选定（在四个 floor/ceil 候选中取长宽比最接近者，
  平局时偏向更多 token，上限 4096 个合并 token），然后用与 Pillow 兼容的
  **Lanczos-3** 滤波把图像缩放到 `grid * 28` 像素，并用 mmproj 的
  `image_mean` / `image_std`（0.5 / 0.5）归一化。
* **位置网格按转置读取。** 可学习的 32x32 位置表先以交换后的两轴做双线性重采样
  （半像素中心），再按光栅顺序读取：`gridW x gridH` 网格中的 patch `t` 取表的第
  `t / gridH` 行（该轴拉伸到 `gridW`）、第 `t % gridH` 列。模型就是这样训练的
  （参考实现把 `meshgrid(..., indexing="xy")` 传给 `grid_sample`）；HF transformers
  （#50847）和 llama.cpp（#32433，自 d3c3e242c 起）都这样读取。正方形网格不受影响；
  不转置的读法在其他所有网格上都是错的。落在表外的采样点权重为零（参考实现
  `grid_sample` 的零填充，transformers、vLLM 和 SGLang 都照此实现）。这只在某一边
  超过 32 个 patch（大于 448 像素）时才有影响：llama.cpp 的 `ggml_interpolate`
  会截断到边界，给这些边缘 patch 完整的边缘行。
* **稀疏窗口注意力。** patch 被重排进 32x32 的窗口（窗口边长为
  `sqrt(position_embd_rows)`），边缘窗口裁剪。满足 `(il + 1) % 4 == 0` 或
  `il == n_layer - 1` 的层做全局注意力，其余层只在窗口内注意。由于该重排让掩码
  在连续行区间上呈块对角，编码器按窗口逐个执行注意力，而不需要物化
  `n_tok x n_tok` 的掩码。
* **2D RoPE**（`theta` 10000）：`head_dim` 的前一半按 1-indexed 的 patch 列做
  旋转，后一半按 1-indexed 的行，两者都用成对交错（NORM）风格。
* **2x2 像素混洗采用通道在外的打包**：`out[o][c * 4 + s]`，不是 `s` 在外。
  这是经典陷阱，写反了会静默出错。
* **适配器**：6144 -> 4096 -> 4096 -> 6656，中间是 erf GELU，无 bias。

在 GGML 后端上视觉塔的 2D matmul 权重保持 GGUF 量化状态直接送入 `AddmmQuant`。
把这个塔反量化成 F32 需要约 7.4 GB，会把语言模型常驻的权重挤出显存。

### 提示词管线

聊天模板把一个图像内容段渲染成单个 `<|patch|>`。
`ChatTemplate.InjectMultimodalTokens` 负责输出它，宿主（CLI 或
`ModelMultimodalInjector`）再把每个 `<|patch|>` 展开成
`<|image_start|>` + N 个占位行 + `<|image_end|>`，其中 N 是编码器的合并 token 数。
占位行会在输入 RMSNorm **之前**被投影后的 embedding 覆盖 —— llama.cpp 也是把图像
embedding 直接喂进 `build_inp_embd`，然后对合并后的序列做 norm。

## 3. DFlash 投机解码

DFlash 是一个**块级**草稿模型：独立的 5 层 GGUF
（`general.architecture = dflash`），一次前向即提出整个投机窗口。它复用主干的
`token_embd` 与 `output`（lm_head），并维护自己的 SWA KV 环。三个阶段：

1. **编码** —— 把主干在 `dflash.target_layers`（`[2, 14, 26, 38, 50]`）处的逐层
   *输入*残差拼成每个位置一行 33280 宽的向量，经 `fc.weight` 投影后由
   `enc.output_norm` 做 RMSNorm。
2. **注入** —— 该行喂给每个草稿层的 `attn_k` / `attn_v`；key 会经过逐头 RMSNorm
   和 **NeoX** RoPE（草稿模型的 rope 风格与主干不同），位置取目标位置，然后写入
   草稿模型的环形缓存。
3. **起草** —— `[anchor, MASK x (block_size - 1)]` 在
   `[环形窗口 | 该块自身的 key]` 上非因果地过完 5 个块，再用主干的 lm_head 得到
   `block_size` 行 logits。第 0 行是 anchor 自己的预测，会被丢弃。

草稿模型的 logits **既不**乘主干的 `logit_scale`，**也不**做软上限
（llama.cpp 的 dflash 图就止于 lm_head 矩阵乘）。argmax 对两者都不变，但接受
置信度会变，因此交给执行器的逐位置置信度是原始草稿 logits 的 softmax。

验证以贪心方式对齐主干，所以除浮点近平局外，输出的 token 流就是普通贪心 decode 的流：
验证批的 GEMM 与单行 decode 的 GEMM 形状不同，logits 的末位不同，接近平局的位置就可能
翻转。TensorSharp 与 llama.cpp 在同一语料上都表现出这种现象；这是平局翻转，不是验证 bug。

草稿模型与主干验证都作为融合的原生图运行
（[`ggml_ops_dflash.cpp`](../../TensorSharp.GGML.Native/ggml_ops_dflash.cpp)），
在 CUDA / Vulkan / Metal 上是持久化的（CUDA 还会对它们做图捕获）。两张图：

* `TSGgml_DFlashInject` —— `fc` -> RMSNorm -> 每个草稿层
  {k/v 投影、逐头 k norm、NeoX RoPE、`ggml_set_rows` 写环}。
  没有 Q、没有注意力、没有 FFN、没有 LM head —— llama.cpp 的 `build_dflash`
  也在同一点提前返回。
* `TSGgml_DFlashDraftBlock` —— `[anchor, MASK x (b-1)]` 过完 5 个草稿块，
  然后是*主干的* LM head（借用，绝不复制）、一次 softmax，以及**设备端 top-1**
  （`ggml_argmax` 加一次 `get_rows` 取回胜出概率）—— 只下载两个 16 元素的张量，
  而不是整块 `[202048, 16]` 概率。

让持久化草稿模型保持正确的设计点：

* **注意力读整个环**，`kv_len = ring_rows + b`，跨步固定。注意力在 KV 轴上是
  置换不变的，所以环的循环顺序无关紧要；一个按槽位位置映射构建的主机侧掩码
  正好表达了哪些槽位是活的。
* **掩码的截断点是 ANCHOR 的位置，不是 query 的位置。** 部分拒绝之后，环里仍然
  留着草稿模型为 anchor 之后的位置写入的 key；那些行已经过期，块内任何 query 都
  不得看到它们。
* **在 Metal 上，读取草稿 id 之前先排空队列。** Metal 的 `graph_compute` 返回时
  GPU 仍在运行，而共享缓冲区上的 `tensor_get` 只是一次裸 memcpy，因此不同步就读取
  argmax id 会拿到过期的草稿 —— 输出仍然正确（验证会拒绝它们），但接受率会悄悄崩塌。

### 自适应成本调控器

投机永远只是速度优化，因此
[`SpeculationCostGovernor`](../../TensorSharp.Runtime/Speculative/SpeculationCostGovernor.cs)
（由 `SpeculativeExecution` 持有）会分别测量带起草与不带起草时每个*输出* token 的 ms，一旦起草更慢就把草稿模型
**暂停**。当前设计（每一条都是在真实问题里实测出来的）：

* 估计量是**总和之比**（`sum(ticks) / sum(tokens)`），而不是逐步速率的均值 ——
  一个全部被拒绝的步不能与一个输出了 16 个 token 的步同权；
* 每一轮探测都**丢弃两侧各自的第一个样本**（吸收任一侧冷启动的建图开销）；
* **剔除该轮最差的一个投机样本**（吸收探测中途的一次重建）；
* `SpecWinMargin` 为 1.15，暂停会**退避**（第一次判负暂停 32 步，逐次加倍，最多 256）——
  紧跟在 prefill 之后的判定最不可信，判错的代价也最小；
* `Reset()` 会清除判定，因此暂停永远不会泄漏到下一个请求。

置信度下限默认为 `confMin = 0.35`（llama.cpp 这条路径上的 `p_min` 默认是 0）。两种设置
都不是处处更优；让下限自适应（在 `{0, 0.15, 0.35, 0.6}` 上做一个小型 bandit）是自然的
下一步。

`SpecPrefillChunkSize`（环境变量 `TS_DFLASH_PREFILL_CHUNK`，默认 1024）设定 DFlash
prefill 追赶草稿模型时所用的**主干**前向宽度。它会被限制在两个环一次前向能吸收的范围内
（草稿模型的 `RingRows` = 2080，以及主干 SWA 环的 `rows - n_swa`）。调小它会成倍增加
长提示需要付出的完整主干前向次数；历史上硬编码的 128 曾是 DFlash prefill 最大的单项开销。

### 回复重复上下文时的后缀提议

把上下文原样写回的回复（带一处修改返回的文件、被引用的工具结果）是请求里已经有的文本，
草稿模型却仍要去猜：在整文件重写上，它的块只有大约一半草稿被接受。因此在单个
`ggml_cuda` 或直接 CUDA 设备上，带 DFlash 草稿模型的单个请求会先在自己的上下文里查找
最近的 16 个 token（`BatchExecutor.TryProposeSuffix`，即 Qwen4 的
`TS_Q4E_DFLASH_SUFFIX_DRAFT` 所用的查找）。命中时，上次紧跟其后的 15 个 token 就是这一步
的提议，取代草稿模型的块。验证仍是同样的 16 行前向，这一步还省掉了草稿前向。

* 采样的请求同样适用：每一行都用请求自己的采样器抽取，抽到的 token 与草稿相同才保留，
  与块草稿完全一样，所以请求输出的仍是主干的 token。
* 草稿模型表现好时保留它的块：最近的块被接受的草稿达到提议宽度的四分之三时，不再查找
  （草稿模型本来就能预测的列表不会从中获益）。
* 保留不到一半草稿的提议，要等过自身宽度的 token 才再次查找，此后每多一次就再翻倍。
* 不重复任何内容的文本永远不会命中，解码与原先相同。

把一个 2.2K token 的源文件做一处重命名后整体写回（输出 2.2K token，其中几百个是推理），
解码速度为 147 tok/s，只用草稿模型时为 84，温度 0 与 1.0 下相同；讲解、只改几个函数或
写新代码的回合，两种方式相差在 3% 以内。`TS_MUSE_GLIMMER_SUFFIX_DRAFT=0` 可关闭。

## 4. 与 llama.cpp 的对齐

`InferenceWeb.Tests/MuseGlimmerParityTests.cs` 用运行同一 GGUF 的 `llama-server`
采集的黄金输出来校验实现（`.parity/gen_ref.py`、`.parity/gen_ref_long.py`）：

```bash
llama-server -m Muse-Glimmer-30B-UD-IQ2_XXS.gguf -ngl 99 -c 8192 --port 8899
python .parity/gen_ref.py      http://127.0.0.1:8899 .parity/ref_text.json
python .parity/gen_ref_long.py http://127.0.0.1:8899 .parity/ref_text_long.json

TS_TEST_MODEL_DIR=<模型目录> TS_TEST_GGML_BACKEND=metal \
TS_MUSE_GLIMMER_BACKEND=GgmlMetal \
dotnet test InferenceWeb.Tests --filter MuseGlimmerParityTests
```

两个测试工具细节，如果重新踩一遍，每个都要花掉一个下午：

* `TS_MUSE_GLIMMER_BACKEND` 接收的是**枚举名**（`GgmlMetal`、`GgmlCpu`、`Mlx`、
  `GgmlCuda`），不是 CLI 的写法 —— 无法解析的值会静默回退到 `GgmlCuda`。
  `TS_TEST_GGML_BACKEND`（`metal`/`cpu`/`cuda`）必须与之一致，因为模块初始化器会在
  第一个测试之前固定进程全局的 GGML 后端。
* 采集黄金数据时，贪心就是 `"temperature": 0.0`，**别的什么都不要加**。给
  llama-server 传 `"samplers": []` 会跳过温度采样器，最后的 dist 抽样就会从原始分布里
  采样 —— 得到看似通顺但**不确定**的黄金数据（两个相同请求返回不同的 token）。

Apple M5 Pro 主机上的结果（2026-08-14，IQ2_XXS，黄金数据来自 llama.cpp b10385）：

| 后端 | 分词器 | 5 条贪心续写（28 token） | 长上下文（5062 token 提示） | DFlash 无损 |
|---|---|---|---|---|
| Mlx | 一致 | 5/5 token 一致 | token 一致 | 5/5 |
| GgmlMetal | 一致 | 5/5 token 一致 | 近平局翻转（见下文） | 5/5 |
| GgmlCpu | 一致 | 3/5 token 一致，另有 2 处近平局翻转，位于第 24/12 个 token | token 一致 | 3/5（翻转的是同样 2 个提示） |

**近平局翻转不是正确性 bug。** 在长上下文的分叉点，llama.cpp 自己的 top-2 logprob 是
' rising' −1.5323 对 ' The' −1.5414 —— 只差 0.009 nat。Metal 选了 ' The'，用不同的措辞
产出了相同的内容（"The population trend was rising"）；逐算子与融合 Metal 路径彼此一致，
而且用本轮优化之前的内核也能复现这次翻转。IQ2_XXS 在长上下文上本来就会留下近平局，
不同后端的内核栈会做出不同的选择 —— 这与两个引擎彼此之间表现出的行为相同。CUDA 主机上
的运行历来与长上下文黄金数据逐 token 一致。

视觉几何检查（`ComputeTargetSize` / `ComputeTokenCount` 对照 `muse_glimmer_grid_size`；
1024x1024 -> 1036x1036 -> 1369 token，336x336 -> 144 token）以及图像描述的近乎逐字一致，
与 CUDA 主机上的验证结果相同，没有变化。

## 5. 性能 —— Apple Silicon（2026-08-14）

在 Apple **M5 Pro**（6 个 P 核 + 12 个 E 核，48 GB 统一内存，启用了 tensor API 的
Metal 4）、macOS 26.6 上测量。`Muse-Glimmer-30B-UD-IQ2_XXS.gguf`（10.0 GB），贪心，
引擎交替执行。llama.cpp `a4a4c51f3`（b10385，2026-08-12）以 Metal 构建，`-fa 1`；
内置 ggml（`8846b79`）与之字节兼容。TensorSharp 的数字来自 `--benchmark`（prefill
tok/s；decode tok/s **包含**主机上的贪心采样），llama.cpp 的数字来自 `llama-bench`
（tg 不含采样），因此 decode 对比略微偏向 llama.cpp。

### ggml_metal 对 llama.cpp Metal

两个引擎在同一会话中背靠背运行（SoC 在长时间会话中会降频，因此跨会话的绝对数字会
浮动几个百分点；会话内的比值是稳定的 —— llama.cpp 自己的 tg64 在不同会话中重复测得
22.22 与 22.29）。

| 指标 | llama.cpp | TensorSharp | TS / llama.cpp |
|---|---:|---:|---:|
| prefill 512 | 427.2 | 413.6 | 0.97x |
| prefill 2048 | 407.7 | 392.1 | 0.96x |
| prefill 16384（整段提示，0→16K） | 区间：407.7（pp2048\@d0）… 286.6（pp8192\@d16K） | 320.9 | 相对区间中点 ≈0.93x |
| decode，~512 上下文 | 22.29（tg64\@d0） | 21.2 | 0.95x |
| decode，~2048 上下文 | ≈21.9（d0…d4096 插值） | 20.7 | 0.95x |
| decode，16384 上下文 | 18.81（tg64\@d16384） | 18.0 | 0.96x |

TensorSharp 的 decode 列*包含*主机贪心采样（llama-bench 的 tg 完全不含采样）；只算
模型的数字约高 0.5%。本轮优化开始时，decode 比值是 0.94x/0.94x/0.94x，且形状随上下文
变差（逐 token 的图重建不随任何东西增长，但 O(context) 的掩码重填会）；持久化/重放移植
是贡献最大的单项 —— 同一二进制、同一会话：2K 上下文时每次调用重建计算图的
decode 为 19.5 tok/s，走重放路径为 21.3（+9%）。

### ggml_cpu 对 llama.cpp CPU

llama.cpp 以 `--device none -ngl 0` 运行（在 Metal 构建上，只给 `-ngl 0` 仍会把
batch≥32 的矩阵乘按算子卸载到 GPU）。llama.cpp 默认只用 P 核（本机为 `-t 6`）；
测量时 TensorSharp 的 ggml CPU 后端默认使用**全部物理核**（这里是 18 个；现在在混合架构的 Apple CPU 上，
提示步给宿主留出一个核，解码步留出两个：见[环境变量矩阵](../env_var_feature_matrix_zh-cn.md)），因为这个负载
会随 E 核扩展 —— llama.cpp 自己在给 `-t 18` 时 tg 从 3.69 升到 7.87，而它的提示吞吐
随 E 核*下降*，我们的则上升。

| 指标 | llama.cpp `-t 6`（其默认） | llama.cpp `-t 18` | TensorSharp ggml_cpu（默认） |
|---|---:|---:|---:|
| prefill 256 | 25.1 | 23.6 | 8.9–9.2 |
| decode（短上下文） | 3.69 | 7.87 | 6.8–8.2 |

decode 是重点：**线程数相同时与 llama.cpp 持平（各次探测 0.86–1.04x），约为 llama.cpp
自身默认配置的 2 倍** —— 起点是逐算子路径 20 分钟都跑不完一次 256/16 基准（每 token
约 940 次同步图提交，每次都新建一个一次性的 4 线程池）。

**prefill 是一个已知未解决的差距（线程数相同时 ≈0.4x）。** 其特征很明确：TensorSharp
在每个线程数（1/6/12/18）下每个 prefill token 的开销 ≈ 每个 decode token 的开销，也就是
说 batch 维度什么都没有摊薄，而 llama.cpp 靠按缓存分块的权重复用拿到 3–7 倍的逐 token
摊薄。原因不是融合图（逐算子路径测得相同），不是 SWA 环，也不是线程数（都已在同一二进制
上用直接 A/B 排除）。它被记为下一项 CPU 工作。

纯托管的 `--backend cpu` 是从不触碰原生代码的正确性参照（`NativeDequant.PreferManaged`），
不是服务后端：它跑这个模型只有 2.7 prefill / 0.2 decode tok/s（IQ2_XXS 在
`ManagedQuantizedOps` 中没有直接的整数点积方案，因此每次点积都要把权重行重新展开成
F32）。真正的 CPU 推理请用 `ggml_cpu`。

### mlx 后端

MLX 后端是正确的，并且现在每个 prefill 分块都留在设备上（见改动 8），但它手写的 IQ
量化矩阵乘内核没有用上 M5 的 tensor API，在两个维度上都是瓶颈。同一台机器、同一 GGUF：

| 指标 | ggml_metal | mlx |
|---|---:|---:|
| prefill 512 | 413.6 | 29.0 |
| prefill 4096（多分块，带状掩码） | ~392 | 27.7 |
| decode，短上下文（真实生成） | 21.2 | 14.2 |
| decode，~5K 上下文（真实生成） | ~20 | 11.7 |

MLX 的 decode 数字是真实生成所走的**流水线贪心**路径（设备端 argmax、链式步骤、零逐
token logits 回读 —— 96 token 的生成中主机拷贝为 0）。`--benchmark` 的 decode 模式测的是
逐算子 MLX 路径，它在深上下文时会退到主机注意力循环，不具代表性。在 Apple Silicon 上，
这个模型推荐使用 `--backend ggml_metal`；`--backend mlx` 是接入 MLX 生态的路径（差距在于
它手写的 IQ 量化矩阵乘内核，而不是它的架构）。

### 这台硬件上的 DFlash

在 M5 Pro 上，短上下文时投机对两个引擎都不划算。同一个 54 token 的提示，256 个贪心 token：

| 引擎 | 普通 decode | DFlash decode |
|---|---:|---:|
| llama.cpp（`--spec-type draft-dflash`） | ~22.3 | 8.2（0.37x） |
| TensorSharp（`--draft-model`） | 20.7 | 13.9（0.67x，接受率 70.9%） |

M5 的 GPU 让验证批与草稿模型自身的前向相对普通 token 而言都很昂贵（构建这项功能所用的
CUDA 主机比例正好相反，在那里 DFlash 是 1.3–5 倍的收益）。在这里 TensorSharp 的退化比
llama.cpp 小得多，并且挂上草稿模型之后，自适应调控器能让起草路径保持在它所能达到的最好
水平约 5% 以内 —— 但如果今天在 Apple Silicon 上在意延迟，请用普通 decode。

### 更早的 CUDA 测量（RTX PRO 6000 Blackwell，2026-08-13）

在下文这一轮优化的前一天测得，此后没有重跑（基准机已下线），因此早于那里列出的所有
改动。单张 **NVIDIA RTX PRO 6000 Blackwell Server Edition**（97,887 MiB，
`CUDA_VISIBLE_DEVICES=0`），`Muse-Glimmer-30B-Q8_0.gguf`（27.6 GiB），草稿模型
`dflash-kquant.gguf`（1.5 GiB）；TensorSharp commit `5098e3f`、内置 ggml `8846b79`，
`--backend ggml_cuda`，对手是以相同 CUDA 架构构建的 llama.cpp master `8e7f22b`
（`-b 2048 -ub 2048`）。两侧都是贪心，生成 128 token，每个点重复两次且两个引擎交替执行；
两个引擎 prefill 的是同一段渲染后的提示词（`TensorSharp.Cli --dump-prompt`，token 数用
`llama-tokenize` 核对）。两次重复的均值，tok/s；比值为 TensorSharp / llama.cpp：

| 提示 token 数 | llama.cpp prefill | TS prefill | 比值 | llama.cpp decode | TS decode | 比值 |
|---|---:|---:|---:|---:|---:|---:|
| 60 | 362 | **459** | 1.27x | 34.7 | **35.0** | 1.01x |
| 501 | 927 | **1135** | 1.23x | **36.2** | 34.3 | 0.95x |
| 2050 | 1132 | **1317** | 1.16x | **35.0** | 33.5 | 0.96x |
| 16126 | **1325** | 1249 | 0.94x | **32.2** | 30.9 | 0.96x |
| 32274 | **1303** | 1211 | 0.93x | **32.1** | 29.9 | 0.93x |
| 64575 | **1256** | 1150 | 0.92x | **32.4** | 29.1 | 0.90x |
| 123931 | **1166** | 1073 | 0.92x | **30.7** | 26.6 | 0.86x |

同一批运行上的 DFlash decode（`--draft-model dflash-kquant.gguf --spec-draft 15`，对手是
llama.cpp 的 `-md … --spec-type draft-dflash --spec-draft-n-max 15 -ngld 99`）；括号内是
两次重复的范围（仅在差距大时给出）：

| 提示 token 数 | llama.cpp | TensorSharp | TS，`--spec-pmin 0` |
|---|---:|---:|---:|
| 60 | 45.5 | **50.9** | 43.5 |
| 501 | 117.5 | 164.6（150-179） | **180.3** |
| 2050 | 24.9 | **43.5**（30-57） | 34.7 |
| 16126 | **80.2** | 55.8（37-75） | 33.2 |
| 32274 | **60.7**（43-79） | 33.8（31-36） | 29.9 |
| 64575 | **66.1** | 48.7（34-64） | 49.1 |
| 123931 | **69.0** | 42.3（30-55） | 59.8 |

投机在两个引擎上都要付出 *prefill* 代价，因为草稿模型的编码器也要过一遍提示词
（tok/s，普通 → DFlash）：

| 提示 token 数 | llama.cpp 普通 → DFlash | TensorSharp 普通 → DFlash |
|---|---:|---:|
| 60 | 362 → 203（0.56x） | 459 → 341（0.74x） |
| 501 | 927 → 495（0.53x） | 1135 → 700（0.62x） |
| 2050 | 1132 → 259（0.23x） | 1317 → 703（0.53x） |
| 16126 | 1325 → 988（0.75x） | 1249 → 826（0.66x） |
| 64575 | 1256 → 985（0.78x） | 1150 → 780（0.68x） |
| 123931 | 1166 → 920（0.79x） | 1073 → 742（0.69x） |

读这几张表时有三点限定。四行长上下文是在 CRLF 归一化之前测的，因此在这四个点上
TensorSharp 对同样的文本多 prefill 了 1.2% 的 token（16322 / 32666 / 65359 / 125412）。
TensorSharp DFlash 那些很宽的范围来自成本调控器：在只生成 128 token 的运行里，prefill
之后紧接着的一次测错的探测就会让草稿模型在大半个运行中处于暂停状态（同一提示、同一二进制
的两次 16K 重复分别是 36.7 与 74.8 tok/s）。此外，长提示来自一个高度重复的合成语料；501 token 那一点在两个引擎上的接受率都是 100%，因此它的
DFlash 数字不代表通用的加速比。

两次 16K 重复唯一的差别就是调控器的判定。当时那一版调控器一旦判负就把草稿模型固定暂停
`ParkedProbeInterval = 64` 步；此后调控器已经重做（见[自适应成本调控器](#自适应成本调控器)）。

| 16K 第几次 | 起草 / 接受 | 验证步数 | 暂停步数 | decode |
|---|---|---:|---:|---:|
| 1 | 64 / 48（75%） | 13 | **67** | 36.7 tok/s |
| 2 | 132 / 103（78%） | 22 | 3 | **74.8 tok/s** |

第 1 次在暂停之后的重新探测里测到投机是 **14.0 ms/token，而普通解码是 37.8**，说明当初的
暂停判错了：prefill 之后最初几步投机要为验证批的形状付一次性的建图开销，而探测采样到的
正是这几步。32K、64K、128K 上被暂停的那些重复都有同样的指纹（`drafted` 卡在 64-84）。
若以未被暂停的那次作为稳态，TensorSharp 的融合 DFlash 达到 **16K 时 llama.cpp 的 94%
（74.8 对 79.8）、64K 时 96%（63.6 对 66.5）**。

`--spec-pmin 0` 那一列并非一律更好：它在 501 与 128K 上赢，在 16K 与 32K 上输得很惨 ——
那里接受率从约 75% 掉到 24-42%，而每个被拒绝的行仍然占用一个验证槽位。2K 那一点是
llama.cpp 的异常：它的 DFlash decode（两次都是 24.9 tok/s）低于它自己的普通 decode（35.0），
DFlash prefill 塌了 4.4 倍；这个提示停在文档中间，因此续写比其他尺寸上"问题 + 回答"式的
提示更难预测。

单卡整进程显存峰值，每 2 秒采样一次（MiB）：

| 提示 token 数 | llama.cpp 普通 | TS 普通 | llama.cpp DFlash | TS DFlash |
|---|---:|---:|---:|---:|
| 501 | 28329 | 29655 | 31881 | 29887 |
| 16126 | 28585 | 30567 | 32191 | 34089 |
| 64575 | 29401 | 32003 | 33007 | 35809 |
| 123931 | 30471 | 33787 | 34641 | 37769 |

普通路径上 TensorSharp 比 llama.cpp 多占 1.3-3.3 GB，加载草稿模型后大约多 3 GB。

这批运行的输出一致性（贪心验证在浮点近平局之外复现普通贪心的输出，见第 3 节）：

* TensorSharp 是**确定性的**：每个配置与自己的重复运行逐字节一致。
* TensorSharp 普通 vs TensorSharp DFlash：在 60 / 501 / 2050 / 16126 上完全一致，
  在 32274 上分叉。
* llama.cpp 普通 vs llama.cpp DFlash：除 2050 外处处一致。
* 跨引擎对比时，两条续写在前 127-636 个字符内一致，之后分开：同样的权重上不同的内核与
  不同的归约顺序。

方法说明。每个上下文都按 llama.cpp → TensorSharp → llama.cpp DFlash → TensorSharp DFlash
的顺序执行，因为先跑完一个引擎的整条阶梯会让另一个偏低。整个测试期间 GPU 一直报告
`HW Power Brake Slowdown: Active`（2280-2347 MHz，功耗 180-270 W、上限 450 W，温度 28-42 C），
这是主机层面的功率制动，对两个引擎一视同仁；大约每二十次运行会有一次在 prefill 和 decode
上同时慢约 40%，且没有任何频率或温度上的痕迹，因此在那台机器上对单次重复的差值要保持怀疑。

## 6. 张量并行

`--tp 2` 在 GGML CUDA / Vulkan 后端上把模型切到两张 GPU。对 30B 来说 2 就是上限：
它只有 **2 个 KV 头**，而本仓库中没有任何模型会在 `num_kv_heads < tp` 时复制 KV 头。

| 权重 | 切分方式 |
|---|---|
| `attn_q` / `attn_k` / `attn_v` / `attn_gate` | 列并行（按头） |
| `ffn_gate_up` | 列并行，**按段** —— 融合后的 `[gate\|up]` 的两半各自独立切分 |
| `attn_output` / `ffn_down` | 行并行 → AllReduce |
| 每层的四个 norm、`attn_q_norm`、`attn_k_norm` | 复制（QK norm 是逐头的 `[headDim]` 向量；Q norm 还携带折叠进去的 `qk_scale_factor`） |
| `output_norm`、`token_embd`、`output` | 复制；尾部在 rank 0 上执行 |

注意力输出门控与 Q 一起列并行，并在行并行 `o_proj` **之前**、在每个 rank 的区域
**内部**施加。两个 AllReduce 点都落在原始矩阵乘的输出上，也就是 1e-8 post-norm
**之前** —— RMSNorm 是非线性的，在它之后归约会产生看似通顺但错误的输出。

`TSGgml_MuseGlimmerModelForward` 接收一对 `tp_degree` / `tp_plan_out`：在 TP 模式下
它为每个 rank 构建图并返回 `TpRankPlan` 而不是直接执行，由驱动在段边界带着集合通信
运行所有 rank。

在 2× RTX PRO 4000 Blackwell 24 GB（PCIe）上测量，prefill 512 / decode 64，三次取最好
—— 这是迄今唯一测过 TP 的主机：

| 模型 | | prefill tok/s | decode tok/s | GPU 0 | GPU 1 |
|---|---|---|---|---|---|
| 30B-UD-IQ2_XXS（10.2 GB） | `--tp 1` | 1171 | 40.2 | 9178 MB | — |
| 30B-UD-IQ2_XXS | `--tp 2` | **1569**（1.34×） | **63.2**（1.57×） | 5115 MB | 4063 MB |
| 30B-Q8_0（28.2 GB） | `--tp 2` | 1691 | 34.3 | 15474 MB | 12748 MB |

`--tp 2` 在重复运行间逐字节一致，并且与 `--tp 1` 的贪心续写在前 468 / 500 个字符上
一致，之后在一个无害的改述点分叉（行并行部分和以不同顺序求和）。Q8_0 在那台机器上没有
单卡行 —— 28.2 GB 装不进一张 24 GB 的卡。

DFlash 投机解码只走单卡路径：`--tp N` > 1 下配置的草稿模型会被拒绝挂载。CLI 会打印警告并按标准解码
服务；服务端则拒绝启动（退出码 2），因为在服务端无法启用的显式 `--draft-model` 属于致命错误——去掉该参数或
不用 `--tp` 运行即可。KV 块页面在
`--tp` 下同样可用（快照会逐层遍历各 rank 的缓存），因此 `--tp` 下的多轮复用与单卡相同。

## 7. 环境变量

旧模型的开关（`TS_MUSE_GLIMMER_PREFILL_CHUNK`、`TS_MUSE_GLIMMER_SWA_RING`、`TS_MUSE_GLIMMER_SWA_ROWS`、
`TS_MUSE_GLIMMER_LAYER_TRACE` 及其 `_POS` / `_N` / `_DIR`、`TS_MUSE_GLIMMER_VENC_TRACE`、`TS_MUSE_GLIMMER_MLX_STAGE_PROFILE`
以及 `TS_MLX_KV_MATERIALIZE_INTERVAL`）已随旧模型一并移除：共享解码运行时自行决定环和提示步的大小（见下文）；设置其中
任何一个，CLI 和服务器都会在启动时报错，并说明应改用什么（跟踪类开关改用探针 `eng/validation/MuseGlimmerKvGrowProbe`
和 `TS_GGML_NODE_PROFILE`）。

| 变量 | 作用 |
|---|---|
| `TS_PREFILL_CHUNK` | `ForwardRefill` 的提示分块大小（默认 2048）；滑动窗口环上的一个分块仍按每序列最多 512 行的提示步运行（MLX 与直接 CUDA 上为 1024 行） |
| `TS_MLX_EVAL_EVERY_N_LAYERS` | MLX 层边界 `async_eval` 的间隔（运行时默认值） |
| `TS_DFLASH_*` | 共享 DFlash 草稿器的参数（见[投机解码](../speculative_decoding.md)） |
| `TS_MUSE_GLIMMER_SUFFIX_DRAFT` | `0` = 单个请求不再用后缀提议取代草稿模型的块（见第 3 节；在单个 `ggml_cuda` 或直接 CUDA 设备上默认开启） |
| `TS_KV_FATTN_COPY` | `0` = 从不物化填充后的 KV 窗口（会复现 ggml-cuda flash-attention **vec** 故障）；`force` = 总是物化 |
| `TS_GGML_CPU_THREADS` | 共享 ggml CPU 后端提示线程池的线程数，单独设置时也是解码线程池的线程数（默认：全部物理核；在有性能核与能效核的 Apple CPU 上为全部物理核减一，解码步为减二，即 `TS_GGML_CPU_DECODE_THREADS`：见[环境变量矩阵](../env_var_feature_matrix_zh-cn.md)） |
