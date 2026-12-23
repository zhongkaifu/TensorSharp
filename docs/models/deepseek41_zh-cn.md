# DeepSeek V4.1 Flash（`deepseek41`）

> **多 GPU 模式选择：** 整层放置使用 `--layer-split N`，张量并行使用 `--tp N`，两者同时使用即混合放置（`--layer-split S --tp R`：S 个 stage，每个 R 个 rank），适用于多设备后端。两者都未配置时默认单设备。加上 `--tp-node-id` 与 `--tp-peers` 可跨节点运行；多节点的按层切分、张量并行与混合放置只在 `ggml_cuda` 上运行。Direct `--backend cuda` 的多节点按层切分已随 Direct CUDA 引擎移除。见[多 GPU 与多节点](#多-gpu-与多节点)与[多节点推理](../multi-node-inference.md)（英文）。

[← 返回模型索引](README_zh-cn.md) | [English](deepseek41.md)

TensorSharp 在**共享解码器运行时**上运行 DeepSeek V4.1（`DeepSeek41RuntimeModel`，见
[统一执行](../design/unified-execution.md)，英文）。一个图程序涵盖文本、视觉、DSpark 推测解码、
按层切分、张量并行、主机专家、多节点放置、KV 复用与并发请求，并由每个后端的图执行器运行：

- `ggml_cuda`、`ggml_metal`、`ggml_vulkan` 与 `ggml_cpu`；
- `mlx`；
- `cuda`（CUDA 图执行器）；
- `cpu`（托管执行器）。

设计、各阶段门槛以及与旧引擎的对比测量记录在
[DeepSeek V4.1 统一运行时设计](../design/deepseek-unified.md)（英文）。V4.1 以前运行的引擎已在
S11 阶段（2026-12）移除：原生整模型 ggml 计算图、Direct CUDA 引擎与纯 C# 执行器；它们的选项与
环境变量也随之移除（见[环境变量](#环境变量)）。

[1214 预设](#运行-1214-预设)已在 A40 上用 `ggml_cuda` 和 `ggml_vulkan` 实测。
[1017 测量](#真实权重测量)使用了不同的量化和工作负载。各后端所用的合成夹具与固定参考输出见[验证](#验证)。

[官方模型](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)声明的架构是
`DeepseekV41ForCausalLM`。它的文本网络有 40 层、hidden size 5120、64 个 query head
（每个 512 个分量）、384 个路由专家 top-6、一个共享专家，专家中间维为 2304，声明的
上下文长度为 1,048,576 token。V4.1 与 DeepSeek V4 的差异会影响每一次前向，把 GGUF 的架构名
改成 `deepseek4` 是无效的。TensorSharp 已于 2026-12-04 移除 DeepSeek V4（`deepseek4`）支持：
`deepseek4` GGUF 在加载时会被拒绝，V4.1 是 TensorSharp 提供服务的 DeepSeek 家族。


## 运行 1214 预设

从仓库根目录使用 [DeepSeek V4.1 Flash 预设](../../config/deepseek-v4.1-flash.json)：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --config config/deepseek-v4.1-flash.json
```

预设锁定七个含 Q5_K Engram 的 `UD-Q2_K_XL` 分片、`mmproj-BF16.gguf` 和同版 Q8_0 DSpark 草稿器。
完整下载约 344 GB。已核实文件标识、配置解析及 GGUF 文件头。
以下两组服务端测量使用 1214 权重，并将部分专家放在主机上。

- [四张 A40，`ggml_cuda`](https://github.com/zhongkaifu/TensorSharp/pull/494)（未修改的 ggml `bb877c0c`）。
  在上述命令后加 `--tp 4` 时，40 层中有 18 层的专家留在主机上。测试覆盖短提示、8K 提示、四个并发请求、
  一次图像检查与 DSpark 起草。在这台机器上的五轮对比中，`--layer-split 4` 的解码速度高于 `--tp 4`。
- [单张 A40，`ggml_vulkan`](https://github.com/zhongkaifu/TensorSharp/pull/497)（第四轮，未修改的 ggml v1.3.0 `1b7fc2e`）。
  测试使用已有的路由统计和 31.2 GB 的显存专家层，覆盖短文本、8K 提示以及四个并发的 8K 提示。
  早期的似然对比未在 v1.3.0 上重跑。

这些记录仅覆盖上述设置。视频、完整的声明上下文长度和跨物理主机的性能仍待验证。

## 下载修复后的 Q2_K/Q5_K 检查点

如需复现早期十分片版的测量，请使用
[smalinin/DeepSeek-V4.1-Flash-GGUF](https://huggingface.co/smalinin/DeepSeek-V4.1-Flash-GGUF/tree/d1de55c19f95172c882906cc83c0e55932d26a63/Q2_K-Q5)
的 `Q2_K-Q5/`，固定 revision 为 `d1de55c19f95172c882906cc83c0e55932d26a63`。
十个分片放在同一目录，并把第一个分片交给 TensorSharp。文件共 **335,382,014,624 字节
（312.349 GiB）**：主干与专家混合使用 Q2_K/Q3_K，Engram 表为 Q5_K，80 个 mHC
矩阵保留 F32，四个 Engram 门控张量保留 BF16。

原始 `vcruz305` 七分片 Q2_K 把这 84 个敏感张量也量化成了 Q2_K，因此不再推荐用于
质量验证。[发布者的修复报告](https://huggingface.co/smalinin/DeepSeek-V4.1-Flash-GGUF/blob/2c525d63b9ba5319185c93637f00d70fea55b44f/Q2_K/Q2_REPAIR_REPORT.md)
说明了受影响的张量。给旧分片补充 Engram 元数据不能修复张量精度。

已检查修复版全部 1,046 个张量的名称与形状、敏感张量的存储类型，以及分词器/Engram
元数据的一致性。下载的十个分片均已通过完整文件 SHA-256 校验。在 S11 阶段移除的原生引擎上，`ggml_cuda`
`--layer-split 2` 与实验性路由专家 TP（`--tp 2`）的有限普通/DSpark
HTTP 检查均已通过。四个服务各完成三个文本检查与一个图像 OCR/颜色检查，均以 EOS
结束并正常退出。另行进行的普通/DSpark 文本与图像配对检查，在两种模式下均逐一匹配全部
24 个 token ID 与 `max_tokens` 结束原因，DSpark 实际参与解码且进程正常退出。这些有限
续写与 HTTP 的 EOS 检查分开记录。两个图像配对中 DSpark 都更慢。简短的重复文本预热对照
也已完成：每种模式一次预热、三次计时，每对输入 69 token、输出 24 token，token ID 与
结束原因完全一致，DSpark 实际参与解码且进程正常退出。
**这些小样本、受磁盘换页限制的检查不构成通用质量、性能、提速、跨节点执行或完整模型 TP 验证。**
这套文件尚未在运行时上测量。本地证据保存在
`docs/validation/model-matrix-20260927/deepseek41/`（不提交）。每次重新下载仍须按下方
哈希校验文件。

**GGUF 已包含 Engram。** TensorSharp 直接读取 GGUF 元数据中的 token 映射、哈希乘数、
桶质数与偏移以及 padding ID，并使用同一检查点中的 Engram 权重张量。文本推理无需生成
Engram、无需单独的 Engram 文件，也无需另行下载分词器或配置文件。

加载器会对照 Engram 张量维度校验内嵌布局，并拒绝缺失或无效的常量；不再回退读取旧的
附属文件，也不再提供 Engram 路径覆盖。Engram 表的设备放置与页预热仍作用于学习到的
权重，不会生成哈希常量。

在存放模型的机器上，从仓库根目录执行：

```bash
python3 -m venv /workspace/dsv41-tools
/workspace/dsv41-tools/bin/python -m pip install huggingface_hub
/workspace/dsv41-tools/bin/hf download smalinin/DeepSeek-V4.1-Flash-GGUF \
  --revision d1de55c19f95172c882906cc83c0e55932d26a63 \
  --include "Q2_K-Q5/DeepSeek-V4.1-Flash-EngramQ5-Q2_K-*.gguf" \
  --local-dir /workspace/models/deepseek41-q2-q5
```

`hf download` 会保留 `Q2_K-Q5/` 子目录。推理前须校验每个完整文件；以下 SHA-256
来自固定 revision 的发布者 LFS 标识。此操作会读取全部 312.349 GiB，请在计时测试之外执行：

```bash
(cd /workspace/models/deepseek41-q2-q5/Q2_K-Q5 && sha256sum --check - <<'SHA256'
8126b49dfcfde02cb3db24b6f98d56b031f0a34eaca2509fc7b2b9d362cf0ac8  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00001-of-00010.gguf
22bb293aee509a348ce32a739e006fa41f2348c6bcfafa3be76a3ee079eadf96  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00002-of-00010.gguf
db894848b4f14d42c39e18faa907c737cd4850f2fcb9deff9d5ebd86f580aaf7  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00003-of-00010.gguf
655a3400f2c092d6e3c11b8b18bf319b29563e59b960337115266574321953e3  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00004-of-00010.gguf
4b9378c6819d1130517e8719026b34e5257f1f73bd1d50cf6f30243982100bac  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00005-of-00010.gguf
04f161084d82032c65247c02e6169784a757be7db9e068b0baba6833125b6bb8  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00006-of-00010.gguf
b1b1bf3cfbbc7388ce49b5ced69c42a13c7c5c5d3d609ac86902897a08d3c88a  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00007-of-00010.gguf
fae7f35123ae3557034a541507bb9fc24fb62c2e16ff8441c32e8e0477743d5d  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00008-of-00010.gguf
781fd69e9dd17c09676865830523a2d077a97544d6a004429aab95d2570f8534  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00009-of-00010.gguf
fa5affb1f971cd6e7effad5684b73780472b486a46330cd7c5776f87c38fea97  DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00010-of-00010.gguf
SHA256
)
```

任一哈希不匹配时不要继续推理。`eng/dsv41-verify-download.py` 是原七分片布局的历史
校验器，不能校验这套十分片文件。两张 Q5_K Engram 表共约 125.889 GiB；在 RAM 限额
57.74 GiB 的主机上，即使不计 CPU 专家也无法全部驻留。此类主机上
两张表保持主机映射、按需调页，请记录分页开销。CPU 专家
卸载层数须依据实际设备容量选择，同时为可选草稿器与视觉编码器预留空间。

**历史基准的来源：** [验证报告](../deepseek41_validation.md)中的早期结果与整文件 SHA-256 记录
`docs/validation/deepseek41/checkpoint-sha256.json`（本地验证记录，未提交到 Git）对应
原 `vcruz305` 发布的 revision `8e0c4de3cb6519bfc11ed69dc87184b457a57bb5` 及其旧版
第一个分片。较晚的七分片示例使用 `58d8ac86298fdf85a2440defee08b1abcad32e45`；
旧 Q4_K_M 的放置记录也须单独看待。保留的历史启动命令指向这些旧文件，而非修复版。
不能把它们的哈希、246.35 GiB 大小、约 60 GiB Engram 预热、质量结果或吞吐率归给
Q2_K-Q5。每次新验证都须记录 revision 与全部分片哈希。

## Unsloth 的 DeepSeek-V4.1-Flash-1017 GGUF

[unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/60ad3651641b5c97679c807e064ab1d7a3ca1455)
为 llama.cpp 打包了 1017 检查点。TensorSharp 在每个后端上按发布原样加载
已验证的 `UD-IQ2_XXS` 文件；其布局与上文有四处不同，均由加载器处理：

- Engram 表是一个张量 `per_layer_token_embd.weight`（Q5_K，独占一个分片），由
  `deepseek41.ple.*` 元数据描述。加载器把它切成逐层的表，并像 `engram.py` 一样，
  用 token 映射压缩原始的 `engram.pad_token_id`。
- `blk.N.engram_gate.weight` 存的是 Engram 的 `q_weight * k_weight` 乘积，这也是参考
  实现使用这两个权重的唯一方式。
- DSpark 草稿器 `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` 是 `dflash` 文件。它的几何
  参数来自自身的 `dflash.*` 键；噪声 token 与 Markov 秩在目标模型带有
  `deepseek41.dspark.*` 元数据时（unsloth 的 1017 分片）取自目标，否则像 llama.cpp
  一样取自草稿器自己的 `tokenizer.ggml.mask_token_id` 与 `markov_w1` 的行数。因此它也能
  与不记录草稿器的 V4.1 目标（如 `EngramQ5-Q2_K` 分片）一起加载。与目标的
  `deepseek41.dspark.*` 记录不符的草稿器会被拒绝。
- 视觉塔以 llama.cpp 的 `mmproj-BF16.gguf` / `mmproj-F16.gguf`（`clip`，projector
  `deepseek41v`）发布，`--mmproj` 可直接加载；图像 token 的路由偏置取自文本分片
  （`blk.N.exp_probs_b_vl.bias`）。

完整的 1017 `UD-IQ2_XXS` 文件已在运行时的 `ggml_cuda` 上运行过（见[真实权重测量](#真实权重测量)），
其他量化版本需要单独验证。修订 `60ad3651…` 的 `UD-Q4_K_XL` 含 Engram 类型 43，当时测试所用的
未修改 ggml（`3612c0af…`）不支持该类型，实际加载失败；详见[验证报告](../deepseek41_validation.md)。

每次调用只传一个 `--include` 模式（`hf` 2.2.0 在一次调用中给多个模式时只匹配到了
根目录文件）：

```bash
REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF
REV=60ad3651641b5c97679c807e064ab1d7a3ca1455
DIR=/workspace/DeepSeek-V4.1-Flash-1017-GGUF
for pattern in "UD-IQ2_XXS/*" dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf mmproj-BF16.gguf; do
  hf download $REPO --revision $REV --include "$pattern" --local-dir $DIR
done
(cd $DIR && sha256sum --check - <<'SHA256'
22ad51c224e499883c1a753ad35719af44c296bbc8bcb9c931de6bdf950fa3aa  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf
6880d0483490504a530b72686d79c92daa46e58ca5b71763bbfa3778d8a6131a  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00002-of-00006.gguf
04b3ec7947255efaf789da77557da9180e93128948644828798d07b8a6e7a60a  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00003-of-00006.gguf
318762f39cd7ebf03e3d7b30feaf938fab0464a9c2d6c0e0e99fc030bbfcd820  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00004-of-00006.gguf
34fa48fbe2237b1b71a4f18a04bbe10946f6b1c76b7bbff21c76da630da677b6  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00005-of-00006.gguf
406103485a7a7193337adee38b7178d3b636940aaa3ca033bc91e0d3687e3031  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00006-of-00006.gguf
6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a  dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
9a1ef7c40d0d702c7ed8c5f863f60abae64091387ba3fce0ad19ce9beeda3bf9  mmproj-BF16.gguf
SHA256
)
```

`mmproj-F16.gguf`（`dad8ad13f1d9a25757e121592d7b4f8ca83620d1172048004998b7c0b964b18e`）
同样可以加载；其矩阵会转换回 BF16，除落入 F16 次正规数范围的权重外都是精确的。
UD-IQ2_XXS 分片共 300.5 GB，其中 Q5_K Engram 表占 125.9 GiB。在 46 GB 的 A40 上，
这张表无法驻留显存，保持主机映射，运行时在加载后用并行读取预热它，因此主机（或容器）内存上限
应能容纳它。启动命令见[运行](#运行)。

## 准备可选的视觉伴随文件

使用 unsloth 的 1017 GGUF 时无需准备：`--mmproj mmproj-BF16.gguf` 对图像的编码与用官方
1017 检查点准备的伴随文件逐位相同（`mmproj-F16.gguf` 因 F16 对约 0.02% 权重的舍入而略有
差异）。下面的伴随文件用于不带视觉塔的转换。
smalinin 发布的 GGUF 转换过程丢掉了视觉塔、aligner、可学习的图像分隔符以及逐层的视觉路由
偏置。官方发布把约 970 MB 的视觉/aligner 权重放在一个独立分片里，因此可以在不下载
原始文本权重的情况下准备它们：

```bash
/workspace/dsv41-tools/bin/python -m pip install numpy==2.0.2 gguf
/workspace/dsv41-tools/bin/python eng/dsv41-prepare-vision.py \
  /workspace/models/deepseek41-q2-q5/Q2_K-Q5 \
  --parent-model /workspace/models/deepseek41-q2-q5/Q2_K-Q5/DeepSeek-V4.1-Flash-EngramQ5-Q2_K-00001-of-00010.gguf \
  --repository deepseek-ai/DeepSeek-V4.1-Flash \
  --revision dba1be0a40aa45a94ad051997016db3960a90277
```

它会在文本分片旁边生成 `deepseek41.vision.gguf` 与
`deepseek41.vision.json`。`--parent-model` 提供 GGUF 的分词器指纹；分词器一致时，
已有的视觉伴随文件仍然兼容。
该脚本下载独立的视觉分片，以及分隔符/路由张量所需的少量字节范围，并保留 BF16/F32
存储。它会用 LFS 的 SHA-256 校验完整的独立视觉分片，并记录分隔符/路由权重各自的
范围哈希；它不会下载或校验完整的原始文本分片。
伴随文件溯源记录 `docs/validation/deepseek41/vision-companion.json`（本地验证记录，未提交到 Git）
包含全部 306 个张量、来源 revision、字节范围与输出摘要。
加载器在挂载前会检查父模型的分词器指纹与模型维度。要启用图像，在[运行](#运行)中的服务命令
中加上 `--mmproj /workspace/models/deepseek41-q2-q5/Q2_K-Q5/deepseek41.vision.gguf`。
没有挂载伴随文件时，图像能力保持关闭。

视觉塔在模型自己的执行器上作为一个图程序运行，适用于每个后端：注意力以 F32 按 query 分块计算，
分数预算为 1 GiB，而不是一整个分数矩阵；伴随文件的 patch 权重为 BF16 时做 BF16 舍入；伴随文件要求
F32 乘积时，`ggml_cuda` 使用 TensorSharp 自己的全 F32 乘积。使用 1017 的 `mmproj-BF16` 时，
图像行在 `ggml_metal` 与 `ggml_cuda` 上与已移除的原生编码器逐位一致；`ggml_cpu`、`mlx` 与
`ggml_vulkan`（旧编码器根本无法在 Vulkan 上运行）保持在旧编码器各后端之间的差异范围内。
旧编码器的开关随之移除：`TS_DSV41_VISION_BF16_GEMM`、`TS_DSV41_VISION_FA` 与
`TS_DSV41_VISION_TRACE_DIR`。

编码器使用 32 层双向 transformer、二维旋转位置、带 padding 的 3×3 空间 merge，以及
两层 projector。它输出完整的图像 span，包括可学习的起止标记与逐行的 newline embedding。
图像 token 使用视觉 MoE 偏置，抑制 Engram 注入，并在图像 span 处打断 Engram 的 n-gram。
图文混排的 span 可以跨越提示分块边界；带图像的调用不做 YOCO 回放。视频帧走同一条图像路径。

图像检查使用 1017 `UD-IQ2_XXS` 与 `mmproj-BF16`，`ggml_cuda --layer-split 4`，贪心解码，
六张服务端图像各发送两次：

- 运行时回答了全部 12 个请求；
- 在已移除引擎能回答的 10 个请求上，运行时的文本与其一致；
- 已移除引擎在一张 1900x1100 图表上耗尽设备内存，运行时回答了它；
- 视觉塔在 stage 0 的设备上预留 4.0 GB。

官方配置没有提供音频解码器。V4.1 会拒绝带音频的请求（包括图像+音频的混合请求），
而不是忽略音频。Chat Completions、Responses 与 Web UI 都返回 HTTP 400。
OpenAI 解析器在读取音频负载之前就拒绝音频部分（包括缺失或格式错误的音频），因此后续
的音频附件不会把先前已上传的图像留在半途状态。

OpenAI chat 端点接受包含 base64 图像 data URI 的 `image_url` 部分，支持多张图像以及
历史轮次中的图像。它的 V4.1 `video_url` 扩展会通过既有的视频解码器对 base64 的 MP4、
WebM 或 MOV 采样。例如，消息的 content 数组里可以包含：

```json
{"type":"video_url","video_url":{"url":"data:video/mp4;base64,...","fps":1,"max_frames":3}}
```

每个采样帧成为一个图像 span，并带上以帧序号除以探测到的帧率算出的源时间（秒）。
对可变帧率的片段，时间标签是近似值。
帧保持原始顺序；这是抽帧，不是原生的时序编码器。`fps` 必须大于 0 且不超过 60，
`max_frames` 取 1–64。默认值取自 `VIDEO_SAMPLE_FPS` 与正的 `VIDEO_MAX_FRAMES`，
否则为 1 fps 与 16 帧。超过上限的帧会在整个片段上均匀采样。远程 HTTP 图像/视频 URL
不会被拉取，请发送 data URI。对 V4.1 而言，`/v1/chat/completions`（`image_url`）与
`/v1/responses`（`input_image`）都会在开始流式输出或写入任何图像之前，以 HTTP 400
拒绝远程或格式错误的图像 URL 以及无效/空的图像 base64。
合法的图像 data URI 保持既有的解码与上传路径。展开所有图像之后，文本上下文预算依然
适用。
无论流式还是非流式请求，对远程图像 URL、格式错误的图像 base64、以及形状合法或格式
错误的音频部分，都返回 JSON 400 且不产生 SSE。

## 准备可选的 DSpark 伴随文件

V4.1 需要 V4.1 草稿器：即这里准备的 `deepseek41-dspark` 产物，或 unsloth 随 1017 GGUF
发布的 `dflash` 文件（见[Unsloth 的 DeepSeek-V4.1-Flash-1017 GGUF](#unsloth-的-deepseek-v41-flash-1017-gguf)）。
不能使用 V4 草稿模型。以下官方 revision 将 DSpark
放在分片 44–46 中（7,933,129,808 字节），无需下载原始文本模型：

```bash
/workspace/dsv41-tools/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash \
  --revision dba1be0a40aa45a94ad051997016db3960a90277 \
  --include config.json model.safetensors.index.json \
    model-00044-of-00048.safetensors model-00045-of-00048.safetensors \
    model-00046-of-00048.safetensors \
  --local-dir /workspace/models/deepseek41-source/DeepSeek-V4.1-Flash

(cd /workspace/models/deepseek41-source/DeepSeek-V4.1-Flash && sha256sum --check - <<'SHA256'
8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879  config.json
74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8  model.safetensors.index.json
9a6b39fb88a2510487a8efaef77aa7864e8061f6b62c95a0f010e9dd538f3b05  model-00044-of-00048.safetensors
0cc9d5f6ca3a2158ccc63ce2c70c76aeda8177d54913340481af566680329eb5  model-00045-of-00048.safetensors
e625902027b9d23d416f8818c665fab4704e0b96dc1bc778321601b700475a9d  model-00046-of-00048.safetensors
SHA256
)
```

五项校验全部通过后，再转换伴随文件：

```bash
/workspace/dsv41-tools/bin/python -m pip install numpy==2.0.2
mkdir -p /workspace/models/deepseek41-dspark
/workspace/dsv41-tools/bin/python eng/dsv4-dspark-to-gguf.py \
  --checkpoint /workspace/models/deepseek41-source/DeepSeek-V4.1-Flash \
  --expert-type mxfp4 \
  --out /workspace/models/deepseek41-dspark/DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf
```

已审计的转换产物包含 81 个张量（包括三个视觉路由偏置），大小为 7,940,628,416 字节。
来源标识与转换校验已经完成。运行时按目标模型的形状检查两种草稿器布局（这里的 `deepseek41-dspark`
文件与 1017 的 `dflash` 导出），不匹配的会被拒绝并说明原因。其真实权重测量使用 1017 的 `dflash`
草稿器（见[推测解码](#推测解码n-gram-与-dspark)）；这个 MXFP4 转换尚未在运行时上测量。
在使用修复版十个文本分片的启动命令中，加上
`--draft-model /workspace/models/deepseek41-dspark/DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf --spec`。
对比普通解码时仍加载同一伴随文件，改用 `--no-spec`。草稿器运行在输出头所在的 stage，
该 stage 必须容纳所有目标层，草稿器的字节计入该 stage 的平衡；视觉编码器还需要额外空间。

## 运行

新下载请使用 [1214 预设](#运行-1214-预设)。以下服务端命令使用 [1017 文件](#unsloth-的-deepseek-v41-flash-1017-gguf)复现当时的基准设置：

```bash
MAX_CONTEXT=32768 \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --model $DIR/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf \
  --draft-model $DIR/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --backend ggml_cuda --layer-split 4 --n-cpu-moe 2
```

这是 DSpark 测量在四张 46 GB A40 上使用的放置，两层的路由专家放在主机上。加上
`--mmproj $DIR/mmproj-BF16.gguf` 即可处理图像。图像测量使用 `--layer-split 4` 且未加载草稿器；
草稿器与视觉塔同时加载尚未测量。CLI：

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
  --model $DIR/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf \
  --backend ggml_cuda --layer-split 4 --input prompt.txt
```

## 后端

| 后端 | 运行时上的 V4.1 |
|---|---|
| `ggml_cuda` | 预设的默认后端。TensorSharp 自有的 CUDA 节点在融合算子后端上运行 V4.1 的精确 F32 注意力、行不变乘积与宽 top-k；ggml 保持不变。支持本地与多节点的按层切分、TP 与混合放置。 |
| `cuda` | CUDA 图执行器，单设备或本地按层切分。其加载与内存已在四张 A40 上用完整检查点测量（设计记录 S9），服务速度尚未重新测量。 |
| `ggml_metal`、`ggml_vulkan` | 文本、视觉与主机专家。V4.1 自有的图算子在主机专家暂停点之间运行：`ggml_metal` 上为 TensorSharp 的 Metal 内核，`ggml_vulkan` 上在主机运行（见[主机专家](#主机专家)）。已移除的引擎没有 Vulkan 视觉。 |
| `mlx` | 文本、视觉、DSpark 与主机专家。 |
| `ggml_cpu`、`cpu` | 正确性与可移植性通道，不是服务通道：每个 token 在每层从映射的分片中读取 384 个路由专家中的 6 个。`cpu` 不需要原生库。 |

旧的 `TS_DSV41_ALLOW_NON_CUDA_GPU` 开关已不存在；上表中的每个后端都是受支持的运行时通道。

## 多 GPU 与多节点

- **按层切分**（`--layer-split N`）：整层组成的 stage。规划器会权衡每个 stage 的权重、输出头 stage 上
  草稿器的字节，以及主机专家的暂存缓冲区。行、stage carry 与 V4.1 的 stage extra 留在设备上，经一个
  复用的锁页缓冲区传递，从不需要 peer access。四张 A40 上的默认规划为 [0, 12) [12, 22) [22, 31) [31, 40)。
- **张量并行**（`--tp N`）：每个 rank 保留 V4.1 唯一的 K=V 潜在头。分组输出投影按整组切分，不能整除
  组数的并行度会被拒绝。路由专家使用聚合布局，结果与单设备一致。Engram 表在设备上聚合时按行分到各 rank。
  设备放不下全部路由专家时，前面若干层的专家留在主机上，按剩余空间最少的设备规划（rank 0 还要放 DSpark
  草稿器）。每个这样的层在主机上只算一次，由 rank 0 把结果带入各 rank 的求和。`--n-cpu-moe N` 覆盖该规划。
  1214 预设在四张 A40 上用 `--tp 4` 时，40 层中有 18 层的专家留在主机上。
- **混合放置**（`--layer-split S --tp R`）：由张量并行组构成的 stage。
- **多节点**（`--tp-node-id` / `--tp-peers`，仅 `ggml_cuda`）：
  - 按层切分、TP 与混合放置都可跨节点；每个节点以图的方式运行相同的前向调用。
  - 节点边界传递的内容与本地 stage 边界相同；YOCO 在持有其回放层的节点上截断。
  - 加载前各节点先对模型与设置投票。
  - 驱动节点把每个 slot 操作镜像到工作节点，因此多节点服务仍有序列 slot 与前缀复用。
  - 当驱动节点运行最后一个 stage 时，DSpark 可跨多节点按层切分运行；跨多节点 TP 时会被拒绝。
  - 验证方式为一台四 GPU 机器上的两个进程，通过 TCP 回环通信：按层切分、TP 与混合放置的每个
    logit 向量都与同一组 GPU 上的单进程逐位一致。位于不同机器上的节点尚未测量。

跨节点的 `--backend cuda --layer-split N`（Direct CUDA 引擎的分布式 stage）已随该引擎移除。

## 主机专家

`--n-cpu-moe N` 把前 N 层的路由专家放在主机上，`--cpu-moe` 把全部路由专家放在主机上。两者与其他 MoE
家族一样走共享的 MoE 主机路径，并带 V4.1 的截断 SwiGLU；`--cpu-moe-threads` / `TS_CPU_MOE_THREADS`
也以同样方式设置线程池。

在 `ggml_cuda` 上，提示分块会把卸载层的路由专家按专家组流式传到设备，每个 rank 使用一个 512 MiB 暂存缓冲区。
四张 A40 上 `--n-cpu-moe 2` 时，运行时在 512 token 下预填充 400-405 tok/s，2,048 token 下 466-474 tok/s。
在 `ggml_metal` 与 `ggml_vulkan` 上，V4.1 自有的图算子（训练时的缓存舍入与候选筛选的池化，ggml 没有对应算子）
在主机专家暂停点之间的每个切片内运行，与没有暂停点的图相同：在 Metal 队列上排队为 TensorSharp 的内核，
`ggml_vulkan` 上则在主机运行。2026-12-13 之前，这样的图会在第一步失败。

加速器专家分层（tier）对 V4.1 的层与其他 MoE 家族一样生效：每层最常被路由的专家放在设备槽位中（来自路由
画像的固定槽位，统一内存与 `ggml_cuda` 上另有窗口），GPU 计算槽位持有的路由，其余由主机计算。分层与主机内核一样在 SwiGLU
上限处截断 gate 与 up 乘积：在所有 GGML 后端上以 ggml 算子实现；在 `ggml_metal` 上作为 Strata 分层内核与分组
专家 GEMM 的参数，其解码步随后在事件接缝（event seams）上运行。2026-12-13 之前，带截断的层不使用分层，
所有路由都由主机计算。分组专家 GEMM 接受 Q2_0、IQ2_XXS、IQ2_XS 与 IQ1_M 专家
（后三种正是 GSQ-RCO 文件逐层混用的格式），其他格式的提示分块经 ggml 的 `MUL_MAT_ID` 流式计算。
在 `ggml_cuda` 上，窗口由固定槽位以外专家的页锁定主机副本填充。解码步未命中的专家由设备复制进窗口，提示步的则
流式传到设备，所有路由都由设备计算；比某个固定专家更热的窗口专家会取代它的槽位。副本占用主机（或其 cgroup）
可用内存减去其十二分之一（4 到 8 GiB），或由 `TS_HOST_MOE_IO_CACHE_GB` 指定。在 Linux 上，放不下的专家（路由最少的优先）留在模型文件中，
副本成为文件的缓存：解码步把未命中的专家直接从文件读入最久未被路由的副本，同时在后台读取下一层可能未命中的专家
（`TS_MOE_TIER_PREFETCH`）。其他系统上窗口仍需要每个专家的副本。有窗口时不需要路由画像；但有专家留在文件中时，
由画像决定留下哪些。层切分让每个 stage 在自己的设备上分层，提示步每个序列
最多 4,096 行，而不是 512 行。两张 A40、100 GB 主机内存、1214 GSQ-RCO `IQ2_XXS`（123 GiB 路由专家）、
`--layer-split 2`：解码 13.4-13.8 -> 31-34 tok/s，预填充在 2,000 token 下约 220 -> 460-575 tok/s，8,000 token 下
690-750 tok/s。RTX PRO 6000 Blackwell 的两个 24 GB MIG 分区、62 GB 主机内存、同一文件（中位数，改动前两次、改动后四次）：解码
3.5-4.2 -> 17.9-19.0 tok/s，首 token 时间在 2,000 token 提示下 30.5 -> 4.1 秒，8,000 token 下 119 -> 11.0 秒。
`--tp 2` 在那里也能加载该文件，但解码只有 4.0-4.7 tok/s：请用 `--layer-split`。

在有张量核心的 NVIDIA 设备上，这些提示的提速还来自 TensorSharp 自有的两个内核。流式传入的 IQ1_M、IQ2_XXS 与 IQ2_XS
专家在 int8 张量核心上计算；ggml-cuda 没有这样的 IQ1_M 内核，要把专家逐个反量化。IQ1_M 把 token 拆成两个 int8 部分，
比 ggml 更接近精确乘积（`TS_GGML_CUDA_ROUTED_FFN=0` 恢复 ggml 的乘法）。提示的稀疏 MLA 注意力用半精度相乘、F32 累加，每个 F32 因子拆成两个半精度数；4,096 行对 8,192 个键
从 93 毫秒降到 41 毫秒（`TS_GGML_CUDA_MLA_PREFILL_MMA=0` 恢复 F32 内核）。

在 `ggml_metal` 上，专家权重放不进一次加载可锁定的内存时，提示步最多 2,048 行，而不是 512 行；Engram 行用并行 `pread`
从文件读取，不再依靠缺页。48 GB 内存的 M5 Pro、1214 GSQ-RCO `IQ2_XXS-Engram-Q3_K`（SSD 上 222.9 GB），改动前两次的
平均值与改动后六次的中位数：2,000 token 的提示从 25.4 秒降到 6.7 秒，8,000 token 从 96.4 秒降到 25.7 秒，代码、散文与
中文的解码从 8.4-10.1 提高到 13.8-15.6 tok/s。峰值锁定内存约 38.6 GB。在支持 Metal 4 tensor API 的机器（M5）上，提速来自：

- 9 行及以上的提示跨度用分组 GEMM 计算专家，专家放在 3.3 GB 的环形槽位中；本层计算时，下一层可能用到的专家已在读入。
  主机专家缓存缩小到 256 MB，省下的内存都给窗口。
- 解码步以 256 KiB 的小块读取本步未命中的专家和下一层可能未命中的专家（`TS_MOE_TIER_PREFETCH`），因此本步急需的读取
  可以插到预读之前；猜错的专家中还没读的小块直接丢弃。
- GPU 先计算已经就位的专家，同时继续读取缺少的专家，读完再算其余部分。

环形槽位与后两点借鉴自 [Splash](https://github.com/incoai/splash)。

`--tp N` 把主机层的共享专家整个放在 rank 0：GSQ-RCO 文件按块存储它，两个 rank 无法切分。

没有窗口时，独立显卡在路由画像覆盖模型之前保留层计划，并在此期间记录所有层的路由。YOCO 层 20-39 只预填充每次提示
调用的最后 140 个位置，记录的路由远少于层 0-19（1214 UD-Q2_K_XL 上一次加载引擎基准的 text_short 与
prefill_8k：3,636 对 58,734）。画像中路由最多的层达到 20,000 次后，其余每层平均每个路由专家只需 8 次，
因此第二次加载即使用分层；此前要先经过六次保留层计划的加载。

## Engram 表

Engram 表保持检查点自身的量化。能放进设备时，图从量化表中按层聚合行；更大的表保持为主机文件映射，
运行时在加载后用并行读取预热，所选行在主机上读取。1017 的 125.9 GiB Q5_K 表在 A40 上保持主机映射。

多节点运行时每个节点映射同一个文件，不持有 Engram 层的节点不加载该表。已不再有变量选择放置位置：
`TS_DSV41_ENGRAM_DEVICE`、`_WARM`、`_THREADS` 与 `_RANDOM` 均已移除。

## KV 缓存、上下文与 YOCO

- **KV 缓存。** 每个后端上的 KV 缓存都是 F16。`KV_CACHE_DTYPE=q8_0` 与 `q4_0` 会被拒绝，提示中会写明
  DeepSeek V4.1；`f32` 请求按 F16 运行并打印提示。
- **YOCO 有界回放**（默认开启，`TS_DSV41_YOCO_KEEP`，默认 140）：
  - 从第一个 ratio-1 层（40 层中的第 20 层）起，提示调用只计算最后 140 个位置，适用于每个后端，
    这使预填充成为近似计算；`TS_DSV41_YOCO_KEEP=0` 让每层计算所有位置。
  - 带图像的调用、验证窗口与单行步骤始终计算所有行。
  - DSpark 草稿器的目标层在回放层或之前时会关闭 YOCO；1017 草稿器的目标层 37-39 保持开启。
  - 在 1017 上测得（成对 wikitext-2 NLL），YOCO 相对精确预填充使困惑度增加 0.60%。
- **回退。** 回退到某次调用跳过的位置时会重新预填充，而不是复用缓存。

## 推测解码：n-gram 与 DSpark

- **n-gram。** `--spec --spec-type ngram` 无需训练权重即可起草，不加载草稿器也能工作。V4.1 按位置寻址的
  状态（压缩器环与 Engram 历史）在部分拒绝后按位置回退。
- **DSpark。** `--draft-model` 加载 V4.1 草稿器，适用于每个后端。接受两种布局：
  - `deepseek41-dspark`（stage 写作 `mtp.*` 或 `dspark.*`），见[准备可选的 DSpark 伴随文件](#准备可选的-dspark-伴随文件)；
  - 1017 的 llama.cpp `dflash` 导出。

  草稿器作为共享块草稿器运行，以目标家族自己的块作为其 stage，位于输出头所在的 stage（TP 下为其第一个 rank）。
  贪心请求的调度不依赖计时，因此重复发送同一提示会得到相同文本。

使用 1017 `UD-IQ2_XXS` 与其 Q8_0 草稿器，在 `ggml_cuda --layer-split 4 --n-cpu-moe 2` 上测量
（贪心，256 token，服务端门槛 0.35，五个草稿）：

| 提示 | DSpark tok/s（接受率） |
|---|---|
| 代码 | 36.8（0.81） |
| 原文复述 | 35.4（0.85） |
| 随机数字 | 25.6（0.79） |
| 中文 | 24.8（0.68） |
| 散文 | 24.6（0.67） |

同一放置下普通贪心解码为 23.7-24.1 tok/s，代码提示约为 1.5 倍。在已移除引擎自己的 DSpark 文本上做
teacher-forced 对比时，运行时每个提示的接受率与其相差不超过 0.02。

## 服务与 KV 复用

V4.1 与其他运行时家族一样使用共享运行时的 slot、统一步与基数前缀缓存：

- 并发请求共享批量步骤；
- 后续轮次复用已缓存的前缀；
- 前缀检查点文件（格式 8）携带 Engram token 历史与 YOCO 跳过的区间。

在四张 A40 上的 30 个两轮对话中，运行时复用了每个第二轮的前缀，已移除引擎复用了 14 个。四个并发的
约 10K token 提示运行时没有耗尽设备内存。

## 对话、工具与 JSON

V4.1 使用显式 BOS 与 `<｜System｜>` 框架，以及带空格的 DSML 标签，例如
`<｜DSML｜ calls>` 与 `<｜DSML｜ invoke name="tool">`。已移除的 DeepSeek V4 不带空格的 DSML
格式与之不兼容。渲染器处理 system、user、developer、assistant 与 tool 历史；并行工具结果按其
来源调用 ID 重新排序。字符串型工具参数保留空白字符，未完成的 invoke 不会被派发。
在完整的 DSML invoke 内部，解析器还接受在 Q2_K 上观察到的朴素 `<parameter name="...">`
与 `</parameter>` 变体。无法识别或格式错误的参数标记会被拒绝，而不是被转换成空参数
或残缺参数。OpenAI chat 端点在渲染下一轮时会保留传入的工具调用、推理内容与工具结果 ID。

V4.1 的 OpenAI chat 端点用请求级的 DSML 语法约束已声明的工具调用。`tool_choice: "auto"`
让普通回答不受约束，只有在模型开启 calls 块之后才激活。开启思考时，激活还会等到
`</think>` 之后，这样推理中被引用的工具语法不会启动一次调用。`required` 要求必须调用
一个客户端声明的函数；指定函数名则把该次调用限定为该函数。`none` 阻止产生工具调用，
`parallel_tool_calls: false` 把一个 calls 块限制为一次 invoke。内部的 skill 轮次会拿到
全新的语法状态。其他模型系列保持各自既有的策略行为。

工具语法会强制约束已声明的函数名、必填参数、可省略参数、原始类型、原始类型的
enum/const，以及递归定义的对象/数组。它按 schema 顺序发出参数与对象属性。没有声明
属性的嵌套开放对象接受任意 JSON map。对于声明了属性的对象，即使 schema 允许额外键，
生成时也只发出这些声明过的属性。没有声明属性的函数参数 schema 保留"无参函数"的约定。
带类型的 `additionalProperties` schema 不受支持，会被显式拒绝。声明的整数 `enum`/`const`
取值必须是有符号 64 位范围内的 JSON 整数字面量；其他编码或取值在生成之前就被拒绝。
普通数值参数保持既有的 Int64-或-double 解析行为；下文的无损参数保证针对的是字符串，
而不是任意精度的 JSON 数字。
不支持的断言——包括类型联合、schema 组合子、pattern、数值范围与字符串/数组长度限制
——都会在生成之前返回 HTTP 400。这一受支持子集适用于工具参数；JSON 响应 schema 使用
另一套既有的编译器。

普通字符串可以使用训练过的原始 `string="true"` 表示。包含 DSML 保留分隔符的字符串仍可
通过 `string="false"` 加 JSON 字符串来表达：诸如 `\u003c` 这样的 JSON 转义能在不闭合
外围工具标记的前提下保留精确的解码值。当已解析的调用被渲染进后续工具历史时（包括嵌套
JSON 中的字符串与键），同样的保护依然有效。普通历史的格式化保持不变。原始字符串还保留
了 `<param`、`</param`、`<invoke` 与 `</invoke` 这几个标签族，使得写错的工具标签无法把
后续回复整段吞成参数文本。包含这些前缀的字面字符串使用同一套无损 JSON 替代方案；普通
的 XML（如 `<x>`）与比较符号仍是合法的原始文本。严格解析器保持不变。语法测试确立的是
语法与参数往返；完整检查点上的工具选择与准确率单独测量，并保留未加约束时的失败基线。

推理渲染器使用参考实现默认的 effort 50。普通对话会丢弃过去的推理内容；启用工具的对话
则保留。缓存的原始 assistant token 无法覆盖这条历史策略。开启思考时，JSON 语法约束在
`</think>` 之后开始；否则从第一个输出 token 就开始。提示词与解析器测试确立的是格式
兼容性，而不是模型层面的工具选择、推理质量或 JSON 任务准确率。

由于 V4.1 的协议声明了这种延迟触发的语法，Chat Completions 端点允许在开启思考的同时
使用 `response_format`。这个组合要求启用 JSON 语法约束。
若要在一次工具往返之后再请求 JSON 最终答案，请保留工具历史与工具目录，并发送
`tool_choice: "none"`。进行中的工具生成与 `response_format` 仍然互斥。校验只看 assistant
的 content 通道；只有推理内容不算最终答案。
这些工具策略与"思考 + JSON"保证适用于 `/v1/chat/completions`。既有的 `/v1/responses`
接口不支持同样的 V4.1 工具历史往返或"推理加 JSON"组合。

由于 V4.1 会渲染工具声明并解析 DSML 调用，它同样可以使用 skills、代码工具
（`--code-exec`），以及服务端的[子智能体委派](../multi_agent.md)（在 Web UI 对话中默认开启，API 请求用 `multi_agent: true` 要求）。
V4.1 没有发布任何委派相关的实测结果。

对 V4.1 而言，达到 `TS_THINKING_BUDGET` 会发出训练过的 `</think>` token，并在原有
`max_tokens` 限制之内继续写最终答案。当请求的输出额度不少于 512 token 时，默认预算为
75%。额度更小时没有自动的思考预算；显式设置为正的 `TS_THINKING_BUDGET` 仍然生效。
设为 `0` 关闭该预算。收尾 token 本身也占一个输出 token。这一转换有测试覆盖；
完整检查点上的思考工作流记录在[验证报告](../deepseek41_validation.md)中。
在这条 V4.1 策略生效期间，如果推理进入被检测到的循环，重复守卫也会请求同一个正常的
收尾转换。最终答案中的重复仍会停止生成。关闭请求级或调度器级的重复守卫会同时关闭这个
提前转换；取消、EOS 与原有的输出上限仍具有优先级。

## 环境变量

V4.1 读取的变量与其他运行时家族相同。下面是与它相关的几个，每个变量的说明见
[环境变量矩阵](../env_var_feature_matrix_zh-cn.md)。

| 变量 | 对 V4.1 的作用 |
|---|---|
| `TS_DSV41_YOCO_KEEP` | YOCO 有界回放：不设置时保留 140 个位置，`0` 为精确预填充（见[KV 缓存、上下文与 YOCO](#kv-缓存上下文与-yoco)） |
| `KV_CACHE_DTYPE` | `f16`（默认）；`q8_0` / `q4_0` 会被拒绝；`f32` 按 F16 运行并打印提示 |
| `TS_N_CPU_MOE`、`TS_CPU_MOE`、`TS_CPU_MOE_THREADS` | `--n-cpu-moe`、`--cpu-moe` 与 `--cpu-moe-threads` 的环境变量写法（见[主机专家](#主机专家)） |
| `TS_HOST_MOE_PIN*`、`TS_HOST_MOE_IO_CACHE_GB`、`TS_MOE_TIER_STATS` | 共享主机专家路径的锁页、读缓存与分层统计 |
| `TS_RETAINED_FUSED_CACHE_MAX` | 为下一轮保留多少个已结束对话的状态 |
| `TENSORSHARP_LAYER_SPLIT_DRIVER_STAGE` | 多节点按层切分中驱动节点运行哪个 stage |

`TS_BATCHED_FUSED_DECODE` 已不适用于 V4.1：运行时的统一步总是对其 slot 做批处理。

**随 Direct CUDA 上传器一并移除。** `TS_DSV4_LOAD_THREADS`、`TS_DSV4_LOAD_CHUNK_MB` 与 `TS_DSV4_LOAD_STATS` 曾改名为
`TS_LOAD_THREADS`、`TS_LOAD_CHUNK_MB` 与 `TS_LOAD_STATS`，即 Direct CUDA 引擎权重上传器（`CudaWeightArena`）的设置。
GLM-5.3-Flash 迁移的 S11 阶段删除了该上传器及其最后的使用者 GLM 直连 CUDA 引擎，因此这六个名称现在都会在启动时停止主机：
共享解码运行时的加载器自行决定读取方式。

**已移除。** 这些变量随已移除的引擎一起删除。设置其中任何一个都会让服务端或 CLI 在启动时以
`<NAME> was removed: <advice> Unset it.` 停止（`TensorSharp.Runtime/RemovedCliFlags.cs` 中的
`RemovedEnvironmentVariables`）。

- 预填充与线程：`TS_DSV4_UBATCH`、`TS_DSV4_THREADS`。
- 诊断：`TS_DSV4_PERF`、`TS_DSV4_NODE_DUMP`、`TS_DSV4_NODE_DUMP_LIMIT`、`TS_DSV41_TRACE_DIR`、
  `TS_DSV4_CPU_TRACE_DIR`、`TS_DSV4_CPU_TRACE_NT`、`TS_DSV4_CPU_DEBUG`、`TS_DSV4_CUDA_TRACE_DIR`、
  `TS_DSV4_CUDA_DEBUG`、`TS_DSV4_CUDA_SYNCDBG`、`TS_DSV41_VISION_TRACE_DIR`。
- 设备内存与图缓存：`TS_DSV4_VRAM_RESERVE_MB`、`TS_DSV4_GRAPH_CACHE`、`TS_DSV4_GRAPH_CACHE_HEADROOM_MB`。
- 内核与路径选择：`TS_DSV4_FUSED`、`TS_DSV4_FA`、`TS_DSV4_GATHER`、`TS_DSV41_SPARSE_FA`、
  `TS_DSV41_COMPACT_RAW_GATHER`、`TS_DSV41_MQA_DECODE`、`TS_DSV41_VISION_BF16_GEMM`、`TS_DSV41_VISION_FA`。
- 放置与主机通道：`TS_DSV41_ALLOW_NON_CUDA_GPU`、`TS_DSV41_KV_MIRRORS`、`TS_DSV41_TP_HOST_TOKENS`、
  `TS_DSV41_HOST_LANE`、`TS_DSV41_LOOKAHEAD`。
- 检查点与保留：`TS_DSV41_REWIND_CHECKPOINT`、`TS_DSV41_RETAINED_CACHE_MB`。
- Engram：`TS_DSV41_ENGRAM_DEVICE`、`TS_DSV41_ENGRAM_WARM`、`TS_DSV41_ENGRAM_THREADS`、`TS_DSV41_ENGRAM_RANDOM`。
- I/O 与加载：`TS_DSV4_MMAP`、`TS_DSV4_MLOCK`、`TS_DSV4_SPINPOOL`、`TS_DSV4_BUFFER_SHARDS`、
  `TS_DSV4_LOAD_CONTIGUOUS`、`TS_DSV4_LOAD_DROP_CACHE`、`TS_DSV4_WARM_PREAD`、`TS_DSV4_MOE_MMAP`。
  共享加载器最多用 16 个连续读取线程，并在加载放不进主机限额时自动丢弃已上传部分的页缓存。
- `TS_DSV4_SELECT_KEYS` 与 `TS_DSV4_GEMV_BLOCK`：带键的 MoE 选择与块 GEMV 始终开启，因为它们背后只剩更慢的路径。

已移除的 eng 工具选项会以退出码 2 拒绝：`--runtime`（`eng/TeacherForcedNll`、`eng/DsparkTeacherForced`）、
`--deepseek-runtime`（`eng/StageHandOffProbe`）与 `--family`（`eng/validation/DeepSeek41DistributedProbe`）。

## 验证

合成测试套件在测试主机拥有的每个后端通道上运行：

| 测试类 | 覆盖内容 |
|---|---|
| `DeepSeek41RuntimeConformanceTests` | V4.1 服务契约声明的每个机制各一个测试 |
| `DeepSeek41RuntimeGoldensTests` | 每个通道冻结的输出（文本、回退、按层切分），精确与 YOCO 两种 |
| `DeepSeekRuntimeServingTests` | 批量 slot、连续批处理、前缀缓存与检查点文件 |
| `DeepSeekRuntimeDsparkTests` | DSpark 等于普通贪心、拒绝不留痕迹、带截断 SwiGLU 的主机专家与专家分层 |
| `DeepSeekRuntimeTensorParallelTests` | TP、按层切分与混合放置对照单设备 |
| `DeepSeek41VisionRuntimeTests` | 视觉塔的行与图像回答 |
| `DeepSeekRuntimeDecodeAdvanceTests` | 推进已保留图的 decode 步骤等于重新追踪的步骤 |
| `DeepSeekDirectCudaPathTests` | Direct `cuda` 通道运行哪些内核，以及其 decode 步骤是否回放 |
| `MultiNodeGraphPipelineTests` | 多节点按层切分、TP、混合放置、DSpark 与服务对照单进程 |
| `KvResetGraphReuseTests` | KV 重置保留已缓存的图 |
| `GraphDeepSeekOpsConformanceTests` | V4.1 的图算子在每个执行器上的表现 |
| `Dsv4DenseRowInvarianceTests` | 共享稠密内核的行不变性 |

## 真实权重测量

1214 测试见[运行 1214 预设](#运行-1214-预设)。下表使用 1017 `UD-IQ2_XXS`、`ggml_cuda`、四张无 peer access 的 A40。每个运行时测量都在同一台机器上
与已移除的引擎对照；完整表格见[设计记录](../design/deepseek-unified.md#7-stages)（英文）。

| 检查 | 结果 |
|---|---|
| 质量：wikitext-2 成对 teacher-forced NLL，20 x 4,608 token，YOCO 默认 | `--layer-split 4` ppl 2.6841，已移除引擎 2.6839（比值 1.00006）；`--tp 4` 2.6866（1.00099）；混合 `--layer-split 2 --tp 2` 为 `--layer-split 4` 的 1.00037 |
| `--tp 4` 速度（CLI bench） | pp512 612.8、pp4096 696.7、decode 37.4 tok/s（已移除引擎：697.6 / 977.8 / 36.5） |
| 冷启动后的首个 token，`--layer-split 4` | 21.3 s（就绪 18.8 s），已移除引擎 22.5-24.0 s |
| DSpark，`--layer-split 4 --n-cpu-moe 2` | 见[推测解码](#推测解码n-gram-与-dspark) |
| 图像，`--layer-split 4` | 见[视觉](#准备可选的视觉伴随文件) |

## 当前限制

- 此处的真实权重服务性能对比覆盖 A40 上的 `ggml_cuda` 与 `ggml_vulkan`。
- 使用 1017 检查点时，`--tp 4` 下的预填充低于已移除引擎（512 token 时为 0.88 倍，4,096 token 时为 0.71 倍）。带主机专家
  （`--n-cpu-moe 2`）时 2,048 token 的预填充为其 0.74 倍，受专家从主机到设备的传输速率限制。
- `ggml_metal` 上的主机专家与专家分层只在合成夹具上验证过（`DeepSeekRuntimeDsparkTests`），
  尚未用真实权重验证。
- DSpark 跨多节点 TP 时会被拒绝。多节点只在 `ggml_cuda` 上运行，且只在同一台机器上的多个进程间测试过。
- 音频输入会被拒绝（检查点没有音频解码器）。

## 历史

已移除引擎的测量、剖析与放置研究（2026-09 至 2026-11）作为带日期的记录保留在
[验证报告](../deepseek41_validation.md)（英文）中。它们描述的代码已不存在，其变量与选项也已移除。运行时与这些
引擎的逐阶段对比见[设计记录](../design/deepseek-unified.md)（英文）。
