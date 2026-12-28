# Qwen 3.8 Flash Next（`qwen4exp`）

[← 返回模型索引](README_zh-cn.md) | [English](qwen38-flash-next.md)

> **多节点执行：** `ggml_cuda` 下，在 `--layer-split N` 或 `--tp N` 后加
> `--tp-node-id` 和 `--tp-peers`，其中 N 是每个节点的 GPU 数量。所有节点需使用相同
> 的检查点、构建及数值配置。启动顺序和限制见[多节点指南](../multi-node-inference.md)。
> 下文历史上的单机测量不代表多节点性能。

Qwen3.8-Flash-Next 是一个混合型 MoE：GatedDeltaNet 递归层与全注意力层交错
（其中一部分全注意力层挂在 Qwen Sparse Attention 的 indexer 后面），再加上一个
PLE n-gram 嵌入块、×4 hyper-connection 流以及 512 专家的 MoE。GGUF 架构 id 是
`qwen4exp`。权重：
[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
（每个量化档一个子目录、均为多分片；`--model` 指向 `-00001-of-` 那一片；图像输入
需要匹配的视觉 projector，例如 `mmproj-BF16.gguf` 或 `mmproj-F16.gguf`：CLI 在给出
`--image` 时会从模型旁边自动加载，服务端则需要显式传
`--mmproj`）。

## 推荐预设

| 硬件 | 预设 | 文件 | 实测（2026-11-08） |
| --- | --- | --- | --- |
| Apple Silicon，48 GB | `config/qwen3.8-flash-next.json` | ISTA-DASLab GSQ-RCO `Q2_0`（两个分片，66.4 GB）+ DFlash2 Q4_K_M 草稿模型，`ggml_metal` | M5 Pro：解码 51-94 tok/s，2K-8K token 的提示 1,170-1,200 tok/s，四个请求并发合计 86 tok/s（2026 年 12 月 26 日），Strata 的 12 项正确性检查全部通过 |
| NVIDIA，32 GB 显存 + 约 45 GB 内存 | `config/qwen3.8-flash-next-cuda.json` | 同一 `Q2_0` + 共享 MTP 头，`--backend cuda`（共享运行时运行在 CUDA 图执行器上） | 尚未在运行时上重新测量；已移除的直连 CUDA 引擎在 RTX 5090 上实测：解码 131-250 tok/s，4K / 16K / 100K 提示首 token 1.0 / 4.2 / 30.4 秒 |
| Apple Silicon，UD-Q2_K_XL 文件 | `config/qwen3.8-flash-next-ud-q2_k_xl.json` | UD-Q2_K_XL（四个分片）+ 共享 MTP 头 | M5 Pro：解码约 31 tok/s（之前的预设，用 2026-10-06 上传的文件测得） |

`Q2_0` 文件来自 [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)（固定在 `ed59f920`），草稿模型来自 [incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF)（固定在 `4f5a39be`）；预设会自动下载并校验（sha256）。

## TensorSharp 如何运行它

该模型族由一种实现服务：

- 所有后端（`ggml_metal`、`ggml_cuda`、`ggml_vulkan`、`ggml_cpu`、`cpu` 与 `cuda`）都运行在共享解码运行时（`Qwen4ExpRuntimeModel`）上；`--backend cuda` 上它的图运行在 CUDA 图执行器上（见[在 `--backend cuda` 上服务](#在---backend-cuda-上服务)）。这与 Qwen 3.5 是同一个运行时。模型族只添加自身特有的部分：
  - hyper-connection 流；
  - sigmoid 门控递归；
  - PLE 层，其 n-gram 行从磁盘上的表中读取；
  - QSA：在 indexer 预算内（发布 checkpoint 为 2,051 个 cell）为稠密注意力，超出后按整块选择。
- `--backend mlx` 会被拒绝。

每一步运行为一张图。在 Metal 上，超过 16 行的步骤含有 TensorSharp 自己的节点，与 ggml 的节点共用命令缓冲区：

- GDN 层的整个递推；
- 超连接的读取与写入，以及稠密乘积（具有 Metal 4 tensor API 的 GPU：M5 及更新）；
- 宽窗口上的 QSA 选择注意力。

每个请求各有 slot，因此连续批处理、前缀缓存与张量并行都由共享运行时提供，不是模型族代码。下列能力同样如此：

- `--tp N`：在 `cuda`、`ggml_cuda` 和 `ggml_vulkan` 上运行按 rank 的图。
- `--layer-split N`：按整层划分的 stage，以及多节点流水线。
- 带加速器 tier 的主机专家：独立显存上同样会收集路由 profile，下次加载时把每层最常路由的专家留在显存中。
- 投机解码：经 `--draft-model mtp-*.gguf` 使用共享 MTP 头，或使用 DFlash2 drafter。

`--tp T --layer-split P` 运行运行时的混合放置：每个整层阶段在自己的 T 个设备上以按 rank 的计算图运行其层（Qwen4ExpRuntimeTests.HybridRankGraphsMatchOneDeviceOnTheManagedCpu，只在模拟设备上覆盖过）。

视觉沿用 Qwen3.5-VL 塔，位置用 (T,H,W) IMRoPE，支持多图与多轮图像会话。

radix 复用可以越过相同的图像或视频 span。slot 的副本携带：

- M-RoPE delta；
- PLE 卷积与 n-gram 历史；
- QSA indexer 缓存；
- 最近若干 cell 的旋转位置。QSA 在块首 cell 的位置上旋转该块的 pooled key，而媒体之后这个位置不等于其 KV 下标。

因此带图像的长会话在超出预算后同样可以做块选择。GDN 递归无法回退，所以只有当新 prompt 恰好扩展已缓存前缀时才复用。

思考模式可以开启或关闭。关闭时，助手轮次以已发布模板输出的闭合空块 `<think>\n\n</think>` 开头。重放历史时也保留这一确切后缀，因此缓存前缀仍能匹配。

已发布的 Qwen4Exp 视觉 patch merger 使用 GELU(erf)，与 block 的 `gelu_pytorch_tanh` 分开（[Transformers v5.16.1 参考实现](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1705)）。TensorSharp 保留 tanh merger，这是所发布 projector 经验证的默认值：

- 交付默认值通过 12/12 项图像检查。
- erf 试验通过 10/12。
- 同一构建的 OCR 对照中，erf 把蓝色 `9364` 识别为 `9334`。

erf 选项已随旧实现移除。见[图像验证指南](../../eng/validation/qwen38-parallel-vision.md)。

**与 `Qwen4ExpModel` 对比**（对照 `main` `032fdf24`，当时仍由它服务），3.6K token prompt：

| 路线 | Prefill | Decode |
|---|---|---|
| `ggml_metal`，M5 Pro，Q2_0 文件 | 3.95-4.15 s 对 3.95-4.23 s | 30.4 对 30.3 tok/s |
| `ggml_cuda`，一张 A40，30 GB tier | 6.09 s 对 6.54 s | 41.3 对 41.4 tok/s |
| `ggml_cuda`，2x A40，`--layer-split 2` | 2.64-2.69 s 对 2.80 s | 51.6 对 51.1 tok/s |

补充说明：

- `ggml_metal` 上输出一致，运行时 wired 内存峰值为 35-36 GB，对 39 GB。
- slot 容量取 256 个 cell 的整数倍。ggml-cuda 只在 key 长度为 256 的倍数时把一个 KV head 的各个 query 合并计算；
  按提示加 `max_tokens` 精确分配的 slot 曾让 layer-split 的 decode 停在 48.4 tok/s：一个 QSA 层的 attention 耗时
  133 us，对 26 us。
- 在两张 A40 上用 55 token 的提示生成 128 个 token 时，运行时的首个 token 在 345-398 ms 到达，对 517 ms，整个回答
  约早 60 ms 完成，但 decode 速率为 54.4 对 57.1 tok/s（尚未解决）。
- `Qwen4ExpModel` 在合成 fixture 上的 golden（`InferenceWeb.Tests/Fixtures/Qwen4ExpLegacy`）约束运行时的数值结果。

### 运行时在 M5 Pro 上的验证，2026-11-30

Apple Silicon 预设（`config/qwen3.8-flash-next.json`：GSQ-RCO `Q2_0` 加 DFlash2 草稿模型，`ggml_metal`），48 GB M5 Pro，ggml `bb877c0c`：

- **质量。** 六个贪心提示（事实、算术、中文、代码、有序列表、3K token 的大海捞针）全部答对，`main` 与本分支输出逐字节相同。经服务端（`eng/qwen38-engine-bench.py`）：短对话、JSON object 与 schema、单个与并行工具调用、多轮（每轮缓存 2.8-3.0K token，后续轮 TTFT 0.42-0.66 s）、长生成以及 2 / 4 路并发均通过；图像用例两次中有一次把 7319 读成 7219；`quality_tasks` 失败，即 2-bit 模型已知的求和错误。
- **服务端速度**，专家层固定为 22.4 GB（`TS_MOE_HOT_TIER_GB`，覆盖 93% 的已记录路由）：长生成 decode 代码 55-67 tok/s、散文 36-41、复述段落 26-30；4.86K token 提示的首 token 5.4-5.7 s；2 路并发合计 36-39 tok/s，4 路 43-47（已移除的引擎 2026-11-09 测得 55-56）。`main` 测得相同结果。
- **专家层大小取决于加载时 macOS 能给出的内存。** 只有 24.4 GB 时（其他工作留下 7 GB 压缩内存），规划器保留 11.2 GB 专家、覆盖 74% 路由，4 路并发为 34-38 tok/s。
- **`--benchmark`**（512 token 提示，128 个固定 token，无草稿模型）：794 / 38.4 tok/s。llama.cpp master `77783978` 在相同文件上 `llama-bench --n-cpu-moe 32`（随机 token，路由不同）：318 / 26.8。
- **经符号链接访问的模型**（Hugging Face 快照、由链接组成的目录）曾按链接本身计算大小：路由档案的标识把两个分片记为 262 字节，加载因而只用窗口专家槽（decode 29 对 33 tok/s，needle 提示 4.8 对 3.2 s）。模型文件现在穿过链接计算大小（`ModelFileLength`）。
- `--backend mlx` 仍然拒绝：66 GB 文件放在 48 GB 的 Mac 上，且索引器、超连接与 n-gram 表都没有 MLX kernel。
- **2026 年 12 月 26 日**，同一预设、同一台 Mac，`0e0c7deee` -> 本版本，经服务端取 3 次的中位数，每次启动都有完整的路由档案（16,220 个专家，22.4 GB）：0.5K / 2K / 8K token 的提示 744 / 974 / 1,001 -> 903 / 1,174 / 1,201 tok/s；decode 代码 / 散文 / 中文 / 改写 80 / 50 / 45 / 67 -> 94 / 54 / 51 / 91 tok/s；1 / 2 / 4 路并发合计 75 / 66 / 49 -> 92 / 78 / 86 tok/s。没有档案、所有槽按需填充时，本版本早 3.6 秒就绪，在这些提示上一样快。
- **长请求之后的并发（已修复）。** 刚启动的服务端 4 路并发合计 66-69 tok/s，同一进程跑过 4K token 提示和长回答之后降到 49-51（2 路：57 -> 42）。2026-11-09 的代码（已移除的引擎）两种情况都是 63。二分查找定位到引起它的提交：Qwen-VL 视觉塔加载时的预热（0abb5235，2026-11-23）让投影器权重一直绑定在 GPU 上，这 1.4 GB 常驻（wired）内存是纯文本服务端从未用过的，它占用了主机专家读取所用的内存。现在当语言模型从主机内存提供专家时，视觉塔跳过预热，并在每个请求的图片编码完成后释放设备副本：4 路并发刚启动时 66.0，跑过图片、4K token 提示和长回答之后 67.3（2 路 56.8 与 55.6）；第一张图片的首 token 0.87 s，有预热时为 1.06-1.16 s。`--mmproj none` 测得相同结果（65.8 / 68.6）。之后多个序列共用 6 行 verify，而不是 8 行（`Qwen4ExpRuntimeModel.ExpertVerifyRowBudget`；四个及以上一起普通解码）：4 路刚启动 82.0、之后 81.6（2 路 57.3 与 55.1）；预设基准 2 路合计 43-50 tok/s，4 路 63-64（上文为 36-39 与 43-47）。

### 在 A40 上的验证，2026-11-30

NVIDIA 预设（`config/qwen3.8-flash-next-cuda.json`：同样的 `Q2_0` 分片加 MTP 头，`--backend cuda`），单张 A40 48 GB（sm_86，CUDA 13.2），50 GB 主机内存，ggml `bb877c0c`，`eng/qwen38-engine-bench.py`，每项两次：

- **速度。** 长生成 decode 代码 141-151 tok/s、散文 107-117、复述 103-110；4.86K token 提示首 token 1.84-1.94 s，之后 105 tok/s；18.7K 提示 7.4-7.5 s，之后 109-116。2 路并发合计 93-101 tok/s，4 路 135-144。llama.cpp master `77783978` 在同一第一分片上（`llama-bench -fa 1`，无投机解码）：1,654 / 74.0 tok/s。
- **并发。** 两路合计只与单路相当是模型本身的代价，不是性能回归：每个 verify 行都路由到 512 个专家中自己的 10 个，所以一步的耗时与行数大致成正比（单序列 4 行窗口 19.5 ms 得 2.6 个 token，两个序列共 8 行 31.7 ms 得 4.4 个）。被运行时取代的直连 CUDA 引擎（main `038fb303`，其 GGML 库不带 CUDA 构建）在同样的提示上单路 101 tok/s、2 路 93、4 路 139；运行时为 99、109、158。现在多个序列共用 6 行 verify，而不是 8 行（`Qwen4ExpRuntimeModel.ExpertVerifyRowBudget`：两个序列各 3 行，三个各 2 行，四个及以上一起普通解码）：2 路 118 tok/s，4 路 162（预设基准为 102-104 与 142-143），跑过 4K 与 16K 提示之后不变。
- **质量。** 短对话、JSON、工具调用、多轮（每轮缓存 2.9-3.0K token）、长生成与并发用例均通过，并发答案全部正确；`quality_tasks` 与 Mac 上一样因 2-bit 模型的求和错误而失败。

> **历史章节。** 下文描述 GGML 后端的带日期章节记录的是 `Qwen4ExpModel`，它已于 2026-11-13 移除，包括其 token span、arena、保留 holder、单 token verify 行 kernel 与专家缓存。其 GGML 专属开关随之移除（verify 行 kernel 与行提交、arena decode、QSA 池缓存与稀疏注意力、显式按层切分、PLE 预取、Metal 融合、erf 视觉 merger 与保留缓存预算），专家缓存的 `TS_HOST_MOE_EXPERT_CACHE_*` 以及调试 dump 也一并移除；下文按作用描述这些开关。现在设置这些开关会让服务端或 CLI 在启动时报错退出并给出移除说明。`--backend cuda` 过去加载的直连 CUDA 引擎（`Qwen4ExpCudaModel`，即 Q4e kernel）随后也已移除，其开关现在同样会让服务端或 CLI 在启动时报错退出。
> 不带日期的章节描述运行时的行为；其中引用的 2026-11-13 之前的数据测于已移除的实现。

## 工具调用与 Agent 工作流

`qwen4exp` 通过 Qwen ChatML 输出解析器返回结构化工具调用。支持 `<tool_call>`
内的 JSON 与 `<function=...><parameter=...>` 格式，以及流式分片和思考模式。
调用方工具以带调用 ID 的 OpenAI `tool_calls` 返回，结束原因是 `tool_calls`；
配置启用后，内置技能与代码工具由服务端 Agent 循环执行。

XML 参数按工具声明的 schema 解析：字符串 `123`、`true` 与 JSON 源码不会变成
数字、布尔值或对象。解析器仅移除两侧各一个格式换行，保留源码缩进与额外空行；
参数或 JSON 字符串内的 `</tool_call>` 不会提前结束调用。不完整的参数或函数不会
成为可执行调用；EOS 时已有完整正文、仅缺外层结束标记的恢复行为保持不变。

使用 `--skills-dir` 启用技能目录，`--skills-allow-exec` 启用技能脚本，
`--code-exec` 启用工作区文件与 shell 工具；编辑工具为 `apply_patch`。
执行与沙箱配置见 [Agent Skills](../agent_skills.md)。

由于该系列会渲染工具声明并带有这个解析器，它在服务端也可以使用
[子智能体委派](../multi_agent.md)（在 Web UI 对话中默认开启，API 请求用 `multi_agent: true` 要求；与 skills 和 `--code-exec` 无关）。
`--no-multi-agent`（或 Web UI 请求中的 `multi_agent: false`）可将其关闭；CLI 没有子智能体。
该系列没有发布任何委派相关的实测结果。

可复用验证脚本：`eng/validation/validate-qwen38-tool-calls.py` 检查通用 API 的
流式/非流式、思考开/关与工具结果回传；`validate-release-agent-workflows.py`
配合 `eng/validation/fixtures/skills` 检查技能发现、读取、脚本、shell、代码生成
与读取/编辑/运行。`verify-agent-code-artifacts.py` 对最终源码使用额外输入独立执行。
若验证服务器显式关闭沙箱，两个执行验证脚本需传 `--sandbox-off`，报告只证明功能
执行成功，不证明沙箱隔离。完整命令见[英文版](qwen38-flash-next.md#tool-calling-and-agent-workflows)。

2026-09-19 使用提供的 UD-IQ4_XS 模型，在三张 NVIDIA A40 上验证
（`ggml_cuda`，按 15/16/17 层切分，关闭 MTP）；构建使用未修改的 upstream ggml
`456172ec733a135778adcd32d00e576a58232e45`：

- 160 项托管回归测试通过，无失败或跳过。
- 12 项常规通用工具用例全部通过：天气、数字字符串/JSON 源码、多行 Python
  （含尾部换行），分别覆盖流式与思考开/关，并用实际调用 ID 完成工具结果回传。
- 12 项技能/shell/代码工作流所需工具均成功执行；4 份最终生成或编辑的程序用额外
  输入独立执行通过。分离工具调用前的说明文字后，严格最终回答检查为 9/12 通过；
  另外 3 项在正确值外添加反引号或说明，仍记为失败。
- 4 项包含工具标记字面量的压力用例均在调用完成前以 EOS 结束，端到端仍失败；
  完整 XML/JSON 字面量调用已通过解析器回归。日志未暴露最终采样 token 的 ID，
  工具标记 token 本身不属于 EOS。

VM 禁止 user namespace，执行验证显式关闭了沙箱。本轮仅覆盖一种量化与串行请求，
不验证沙箱隔离、MTP、其他设备或性能。完整请求、SSE、产物、构建信息及失败证据保存在
已忽略的 `docs/validation/qwen38-tool-calling/` 目录。

## 视频输入

视频以 OpenAI Chat Completions 的 `video_url` content part 送达模型，内容是 base64 的
MP4、WebM 或 MOV data URI（不会抓取远程 URL）：

```json
{"type":"video_url","video_url":{"url":"data:video/mp4;base64,...","fps":1,"max_frames":8}}
```

`fps`（0 < fps ≤ 60）与 `max_frames`（1–64）可选；默认值取 `VIDEO_SAMPLE_FPS` 与正的
`VIDEO_MAX_FRAMES`，否则为 1 fps 与 16 帧，更长的片段会在全长上均匀采样。服务端把片段解码成
有序的帧，每帧带其源时间（帧序号除以探测到的帧率，变帧率片段为近似值），之后由 Qwen-VL 的
视频布局接手：

- **帧对（temporal pair）。** 视觉塔的 patch embedding 有两个时间切片
  （`v.patch_embd.weight` 与 `.weight.1`），所以连续帧两两合并，与 Qwen-VL processor 堆叠帧
  的方式完全一致；奇数帧的片段会重复最后一帧补齐最后一对。processor 以 2 fps 采样，所以它合并的
  两帧相隔 0.5 秒；TensorSharp 只在两帧相距不超过 `QwenVideoFrames.MaxPairedFrameGapSeconds`
  （0.575 秒）时才把它们配成一对。更稀疏的帧——默认的 1 fps，或按 `max_frames` 分散到长片段上的
  帧——是不同的画面，因此各自独占一个时间 patch（像静态图一样重复该帧），并保留自己的时间标签。
  把这种帧配对会把它们混在一起：卡片 17、42、86 的三帧 1 fps 片段读成 `["12", "47", "86"]`，
  每帧一个 patch 时读成 `["17", "42", "86"]`。代价是每个采样帧一个 patch，而不是每两帧一个。每一对单独编码（参考实现的视觉塔
  只在一个时间 patch 内做注意力），得到与一张静态帧相同的合并 patch token 数。整段片段按同一个
  视频像素预算（`Qwen35ImageProcessor.VideoMinPixels` / `VideoMaxPixels`）整体缩放，因此同一片段的
  每一对共用一个网格；即使用最小网格也放不进该预算的帧数会被拒绝。
- **提示词布局。** 模板把视频 part 渲染成 `<|vision_start|><|video_pad|><|vision_end|>`，整个外层
  span 会被替换——与 Qwen3-VL processor（transformers v4.57.1 `processing_qwen3_vl.py`）一致，片段外
  不再多包一对分隔符——为每对一个 `<t seconds><|vision_start|><|video_pad|>…<|vision_end|>` 块，
  `t` 是该对的平均源时间（保留一位小数）。由于帧对的标签丢失了两帧各自的时间（且 `max_frames`
  上限可能选中不相邻的帧），这些块之前会有一行文本
  `Sampled video frame times in chronological order: 0, 1, 2 seconds.`，列出全部采样源时间，精确到毫秒（`0.471`，
  而不是按探测帧率算出的 `0.47124812030075186`）；逐对的
  视觉 token 布局不变。一条消息里的两个 `video_url` part 渲染成两段片段。同一条消息里的静态图保留
  各自的 `<|image_pad|>` span，按附件顺序排列。
- **编码缓存。** 帧对的 embedding 以两帧路径加片段尺寸为键缓存，任一帧文件的大小或时间戳变化
  （而不只是较晚那一帧）都会使其失效。
- **位置。** 每一对都像一张静态图那样定位，其 (T, H, W) 坐标从该对所处的运行位置起算——这
  就是 Qwen3-VL `get_rope_index` 把视频网格拆成逐对条目的规则——因此相邻帧对拿到严格递增的
  时间轴 M-RoPE id，中间的时间标签文本推进位置流，片段之后的文本从最后一对的网格之后继续。
  QSA indexer 的位置历史、MTP 草稿追赶以及片段之后的旋转/cache gap 记录的都是同一套坐标，
  所以投机解码与保留前缀和目标模型一致。

它不是什么：帧是采样得到的，不是由时间编码器解码；帧时间是采样到的源时间，而非重新对齐到
2 fps 的流。通过 Web UI 上传的视频帧不带源时间，仍然按静态图处理，每帧一个 span，与以前一样。
完整 checkpoint 的检查是 `benchmarks/engine_comparison/validate_deepseek41_media.py` 的
`video_order` / `video_timestamp` 场景，对象是挂了 `mmproj-BF16.gguf` 的 Qwen3.8 服务。

## 思考预算

开启思考时，思考内容一旦达到 `TS_THINKING_BUDGET`（`max_tokens` 不小于 512 时默认为其 75%），服务端和交互式 CLI 都会闭合思考块，答案随后在原 `max_tokens` 内生成。`</think>` 是单个训练过的 token（248069），宿主会先写入 Qwen 官方发布的交接句（"Considering the limited time by the user, I have to give the solution based on the thinking directly now."）。2026-09-29 之前该系列没有闭合 token，思考达到预算的轮次会以**空答案**结束（`finish_reason` 为 `thinking_budget`）：在 4x A40（`--tp 4` 与 `--layer-split 4`）上以 `max_tokens` 2000 运行四个并发的三轮会话，通过 0/4，失败的都是空答案轮次。加入交接句后，同样的 `--tp 4` 运行通过 4/4：交接句闭合了四个轮次，每一轮都有答案，每个会话都复用了上一轮（第 3 轮复用 1591-3509 个提示 token 中的 1564-3482 个）。

## 连续批处理

并发请求运行在共享运行时的逐请求 slot 上（`StandardDecoderModel.Slots.cs`）。一个 slot 就是一个请求的全部解码状态：
各层所在设备上的注意力 K/V 行与 QSA 层的 indexer key（按配置的 KV dtype），以及递归状态（GDN 卷积窗口与 delta
状态；PLE 层另有 PLE 卷积历史、n-gram 历史与最近若干 cell 的旋转位置），外加 M-RoPE delta。单独一个请求在绑定的
slot 上运行单序列计算图；绑定另一个请求只交换引用，不复制字节。批量步骤把所有运行中请求的全部待算行（decode 行与
prompt 分块）打包成一个激活：embedding、norm、投影、hyper-connection 混合器、专家与输出头对所有行只运行一次，注意力、
QSA 选择与递归则按序列在各自的 slot 上运行。`--tp N` 下每个 rank 持有每个 slot 的分片；`--layer-split N` 下每个
stage 持有自己那些层的行与状态。

新 slot 从较小容量起步、按需增长，容量取 256 个 cell 的整数倍，直到上下文上限（ggml-cuda 只在 key 长度为 256 的倍数时
合并一个 KV head 的各个 query）。新请求的 slot 放不下时，它会等待某个运行中的请求结束
（`SequenceSlotUnavailableException`，由调度器重新排队）；单独一个请求总能拿到 slot，前缀缓存会先让出已结束请求的 slot。
`TS_BATCHED_FUSED_DECODE=0` 让每个序列各自前向（轮询），输出不取决于哪些请求共享同一步。开启批处理时，ggml 按行数选择部分
矩阵 kernel，批量步骤的舍入可能与单独请求不同，贪心文本可能在近似平局处分开。

下文带日期的测量所描述的 `Qwen4ExpModel` 逐序列 holder 与融合 decode arena 已随其移除。

可复用检查：[并发文本与请求隔离](../../eng/validation/qwen4exp-concurrent-http.md)，以及
[并发图像内容、附件顺序与历史](../../eng/validation/qwen38-parallel-vision.md)。图像指南包括
固定 revision 的 projector 来源和哈希。生成报告应保留在被忽略的 `docs/validation/` 或
`artifacts/`；失败、跳过或不可用的模型 / 设备场景不计入验证通过。

### 本机 Metal 验证，2026-10-04

> **历史（`Qwen4ExpModel`）。** 这些运行测量的是已移除实现的融合 decode arena，所用原生 probe 已随其删除；数据作为记录保留。

两个指定 checkpoint 均在 Apple M5 Pro、48 GiB 统一内存上实测，上游 ggml 保持未修改，
revision 为 `353b63b439f27ab2cc19dac97ab1681ba6d2d084`。
原生 probe 覆盖宽度 2、3、4，
64 个 teacher-forced decode 步和两次重复。保留的 4,728 条 prefill / decode / 续接对照
均测得 max |Δlogit| = 0，贪心 token 差异为 0；未另行检查原始 logit 的逐位一致性。
合并两次重复后的原生 decode 测量如下：

| Checkpoint | 融合 decode tokens/s | 相对轮询提升 | 交付默认图像检查 |
| --- | ---: | ---: | ---: |
| Base UD-Q2_K_XL | 23.86–25.61 | 17.37–50.77% | 12/12 通过 |
| Uncensored IQ2_XXS | 18.70–26.82 | 15.04–35.36% | 4/12 通过，整套失败 |

匹配的两个并发 HTTP 主题回答和精确 marker，在批量开启与轮询配置间一致，运行日志也记录了
融合执行。两次重复合并后，主题吞吐在 base 上提升 7.01%，uncensored 上提升 8.18%；
uncensored marker 提升 0.71%。Base marker 结果有快有慢：先运行并发且 prefix cache
关闭的对照慢 3.08%；交付构建中先串行、再并发且 prefix cache 开启的一次对照快 11.705%。
后者所有匹配请求都报告 0 个 cached prompt token；运行顺序并不能确立缓存命中或预热的
因果解释。这些测量不能支持一致加速或全场景无回归承诺。

交付的 tanh 默认图像检查复现先前默认路径的全部回答：base 完成 16 轮，uncensored
完成 14 轮；C=1/C=2 的 8 对 base 和 7 对 uncensored 已完成轮次均精确一致。
Uncensored 单图 OCR 把蓝色 `9364` 读成 `9324`，两种附件顺序检查也失败。
它的两个蓝图后续请求因首轮 OCR 错误而未发送，不计入测试通过。并发答案一致因此不等于
图像质量验收通过。两张卡片的 OCR / 颜色 / 顺序 / 历史检查，以及文本相关性和 marker
检查，只覆盖有限的质量范围。

证据保存在被忽略的 `docs/validation/qwen38-parallel/` 和
`artifacts/validation/qwen38-locality-{base,uncensored}-native/`。原生、成对 HTTP 和交付
图像运行的托管构建身份不同；这些阶段的最终原生库保持相同。原生速率不含 HTTP / prefill，
HTTP 速率包含 admission 与 prefill。模型文件超过物理内存，分页、进程 / 缓存状态和短时
测量均限制性能结论。本次结果不覆盖其他设备、CUDA / TP、更广泛的事实或视觉质量、长上下文
性能。图像工具比较拼接后的内容和请求哈希，未验证原始 SSE framing 或 completion ID。

**Prefill 的分块形状仍是独立的数值限制。** 调度器对单独一个请求用
一个大块 prefill（`TS_SCHED_SOLO_PREFILL_CHUNK` 与 `TS_SCHED_MAX_BATCHED_TOKENS` 中较小者），对并发
请求则按步预算分份，而本模型的 logits 可能依赖分块大小。历史 CUDA 检查在 UD-Q2_K_XL、三 GPU 按层切分上用
`benchmarks/ChunkParityProbe` 对一个 19,121 token 的 prompt 实测：重复同样的 4096 分块逐位一致
（max |Δlogit| 为 0）；1024 与 512 token 的分块让 logits 最多偏移 1.3，并在近似平局处翻转贪心解码——
最早在第 9 个输出 token，top-2 差值为 0.002（标题的第一个词）。保持分块形状相同就消除了这一效应：
一个 2,928 token 的 prompt，每个请求都一次 prefill 完（`TS_SCHED_PREFILL_CHUNK=4096`、
`TS_SCHED_MAX_BATCHED_TOKENS=16384`），4 路并发 × 3 轮的输出与单独运行逐字节一致（512 token，12/12）。
这些结果验证的是已移除实现的轮询负载与配置，不能视为运行时批量步骤或所有并发场景的验证。
CUDA 上不承诺 prefill 形状的宽度不变性。

## 保留前缀复用

运行时的 radix 前缀缓存以服务 Qwen 3.5 的方式服务 `qwen4exp`（`StandardDecoderModel.PrefixCache.cs`、
`StandardDecoderModel.Checkpoints.cs`）。该模型含递归层，缓存页不携带运行状态，状态也无法回退：

- 已结束请求的 slot 会**捐赠**给恰好延续它的下一轮，不做拷贝；被其他请求替换的已结束主缓存会被接管为保留 slot。
  slot 携带下一步要读的一切：K/V、QSA indexer 缓存、GDN 状态、PLE 卷积与 n-gram 历史、最近若干 cell 的旋转位置以及
  M-RoPE delta。
- **前缀检查点**在所有会话共享的边界处复制 slot 的行与状态，并克隆进每个从那里开始的新请求；检查点还能写入和读取
  文件，因此之后运行相同权重的进程也能从那里开始。再次发送完全相同的 prompt 时会在其末尾恢复，无需任何 prefill。
- 复用**仅限精确前缀**：部分匹配会重新 prefill。复用可以越过相同的图像或视频 span；媒体内容或 span 边界改变时
  不能使用已有的状态。只有在会话之间共享 prompt 时（`--prefix-cache-isolation shared`，服务端的默认值），才会
  复制其他会话的状态。
- 保留 slot 与检查点使用运行中 slot 剩下的内存；新请求需要空间之前缓存会先驱逐它们。多节点流水线不保留 slot。

证据（合成 fixture，不代表训练模型的验收或性能）：`InferenceWeb.Tests/Qwen4ExpRuntimeTests.cs` 在托管 CPU 与
`ggml_cpu` 上（QSA 稠密与选择两种）、在 `ggml_metal` 与 `ggml_cuda` 上（QSA 稠密）运行前缀缓存一致性脚本（capture、
克隆、donate/return/donate、settle 后克隆与主缓存转换，每一项都与相同 token 的冷启动逐 token 对比，
`PrefixCacheReuseContinuesAsColdRuns*`）。`AnIdenticalPromptResumesAtItsEndOnTheManagedCpu` 重新发送同一 prompt，
分别普通解码以及由 MTP 头从恢复的状态起草。`ShiftedPositionsSelectAsThePlainPrompt*` 与
`MediaPositionsSelectAsTheManagedCpu*` 覆盖旋转位置不等于 KV 下标时（媒体 span 及其后的文本）QSA 的块选择。
`DeferredPrimaryCacheTests` 覆盖缓存的存活主缓存策略。`Qwen4ExpModel` 的保留 holder（`Qwen4ExpModel.RetainedCache.cs`）、
其保留预算与相关测试已随其移除。

## 共享 MTP 头的投机解码

投机解码由共享运行时提供，覆盖该模型族能加载的所有后端（`StandardDecoderModel.Speculative.cs`、
`.BatchedSpeculative.cs`、`.Draft.cs` 与 `.BlockDraft.cs`）。用 `--draft-model` 指定草稿模型即表示开启投机；
`--no-spec` 则不使用它解码。

- **共享 MTP 头**：`--draft-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`（单个 GGUF 文件，在模型加载时挂上），
  即主干之后的一个 NextN 块，读取主干完整的 hyper-connection 流并串接自己的流。该模型族默认每个窗口 3 个草稿、
  置信度门限 0.5（`--spec-draft`、`--spec-pmin`）。`TS_Q4E_MTP_EXPERTS=q2_0` 在加载时重新量化该头的 512 个路由专家
  （2,550 -> 675 MiB），CUDA 预设即如此设置。
- **DFlash2 分块草稿模型**：`--draft-model Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`（Apple Silicon 预设所用）：
  每个窗口最多 6 个草稿，门限 0.5；它读取进入其目标层的残差在各 hyper-connection 流上的均值
  （见 [ggml_metal 上的 DFlash2 草稿模型](#ggml_metal-上的-dflash2-草稿模型2026-11-08)）。
- **n-gram 草稿**：`--spec --spec-type ngram`，不需要文件。

一个 verify 窗口在请求的 slot 上作为一次前向运行，并保留每一行之后的递归状态（GDN、PLE 卷积与 n-gram 历史），
接受数量直接选定被接受前缀的状态，无需第二次前向；注意力只需回退位置。并发请求一起投机：每个请求在自己的草稿状态上
起草（其 slot 中草稿层的行、自己的 DFlash ring），一次前向验证所有请求的窗口。延续捐赠 slot 或检查点的轮次也从
该状态起草。引擎的调速器在投机不划算时暂停它。

在合成 fixture 上（`InferenceWeb.Tests/Qwen4ExpRuntimeTests.cs`：`SpeculationMatchesPlainGreedy*`、
`DFlashSpeculationMatchesPlainGreedy*`），托管 CPU 与 `ggml_metal` 上的投机文本与普通贪心解码完全一致；`ggml_cpu`
与 `ggml_cuda` 上 verify 窗口各行的舍入与单行步骤不同，两条输出可能在近似平局处（1e-2 以内）分开，改选次优 token。

## 超出内存运行

UD-Q2_K_XL 文件共 79.6 GB，分四个分片：28.8 GB 的 n-gram（PLE）表、46.0 GB 的路由专家，以及约
5 GB 的其余部分（下文的实测用的是发布方 2026-10-06 上传的文件，三个分片共 78.9 GB）。每个 token 只读这张表的 16 行，以及每层 512 个专家中的 10 个，因此 TensorSharp
能在放不下这个文件的机器上运行它，按 token 的需要从 SSD 读取这两部分。

- **n-gram 表从不上传，也从不拷贝。** 在 GGML 后端上，它留在 GGUF 内存映射里，带随机访问提示
  （`madvise(MADV_RANDOM)`），每个 token 的 16 行（每行 90 字节）按需并行收集。这正是 llama.cpp
  `--lazy-mode` 背后的思路，llama.cpp 对超过 4 GiB 的张量默认开启它。这类加载每次都会打印：
  `PLE n-gram table: 28.8 GB read on demand from the GGUF mapping (random-access advice).`
  除 `ggml_metal` 外的所有后端都会在加载后于后台把整张表预热进页缓存，
  但仅限主机能留住它的情况：Linux 上，可用空间取 `MemAvailable` 与进程内存 cgroup 余量中的较小者
  （容器的限额，而不是宿主机的）。Linux 上若进程内存能放下该表且还余 6 GB，则改为把它复制进进程内存，因为内存
  cgroup 的页缓存会丢掉已预热的行。大于内存的 Mac 会跳过预热，因为在那里读这张表只会挤掉专家。
  网络文件系统上预热最有用：geesefs 挂载上一行未缓存的读取需要 92–120 ms。
  在 GGML 后端上，同一个后台预热还会读取主机负责的全部路由专家（加速器分层之外的那些，按路由频率从高到低），
  以 cgroup 能缓存的量为限：独立 GPU 上分层之外的每条路由都由主机从映射计算，冷专家会在一次 decode 步骤里
  带来多次存储往返。`TS_HOST_WARM_WAIT=1` 让加载等待预热完成（用于基准测试）。
- **每层的路由专家都在主机接缝处调度，由 GPU 从每层的专家槽位计算。** 在 `ggml_metal` 上
  `--n-cpu-moe` 与 `--cpu-moe` 都未设置时，引擎自行规划放置（与 NInfer 的 Flash Next 专家缓存同一思路，
  落到统一内存上）：
  - *固定槽位* 在整次加载期间保存每层被路由最多的专家，依据 **路由画像** 选出：每个主机接缝统计它路由到的
    专家 id，模型释放时把计数合并进每个模型一个的文件（`~/.cache/tensorsharp/moe-routing/`，
    `TENSORSHARP_MOE_PROFILE_DIR` / `TENSORSHARP_MOE_PROFILE`）。启动时自己运行的部分（内核预热、推测步骤的计时）
    不计入，因为那些词元不来自任何文本。预算按"每字节覆盖最多路由"在各层之间分配，
    默认等于旧方案按整层常驻的 14.4 GB（`TS_MOE_HOT_TIER_GB`）。
  - *窗口槽位*（显式 I/O 预算 `TS_HOST_MOE_IO_CACHE_GB` 的 7/8）按需填充：没有槽位的专家被路由到时，用 `pread`
    直接读进最久未用的槽位（Metal 共享内存，文件以 `F_NOCACHE` 打开）。在 M5 Pro 的 SSD 上，8-16 路并发读取
    可达 13-14 GB/s，而缺页只有 1-3.5 GB/s。
  - 主机只做 id 重映射和读取未命中的专家；GPU 在同一张图里用全 GPU span 自己的 kernel 计算全部 10 条路由。
    没分到槽位的路由（一步宽于窗口时）仍在主机 decode 内核上计算。

  ```
  [moe-offload] qwen4exp (tiered): all 48 layers' routed experts run at a host seam; 48 layers keep their most-routed experts on the accelerator (7659 experts, 14.4 GB of a 14.4 GB budget) covering 67.6% of profiled routes, plus 7466 window slots (14.0 GB) filled on demand.
  ```

  若尚无覆盖该模型的画像，本次加载的所有槽位都是窗口槽位（最近最少使用，没有固定集合），同时由接缝记录画像：
  实测 18.4 / 19.4 / 20.4 tok/s，与有画像的加载相差 3-5%；下一次加载起启用固定槽位。`TS_MOE_HOT_TIER=0` 恢复旧方案（整层常驻末尾若干层）。旧方案浪费内存：常驻的一层要占住全部 512 个
  专家，不论用到与否，还会挤占那些从 SSD 读取专家的层所需的页缓存。
- **Decode** 时，若一步的专家都有槽位，主机不做任何计算。溢出的路由在 TensorSharp 的主机 decode 内核上运行
  （ggml 的 CPU 点积，线程组每层只唤醒一次、算完即休眠；在 Apple 芯片上自旋的线程组会让层间的 GPU 段慢
  1.5-2 倍）。`TS_HOST_MOE_DECODE=0` 让这些路由改走 ggml 图路径。
- **Prefill** 每个分块不超过 2,048 个 token 时，与 decode 一样使用槽位：固定槽位几乎覆盖提示的全部路由，窗口读入
  未命中的专家。更宽的分块把各层用到的专家流式送到 GPU，用 `pread` 直接读进 CPU 可见的暂存内存
  （`TS_HOST_MOE_STREAM_PREAD=0` 改回缺页读入映射再拷贝）。流式路径要先暂存整层，ISTA `Q2_0` 每层约 0.7 GB，
  每个分块约 1.3 s，与分块宽度无关。此前从 65 个 token 起就走流式，每个短提示都要付这笔开销：拆分后，88-473
  token 提示的冷启动 TTFT 从 1.35-1.4 s 降到 0.33-0.76 s，900 / 1,770 token 从 1.76-2.0 / 2.7 s 降到
  1.33-1.55 / 2.55 s；3,500 token 时两条路径持平。`TS_HOST_MOE_TIER_MAX_ROWS` 设置该宽度。没有窗口槽位的分层
  （独立显卡上的分层）拆分到流式传输起点减一行（127）：止于 64 时，65-127 行的跨度既不拆分也不流式，
  每条路由都在主机上计算（见下文“ggml_cuda 上的并发请求”）。提示宽度下槽位和窗口都没接住的路由同样在 GPU 上计算，其专家被显式读入那唯一的暂存
  缓冲区：在主机 decode 内核上（按 8 行一块计算，每块都要重新读取每个溢出专家），Strata 记录型提示的一个 1,024
  token 跨度要 3.2-3.7 s（这种提示的路由远离 profile）。把提示强制切成 1,024 token 的跨度时，Strata 的 4K / 16K
  提示在主机溢出下为 14.4-15.0 / 52.5-54.2 s，GPU 溢出下为 6.8-7.7 / 26.9-27.4 s，整层流式为 7.0-7.7 /
  28.1-29.7 s。
- **`--backend mlx` 会被直接拒绝**：MLX 没有稀疏注意力 indexer、hyper-connection、n-gram 表以及
  IQ2_XS/IQ3_XXS 专家的 kernel。请使用 `ggml_metal`。

以下在这台 Mac 上实测（ggml `353b63b`，未修改），对照同一台机器上的 llama.cpp `a868c3e3`。
llama.cpp 默认把模型全部卸载到 GPU，在这里会失败
（`Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)`）；它的最佳配置是纯 CPU、
12 线程，n-gram 表由它的 lazy 模式按需读取。

| 真实文本：1,818 token 的 prompt，贪心生成 256 个 token | prefill tok/s | decode tok/s |
| --- | --- | --- |
| TensorSharp `ggml_metal`，自动规划的切分 | 109.4-115.5 | 12.8-12.9 |
| llama.cpp `-ngl 0 -t 12` | 20.4-22.4 | 13.00-13.24 |
| llama.cpp `-ngl 0 -t 12 --no-op-offload` | 28.8-31.6 | 11.94-12.48 |

| llama-bench 的方法：随机 token，pp512 / tg128，同一会话 | prefill tok/s | decode tok/s |
| --- | --- | --- |
| TensorSharp `ggml_metal`，自动规划的切分（15 层专家在 GPU 上） | 147.6 | 21.1 |
| TensorSharp `ggml_metal`，`--n-cpu-moe 32`（16 层在 GPU 上） | 153.4 | 21.2 |
| TensorSharp `ggml_metal`，`--n-cpu-moe 30`（18 层） | 183.9 | 20.6 |
| TensorSharp `ggml_metal`，`--n-cpu-moe 28`（20 层） | 171.9 | 20.3 |
| TensorSharp `ggml_metal`，`--n-cpu-moe 26`（22 层） | 80.7 | 19.0 |
| llama.cpp 纯 CPU，`-t 12 -nopo 1` | 50.07 | 22.55 |

GPU 上放 15 到 16 层时 decode 基本持平（21.1-21.2），超过 16 层后每多一层都更慢；到 22 层时留给主机层的
页缓存太小，prefill 随之崩落。同一天更早、并非并排测得的数据：自动规划的切分 137.3 / 19.2，llama.cpp
48.43 / 22.26（两者相隔一个半小时），`--cpu-moe`（GPU 上不放专家）142.3 / 17.5，18 线程的 `ggml_cpu`
46.1 / 16.6，llama.cpp `-ngl 28 -t 12` 36.64 / 20.06。

在真实文本上，TensorSharp 的 prefill 快 3.5-5 倍、decode 持平；在随机 token 上，prefill 约快 3 倍，
decode 落后 6%（21.1 对 22.55）。
在 Metal 上，decode 受限于 ggml-metal 每次 dispatch 的开销（每个 token 约 4,200 次 dispatch，整个 token 为
单张图时 29.4 ms），外加每个主机接缝约 0.19 ms。真实文本还要为不在页缓存里的专家付出缺页的代价，
因此速度取决于这台 Mac 同时在做什么：其他工作让 5 GB 内存处于压缩状态时，同样的运行 decode 为
10.3-11.3 tok/s。TensorAgent 在 48 GB 的 Mac 上提供这个文件
（[应用内实测](../../TensorAgent/README.md#the-macs-own-models)）。

### 从网络存储加载

大于进程内存一半的检查点过去会完全跳过并行的页缓存预热，加载读取的一切都经由串行缺页到达。在 RTX 5090
VM 上实测（GGUF 位于 geesefs（S3 FUSE）挂载，内存 cgroup 93 GB，`ggml_cuda`，有画像的分层）：加载耗时
**505 s**（F32 张量 43 s，稠密权重上传到 GPU 94 s，23.0 GB 的分层通过缺页填充 363 s，约 63 MB/s），
之后第一次回答又卡在冷的主机专家与 PLE 行上。现在：

- 整个检查点超出预算时，加载一次性读取的张量（路由专家以外的一切）仍并行预热：13 s 读完 3.7 GiB。
- 分层的专家在填充槽位前以 32 路并行大块读取：52 s 读完 31.2 GB（分层本身加上读取合并经过的相邻主机专家）。
- PLE 表与主机负责的专家在后台预热（约 125 s 读完 56 GiB）。
- 专家由主机负责时，kernel 预热只 prefill 64 个 token 而不是 2,048 个：2,048 个 token 的虚拟提示几乎会路由到
  每个专家，把 46 GB 的大部分都流式读一遍（在网络存储上要几分钟，之后第一个请求才能开始）。

模型约 70 s 即可就绪（`TS_HOST_WARM_WAIT=1` 时为 202 s）。所有读取都经由每个分片 32 个句柄的池，在读取任何
张量数据之前一次性打开：geesefs 每次 `open()` 都会丢弃该文件的全部页缓存（第二个描述符打开时，一个 64 MB
的范围从完全驻留变为 0，而映射仍然存在），因此自己打开句柄的读取者会把其他人读过的内容扔掉。出于同样的原因，
在一个进程从这类挂载提供服务时，不要从另一个进程（第二个服务器、`dd`、GGUF 查看工具）打开模型文件：那次
打开会丢掉正在服务的进程已经预热的缓存。

### 专家层，2026-11-06

同一台 Mac、同一文件，ggml `57e2c2ca`（未修改），真实文本：一个 CLI 进程里的四个请求（`--input-jsonl`：
一次预热，然后约 50 token 的代码 prompt、约 1,300 token 的文章 prompt、约 30 token 的列表 prompt，各贪心生成
256 个 token）。同一会话内交错重复三次取中位数；路由画像来自另一次 12 个 prompt 的校准运行。

| | decode tok/s，代码 / 文章 / 列表 | TTFT 秒，代码 / 文章 / 列表 |
| --- | --- | --- |
| 之前（整层常驻） | 13.80 / 13.87 / 15.59 | 3.14 / 13.58 / 2.78 |
| 专家层 + 显式读取 | 19.16 / 19.88 / 20.70 | 0.78 / 6.39 / 0.53 |
| 之前，MTP 头 | 14.67 / 11.98 / 16.66 | 5.31 / 13.61 / 3.27 |
| 专家层，MTP 头，精确验证行 | 23.47 / 19.01 / 24.60 | 0.77 / 7.39 / 0.57 |
| 专家层，MTP 头（批量 verify，默认） | 30.87 / 21.31 / 28.31 | 0.75 / 7.03 / 0.56 |
| `config/qwen3.8-flash-next-ud-q2_k_xl.json`（即上一行，使用其采样设置） | 27.00 / 20.62 / 32.72 | 0.80 / 7.96 / 0.53 |

专家层方案用 GPU 的 F32 激活计算专家，而旧方案的 33 个主机层把激活量化为 Q8_K，所以贪心文本可能与之前不同
（此处是文章那个回答，从第 655 个字符起）；当每条路由都有槽位时，专家层与全 GPU span 逐位一致
（`TieredExperts_AnswerAsTheAccelerator_Metal`）。同一文本上的 teacher-forcing 困惑度见 2026-11-06 的报告。

单设备 `ggml_cuda` 也会按当前空闲显存、尚待绑定的浮点权重和缓存、驱动余量及 3 GiB 图工作区
自动规划专家放置；`ggml_cuda` 上本机 `--layer-split N` 的每个 stage 按自己的 GPU 规划。显式 `--n-cpu-moe` /
`--cpu-moe` 优先。本地单阶段张量并行的专家放置见[多 GPU](#多-gpu)。

有覆盖所有层的路由画像时，这一规划使用与 `ggml_metal` 相同的固定槽位，而不是整层常驻：每层把被路由
最多的专家放在显存里（预算即层计划原本给整层的显存），每步其余的路由在主机 decode 内核上计算；独立
显存没有主机可写的窗口槽位。没有这样的画像时保留层计划，同时常驻层的计算图也会记录路由，因此保存的
画像覆盖所有层，之后的加载即可分层。RTX 5090（32 GB，UD-Q2_K_XL，12,245 个专家 / 23.0 GB 放入槽位，
覆盖画像中 85% 的路由，数据全部在内存中）上，普通 decode 实测 51.3 / 50.4 / 45.8 tok/s，层计划为
44.5 / 44.8 / 44.9（代码 / 文章 / 列表）；1,024 个 token 的 teacher-forcing 困惑度为 16.12，层计划为
16.22。起初 MTP 头在那里并不划算：CUDA 用单 token 内核逐行验证（4 行 verify 约 75 ms），部分接受时
需要重新前向，MTP 头还占用 2.8 GB 显存，使槽位降到 20.1 GB，开启后代码和文章分别为 42.2 与 34.2 tok/s。
`TS_MOE_HOT_TIER=0` 保留层计划。

#### CUDA 分层，2026-11-07

同一台 VM 与同一个文件，ggml 未修改，一个 CLI 进程中的四个请求（代码、约 1,300 token 的文章、列表，以及
一个 329 token 的代码编辑回答；其余为 256 个贪心 token）。每次运行都从同一个校准画像的独立副本开始
（`TENSORSHARP_MOE_PROFILE`）：每个进程退出时会把自己的路由合并进画像，共用一个画像的一串运行会把槽位
调到基准提示上（一串运行中，代码的普通 decode 从 42.8 升到 57.5 tok/s）。重复的配置之间相差不超过 1.5 tok/s。

| decode tok/s | 代码 | 文章 | 列表 | 编辑 | 与普通贪心的文本对比 |
| --- | --- | --- | --- | --- | --- |
| 普通 | 52.2 | 52.4 | 47.6 | 43.1 | - |
| 普通，`TS_HOST_MOE_OVERLAP=0` | 49.6 | 49.6 | 45.5 | 41.3 | 一致 |
| MTP，旧回滚 | 49.6 | 39.5 | 47.8 | 52.5 | 四个都不同 |
| MTP，精确验证行 + 行提交（默认） | 60.9 | 49.6 | 58.1 | 53.1 | 代码与编辑一致 |
| MTP，批量验证 | 64.3 | 55.0 | 57.9 | 54.8 | 按设计不精确 |
| 普通，自适应槽位（`TS_MOE_TIER_ADAPT=1`） | 57.1 | 61.4 | 58.8 | 53.3 | 取决于之前的输出 |
| MTP + 自适应槽位 | 62.6 | 56.9 | 60.7 | 57.5 | 取决于之前的输出 |

- **接缝重叠**（默认）：分层接缝先异步启动槽位中路由的图片段，主机同时计算其余路由。逐位一致。
- **设备端行提交**：被接受行的 GDN、conv 与 PLE 状态由一个 ggml 复制图写入，不再恢复状态并重新前向保留的行。
  旧回滚在 CUDA 分层加载上同样不精确。
- **自适应槽位**（需显式开启）：Strata 的自适应专家缓存。每层为每个专家维护衰减的路由计数，每 32 次接缝调用
  把最多两个明显更热的主机端专家复制进最冷的槽位。teacher-forcing 困惑度（2,048 个 token，这些文档的八个
  512 token 窗口）中，槽位承接了 889k 条路由而非 685k，困惑度为 22.90，固定槽位为 23.07。哪些路由在主机上运行
  因此取决于之前生成的内容，重复的请求不一定得到相同的贪心文本；这就是它默认关闭的原因。

**历史：CUDA 选中专家缓存。** `Qwen4ExpModel` 有一个需显式开启的 CUDA 缓存，把选中的路由专家放进紧凑的设备槽位
（Strata 的做法：LRU 淘汰、保存原始 GGUF 字节、调用上游 ggml kernel），由 `TS_HOST_MOE_EXPERT_CACHE_MB` 及其
`_LAYERS`、`_BRIDGE`、`_OUTPUT_BRIDGE`、`_PREFETCH`、`_DIAGNOSTICS` 配套变量控制。它已随该实现移除，A/B 脚本与 probe
也一并删除；现在设置这些变量会让服务端或 CLI 在启动时报错退出。下面的真实模型对比是在它之上测得的。

2026-10-02 在 i7-11800H、32 GiB 内存、16 GiB 显存的 RTX 3080 Laptop GPU
和 CUDA 12.6 上验证了真实 UD-IQ1_M 模型。三个分片均通过发布方 SHA-256 检查，
Hugging Face revision 为 `38bb39ee97821de2c9009abb7e93950eec396e66`；推理使用 NVMe SSD 副本。
TensorSharp 的 ggml `353b63b439f27ab2cc19dac97ab1681ba6d2d084` 保持未修改。
Strata `36fa455e579b23a9c909c2c6fe1bddd9e51cb8ca` 使用其固定的 llama.cpp
`3cf03257f219afbe7334045ff7c6a06ac68c627d`、原始 GGUF 专家、官方专家 profile
和 8 GiB CPU 驻留预算。它将部分稠密投影转换为 BF16，因此不声明跨引擎 logits 逐位一致。

独立语义检查覆盖整数计算、信息提取、Python 函数和 1 至 20 的平方列表。
40 个独立进程均完整生成至 EOS，TensorSharp 与 Strata 的输出 token ID 全部一致。
上下文为 512、F16 KV、关闭思考、标量贪心，不使用 MTP 或后缀草稿。
Strata 的验证器容量设为二，但实际目标窗口均为一行且没有草稿。
TensorSharp 的 8192/9472 MiB 缓存完整最终词表 logits 逐字节一致，
并覆盖每个后续标量层；真实代码案例的自动 CUDA 规划也与显式主机放置一致。

88-token 平方列表以四种引擎/预算各先运行一次，共四轮独立进程。
下表为**中位数（范围）**；TensorSharp 使用 `TS_HOST_MOE_EXPERT_CACHE_MB=9472`
（9.25 GiB 上限）。

| 测量 | TensorSharp | Strata |
|---|---:|---:|
| 引擎报告的 decode tokens/s | 11.09（9.22–14.02） | 10.24（9.37–10.46） |
| 完整进程秒数 | 16.54（14.95–19.31） | 62.15（59.76–66.89） |
| 全设备采样显存峰值，MiB | 14832.5（14831–14842） | 15729（15719–15737） |
| 操作系统工作集峰值，GiB | 19.74（19.66–19.82） | 18.51（18.48–18.53） |

TensorSharp 统计首 token 之后的 87 次 forward，Strata 统计全部 88 次目标运行。
Strata 的 TTFT 包含驻留专家初始化，TensorSharp 不包含模型构建。
完整进程时间包含各引擎加载和输出序列化。未控制操作系统页缓存历史或时钟，
因此这些结果不是冷存储或长期驻留服务的持平证明。所有 prompt 都超过八行，
TensorSharp 使用原有 CPU 专家 prefill，不能把 prompt 耗时差归功于新缓存。
短数学/提取案例的 decode 仍慢于 Strata，大缓存代码案例则更快。
显存采样包含桌面且可能错过瞬时峰值；工作集包含映射页，平方案例中 TensorSharp
主机工作集较高，因此不能声称每一级内存都更少。

另一次 TensorSharp 热代码 A/B（一轮预热、三轮计时）中，直接输入/输出复制为
27.92 tokens/s，仅直接输入为 23.29，完整暂存为 21.97。
所有变体的完整输出 ID 和最终 logits 均一致。预取为 21.43，故继续默认关闭。
该 A/B 不把热 TensorSharp 与新启动 Strata 作比较。CPU 卸载与 CUDA 最终 logits
存在差异（代码案例相对 L2 为 0.09463），虽然 ID 相同，也不声明严格 CPU 数值持平或广泛语言质量。

最终原生二进制（`66e50ad3…`）的 11 个原生测试全部通过且无跳过。
Qwen/MoE 回归通过 CUDA 327 项（跳过 17）和 CPU 319 项（跳过 22）；修改的 Python 工具通过 49 项。
缺少的目标/头部夹具、Metal、QSA 显式开启和不可用的多 GPU 场景不计入通过；
真实 MTP 集成和 TP 类未执行。较广的历史验证脚本仍因 Windows/路径假设、缺失的九月证据
及归档哈希不匹配而失败，未修改模块的失败另行记录。这些检查不能证明真实视觉、长上下文、
困惑度、MTP 或多 GPU 的质量与性能。生成证据留在被忽略的
`docs/validation/qwen38-strata-trained-audit/`、`qwen38-trained-transfer-ab-final/`
及 `strata-qwen38/`；可复用工具和命令位于 `eng/validation/`。

在 CUDA 上，GPU 放不下这个文件时，`--n-cpu-moe` 起同样的作用。在一张 A40（46 GB）上把 12 层的专家
放在主机上，`ggml_cuda` 实测 600 / 30.2 tok/s（随机 token，pp512 / tg128），llama-bench 用
`-ncmoe 12` 为 466.14 / 18.84。

`--backend cuda` 在 CUDA 图执行器上运行共享运行时，与 `ggml_cuda` 一样接受 `--n-cpu-moe` / `--cpu-moe`（主机专家）、
`--tp N`、`--layer-split N` 及其混合。各配置的测量范围见下文。
`--tp` 切分什么、拒绝什么见[多 GPU](#多-gpu)。

**历史：已移除的直连 CUDA 引擎。** 在 2026-11 移除之前，`--backend cuda` 加载自己的直连引擎（`Qwen4ExpCudaModel`）。
它用从 ggml 点积移植来的逐 token kernel 运行 UD-Q2_K_XL 的 IQ2_XS 与 IQ3_XXS 专家（decode 每步一张捕获的 CUDA 图），
prefill 用 tensor-core 与寄存器暂存分组 kernel，也能运行 UD-Q4_K_XL 的 Q5_1 down 投影；它没有主机专家接缝
（`--n-cpu-moe` 只打印警告），并拒绝 `--tp N`。下面的测量都是在该引擎上得到的，尚未在运行时上重做。

两张 A40、热态，同样的 1,818 token prompt 与 256 个贪心 token。TensorSharp 以
`TensorSharp.Server.Host` 加 `--no-multi-agent --no-skills` 运行，每个进程三个请求，每个请求的首行各不相同，
互不复用前缀；llama-server 关闭 `cache_prompt`，回答两个请求。

| 2x A40，`--layer-split 2`（llama.cpp `-ngl 99`） | prefill tok/s | decode tok/s |
| --- | --- | --- |
| TensorSharp `cuda`（已移除的直连引擎） | 1,612-1,613 | 56.85-56.93 |
| TensorSharp `ggml_cuda` | 1,174-1,217 | 52.9-53.1 |
| llama.cpp | 752-963 | 59.04-59.86 |

kernel 刚重新构建后，直接引擎的第一个请求在驱动编译 PTX 期间 prefill 只有 335 tok/s；驱动会缓存
编译结果。随机 token（pp512 / tg128）下，直接引擎实测 1,222.0 / 61.0，`ggml_cuda` 为 410.9 / 43.2；
llama-bench 的双 GPU 运行只有 210.74 / 41.99，远低于同一台机器上 llama-server 的数字，因此应以真实
文本那张表为准。按那张表，TensorSharp 的 prefill 快 1.2-2.1 倍，decode 为 llama.cpp 的 88-90%
（`ggml_cuda`）与 95-96%（直连 `cuda` 引擎）。

### 内存上限，2026-11-07

在 ISTA-DASLab 的 `Q2_0` 文件上与 Strata 对比时暴露了两个失败。这个文件的专家很小，分层计划会把
分给它的每一个字节都用满。

- **放不下的提示词 span。** span 的计算图随长度增长：4K token 的 span 需要 5.1 GB，在 32 GB 显卡上
  专家层占满之后，旁边 3 GiB 的预留装不下。过去 span 会把自己标记为不支持，而 QSA 没有其他路径，
  之后的每个请求都会失败。现在，若提示词 span 的计算图在任何计算发生之前分配失败，就把它拆成两半
  重新 prefill（递归，最小 64 token），普通提示词和 MTP 头的提示词都适用；能放下的长度会成为之后
  提示词 span 的上限，每次减半都会在日志中说明。verify 窗口、图片提示词、张量并行和层切分仍保持
  单个 span。
- **Metal 内存耗尽。** Metal 无法让一次分配失败后继续运行：内存不足的 command buffer 会让后端
  失效。分层计划原本按 Metal 的工作集（48 GB Mac 上为 40.2 GB）来定，而这只是上限，并不是开着
  编辑器和浏览器时 macOS 真正能给出的内存。现在放在加速器上的专家还必须同时满足：不超过 macOS 在
  不压缩任何内存的前提下能给出的量减去 max(7 GB, 内存的 15%)（Strata 的 arena 规则），并且锁定的
  内存总量不超过内存的 65%；窗口槽位只能用分层之后工作集剩下的部分；保留的 KV 也按同样的方式受限。
  在 48 GB Mac 上跑 `Q2_0` 时，这意味着 23-26 GB 的分层（覆盖 97.6-99% 的已记录路由），之前会让
  Metal 内存耗尽的长提示词场景，现在普通模式和 MTP 模式都能通过。
- **分层之外还要放什么。** 计划为临时缓冲预留约 3 GB，但一个 4K token 提示词 span 的 arena 就要
  3-5 GB，每个并发请求的状态（K/V、索引键、递归状态）在 32K 上下文时约 1.1 GB，空闲的图槽位还会保留
  上一次的 arena。Strata 的基准（会思考的 16K token 提示词，之后是四个并发请求）让 48 GB Mac 从 14 GB
  空闲降到 2.2 GB，Metal 内存耗尽。现在：512 MB 及以上的图 arena 如果在释放保留的 arena 之后仍会让空闲
  低于 max(1 GB, 工作集的 1/32)，就会被拒绝，提示词改为分两半处理（`[ts] a 2.89 GB graph arena does not
  fit ...`）；新的并发请求如果状态放不下，就等待某个运行中的请求结束（`SequenceSlotUnavailableException`，
  "The model has no device slot for another concurrent request"）。同样的流程随后完整跑通：引擎基准、
  Strata 的请求包、12/12 sanity、三轮四路并发。

在同一个文件上并排比较（`eng/qwen38-engine-bench.py`，贪心解码，重复 3 次），除了命中缓存的
后续轮次外，Strata（github.com/Niko1221/Strata `146df3c4`）在各项上都更快：

| | 长回答 decode | 4K 提示词 TTFT | 16K 提示词 TTFT |
| --- | --- | --- | --- |
| RTX 5090，Strata（MTP） | 306 tok/s | 0.92 s | 2.75 s |
| RTX 5090，TensorSharp（MTP） | 74 tok/s | 4.17 s | 27.4 s |
| RTX 5090，TensorSharp `--backend cuda`（已移除的直连引擎），普通解码（当天稍后，见下文） | 98 tok/s | 4.24 s | 17.8 s |
| M5 Pro 48 GB，Strata（DFlash2） | 48 tok/s | 6.32 s | 24.4 s |
| M5 Pro 48 GB，TensorSharp（MTP） | 32 tok/s | 16.8 s | 65.3 s |

TensorSharp 在 5090 上的一个 decode token 耗时 11-13 ms：分层 span 中 48 个加速器分段占 8.6-10 ms
（每段一次提交、一次等待；开关 CUDA graph 的差别不到 1 ms），主机专家占 2.3-3.5 ms。Strata 把一个
token 作为一张捕获好的 CUDA graph 运行，在设备上判定命中，未命中的专家由 CPU 线程池就地并行计算。

### ggml_metal 上的 DFlash2 草稿模型，2026-11-08

Strata 在 Mac 上用 DFlash2 起草：一种块草稿模型，一次前向最多提出 7 个 token。TensorSharp 现在在 GGML 后端上也能使用同一个草稿模型：
把 [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF) 的官方 GGUF 作为
`--draft-model` 传入即可；Strata 的 Mac 包用的也是同样的原始权重。

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf --backend ggml_metal \
  --draft-model Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf
```

- **特征。** 草稿模型训练时读取第 5、15、25、35、45 层完成后的输出，每层在四路超连接流上取平均（每个位置 12,800 个浮点数）。token span
  在自己的计算图中算出这些均值，写入投机前向的特征行，因此验证、普通步和提示词分块都会填充草稿模型的环形缓存。草稿模型借用目标模型的
  token 嵌入和 LM 头。
- **默认值。** 每个窗口最多 6 个草稿，在草稿置信度的乘积低于 0.5 处截断（Strata 用 0.7；在这台 Mac 上 0.5 的代码与散文回答为
  47.3 / 30.8 tok/s，0.7 为 46.4 / 28.0）。`--spec-draft`、`--spec-pmin` 可覆盖。不支持 `--tp` 与分布式阶段。
- **提示词现在会进入草稿模型。** 以前块草稿模型在一次普通 prefill 之后才启用（这一捷径本是给不保存上下文的草稿模型准备的），所以它的
  环形缓存里只有回答自己的 token。现在提示词通过投机上下文 prefill（`ISpeculator.ConditionsOnPrompt`）：短回答 13 -> 18 tok/s，
  4K 提示词的回答 30-39 -> 47-51。所有 DFlash 目标模型（Qwen 3.5/3.8、Muse-Glimmer）都受益。
- **按宽度保存验证图。** 只跑一个 span 的 token 为每种宽度（1..8 行）各保存一张持久图；以前共用一张图，窗口宽度一变就重建。若某张图
  写入的行缓冲区已被更宽的窗口扩容，该图会重建而不是重放。
- **逐行状态原地写入。** 验证窗口的 GatedDeltaNet 输出（含每一行的状态）直接分配在提交时读取的缓冲区里，省去每层每行约 3 MB 的复制
  （Mac 上 4 行窗口省下 7 ms GPU 时间）。
- **提示词从分层槽位取专家。** 提示词宽度的批次会把被卸载层路由到的每个专家放进暂存张量。该层分层中已有的专家现在直接从内存中的槽位
  复制，而不是再从文件读取：4K TTFT 12.7 -> 8.9-10.2 s，16K 62-67 -> 47-48 s。字节相同，结果相同。

Mac M5 Pro 48 GB，ISTA `Q2_0`，`ggml_metal`，32K 上下文，`TS_Q4E_HC_Q8=1`，专家分层，与 Strata 对比时相同的客户端（3 次重复；长生成是
一个代码回答、一个散文回答和一次段落复制）：

| 配置 | 短对话 TTFT / decode | 长生成 decode（代码 / 散文回答） | 4K TTFT / decode | 16K TTFT / decode | 通过 |
| --- | --- | --- | --- | --- | --- |
| TensorSharp MTP，之前 | 0.43 s / 18 | 32.2 | 16.8 s / 38 | 65.3 s / 33 | 15/15 |
| TensorSharp DFlash2 Q4_K_M | 0.32-0.35 s / 15-18 | 32.8-33.4（50.1-52.7 / 32.8-33.5） | 8.9-10.2 s / 35-51 | 46.7-47.9 s / 37-45 | 15/15 |
| Strata DFlash2（`--spec 2`，专家流式读取） | 0.56 s / 19 | 47.8（53.7-55.2 / 47.6-48.0） | 6.32 s / 61 | 24.4 s / 61 | 15/15 |

测量后没有收益、已删除的尝试：把所有专家映射到 Metal（`--n-cpu-moe 0`；36-63 tok/s，但 34 GB 专家加上 4K 提示词的缓冲区让 48 GB 的
Mac 上 Metal 内存不足）；把稠密 IQ4_XS 改写为 IQ4_NL 以使用 ggml-metal 的多行内核；关闭投机调度器（governor）。剩下的差距在验证窗口本身：
4 行约 70 ms，其中 63 ms 在 GPU 上，而单行为 39 ms；Strata 每个约 3.6 行的步骤约 55 ms。

超过 4 行的窗口在 Metal 上作为一次批量前向验证（见“验证行使用单 token kernel”），所以 DFlash 的文本可能与普通贪心解码不同。

#### TensorSharp 自有的 Metal 专家内核，2026-11-08

Mac 上 token span 的节点剖析（`TS_GGML_NODE_PROFILE=types`，所有专家映射到 GPU，扣除每节点同步）显示路由专家开销最大：ggml-metal 的
MUL_MAT_ID 为每个（行，路由）对单独读取权重，1 行一步 GPU 时间 6.9 ms（89 GB/s），4 行验证窗口 16.2 ms。现在分层的各层用 Strata 的分组专家
内核（MIT，原样移植到 `TensorSharp.GGML.Native/tsm/`）计算其槽位持有的路由：每个不同槽位的行对窗口里路由到它的所有行只读一次。seam
用它本来就要读取的路由构建分组计划，并在 ggml-metal 自己的命令队列上编码这些内核，因此它们按顺序在两个段之间执行，不需要额外的主机往返。
与 MUL_MAT_ID 相差 1e-6，与双精度参考相差 2e-7（`TsmMoeKernelTests`）。`TS_METAL_MOE=0` 保留 MUL_MAT_ID。

M5 Pro，ISTA `Q2_0`，分层：4 行窗口的专家每层 GPU 时间 0.2 ms（1 行 0.08 ms）；4 行验证一次 69.9 -> 59.8 ms，文本不变。同一客户端，
DFlash2 Q4_K_M，15/15：

| 配置 | 短对话 decode | 长生成 decode（代码 / 散文回答） | 4K TTFT / decode | 16K TTFT / decode |
| --- | --- | --- | --- | --- |
| DFlash2，MUL_MAT_ID | 15-18 | 32.8-33.4（50.1-52.7 / 32.8-33.5） | 8.9-10.2 s / 35-51 | 46.7-47.9 s / 37-45 |
| DFlash2，分组内核 | 15.6-19.0 | 34.8-36.1（53.8-57.0 / 34.9-36.2） | 9.1-10.3 s / 45-49 | 46-48 s / 29-45 |
| Strata DFlash2 | 19 | 47.8（53.7-55.2 / 47.6-48.0） | 6.32 s / 61 | 24.4 s / 61 |

这是 TensorSharp 自有 Metal decode 窗口的第一部分（Strata 的设计：一个窗口一个命令缓冲区，权重原地读取，每层主机的处理通过共享事件完成）；
span 的其余部分仍在 ggml-metal 上运行。

#### 共享事件上的 seam 与 GPU 保活，2026-11-08

分层的一次前向原来在 48 个段的每一段结束时提交并等待：主机醒来、读取路由、编码持有的路由和下一段并提交，期间 GPU 空闲。现在 Metal 上的 seam
像 Strata 的主机回合（`run_graph_seg`）一样通过共享事件交接，且不修改 ggml：各段提前两段排入 ggml-metal 自己的队列
（`ggml_backend_graph_compute_async`），每个 seam 是夹在两段之间的一个 TensorSharp 命令缓冲区：预处理输入（hazard tracking 让它排在写出路由的段之后）、
发信号、等待主机放行、按计划读取网格的分组专家内核，以及下一段读取其输出的合并。主机自旋等待信号，读取路由，计算没有槽位的路由，写入计划后放行 GPU。
内核、顺序和缓冲区都与提交并等待的 seam 相同，所以 logits 逐位一致（`TsmSeams_OnASharedEvent_AnswerAsSubmitAndWait_Metal`，覆盖全部路由被持有、
以及一半专家留给主机两种情况）。`TS_METAL_SEAM_EVENTS=0` 保留每个 seam 提交并等待。

一次握手仍是一个往返：M5 Pro 上安静的 GPU 约 190 us 的 GPU 时间。分层前向运行期间，第二个队列上的短自旋内核让 GPU 保持清醒（Strata 的保活）：
往返降到约 83 us，p90 从 880 降到 475 us。`TS_METAL_KEEPALIVE=0` 关闭它。`TS_METAL_SEAM_PROFILE=1` 按 GPU 时钟打印各段时间和 seam 时间
（其内核与等待主机）；`TS_HOST_MOE_TIMING=3` 现在还打印每次前向分层持有的路由、窗口读取和主机路由数。

M5 Pro，ISTA `Q2_0`，分层，每次前向（`TS_HOST_MOE_TIMING=3`）：

| 前向 | 提交并等待 | 事件 seam | + 保活 | Strata 窗口（`STRATA_METAL_PROFILE=1`） |
| --- | --- | --- | --- | --- |
| 1 行 | 37.7-38.9 ms | 37.0-38.3 ms | 32.8-33.9 ms | 28.1 ms |
| 4 行 | 59.0-64.5 ms | 56.7-62.1 ms | 52.8-59.0 ms | 45.7-46.2 ms |

1 行时 GPU 在 ggml 的段里花 21.9 ms，在 seam 里花 8.6-9.7 ms，其中专家内核 3.7 ms；主机回合 3.2-4.3 ms，主要是 9-13 次约 1.3 MB 的窗口读取。
4 行时主机回合 8-14 ms，有 26-47 次窗口读取以及最多 13 条窗口放不下的路由。普通解码 512 token 的回答 17.3-17.6 s，原来 20.0 s。
把一次窗口读取拆成 64 或 128 KB 的请求更慢（请求和唤醒更多），未保留。Strata 默认的 `STRATA_ROUTE_TAIL_SKIP=7` 会跳过窗口里每行都排在第 7 名
或之后的未命中专家；TensorSharp 计算每条路由。

同一客户端，DFlash2 Q4_K_M，15/15（`df2-seams`）：

| 配置 | 短对话 decode | 长生成 decode（代码 / 散文回答） | 4K TTFT / decode | 16K TTFT / decode |
| --- | --- | --- | --- | --- |
| DFlash2，分组内核 | 15.6-19.0 | 34.8-36.1（53.8-57.0 / 34.9-36.2） | 9.1-10.3 s / 45-49 | 46-48 s / 29-45 |
| DFlash2，事件 seam + 保活 | 18.8-19.8 | 37.8-39.5（56.6-59.6 / 37.9-39.6） | 8.9-10.0 s / 42-56 | 41.6-47.3 s / 38-48 |
| Strata DFlash2 | 19 | 47.8（53.7-55.2 / 47.6-48.0） | 6.32 s / 61 | 24.4 s / 61 |

短回答和代码现在与 Strata 持平或更快。散文在接受率相同的情况下仍落后（TensorSharp 440-478 个草稿接受 298-305 个，Strata 469-501 个接受
314-318 个）：TensorSharp 约 3.9 行的验证窗口约 58 ms，Strata 4 行窗口 46 ms；并且散文回答有 38-59 步草稿器不出草稿。

#### 长上下文 QSA 与专家窗口，2026-11-08

16K 提示之后，1 行前向在 ggml 各段的 GPU 时间为 30.0 ms，短上下文时为 21.9 ms。差值全部来自 QSA 层（逐项关闭计时）：每步重新池化每个块的
indexer key（3.8 ms）、按 cell 的选择（1.1 ms），以及在选择掩码下对窗口里每个 cell 做注意力。三项改动，都用上游 ggml 的算子：

- 每个 QSA 层在步之间保留池化 key（`Q4eSeqStateEntry::aux`），一步只池化其 cell 补全的块。文本的块成员由位置决定。回滚让块变为未完成，直到重新池化；
  原始 key 的其他写入者（上传、并发 decode arena）会让下一步重新池化全部块。每块的计算相同，所以 logits 逐位一致
  （`QsaPooledKeys_KeptBetweenSteps_AnswerAsPoolingEveryBlock_Cpu/_Metal`）。
- 选择掩码由 `ggml_top_k_mask` 生成（一个算子替代对整个窗口的填充、散射和加法），decode 步与验证窗口只注意被选中的 cell
  （`ggml_flash_attn_ext_set_n_kv_max`）。对提示也这样做时，在 M5 Pro 上更慢。
- 统一内存上分层预算的 12% 分给窗口槽位而不是按 profile 排名的固定槽位（`TS_MOE_WINDOW_SHARE`）。窗口跟随当前文本，固定槽位跟随其他提示。

| 前向（M5 Pro，ISTA `Q2_0`，分层） | 之前 | 之后 |
| --- | --- | --- |
| 16K 提示后 1 行，ggml 各段（GPU） | 30.0 ms | 24.7 ms |
| 4 行，短上下文（窗口 0.3 -> 3.1 GB） | 52.8-59.0 ms（窗口读取 26-47 次） | 49.4-51.0 ms（14-19 次） |

同一客户端，DFlash2 Q4_K_M，15/15（`df2-qsa`）：

| 配置 | 短对话 decode | 长生成 decode（代码 / 散文回答） | 4K TTFT / decode | 16K TTFT / decode |
| --- | --- | --- | --- | --- |
| DFlash2，事件 seam + 保活 | 18.8-19.8 | 37.8-39.5（56.6-59.6 / 37.9-39.6） | 8.9-10.0 s / 42-56 | 41.6-47.3 s / 38-48 |
| + QSA 池化 key、稀疏 decode 注意力、窗口比例 | 22.6-24.8 | 42.1-43.4（63.1-69.7 / 42.2-43.5） | 8.9-9.6 s / 50-71 | 42.9-45.4 s / 54-66 |
| Strata DFlash2 | 19 | 47.8（53.7-55.2 / 47.6-48.0） | 6.32 s / 61 | 24.4 s / 61 |

短回答、代码和长上下文解码现在与 Strata 持平或更快；散文约落后 10%。剩下的是读取提示：一个 4096 token 的块在短上下文时计算 8.2 s（16K 时 9.9 s），
其中约 1 s 是在 GPU 计算之前暂存每层的全部专家（`TS_HOST_MOE_TIMING=1`）。

#### Route tail skip（近似，默认开启），2026-11-08

Strata 默认跳过这样的未命中专家：解码或验证窗口中每一行都只以排名 7 或更低路由到它（`STRATA_ROUTE_TAIL_SKIP=7`）。依用户的决定，TensorSharp
现在在加速器专家分层（ggml_metal 与 ggml_cuda）中做同样的事：这样的专家既不读入窗口槽位，也不在主机上计算，其路由不贡献任何值
（`TS_MOE_ROUTE_TAIL_SKIP`，`0` 计算所有路由）。提示规模、分层持有所有专家或持有 90% 以上时不启用（`TS_MOE_TAIL_SKIP_MAX_CACHED`）。结果因此是
近似的：Strata 测得相对精确运行 KL 0.003-0.006，2-3 bit 包上 top-1 一致率约 98%。断言精确结果的一致性测试设置 `TS_MOE_ROUTE_TAIL_SKIP=0`；
`RouteTailSkip_SkipsOnlyMissedLowRankRoutesAtDecode_Metal` 检查只有解码步会跳过、提示保持精确的位、持有所有专家的分层不跳过任何路由。

M5 Pro、ISTA `Q2_0`、DFlash2，两组交替的关/开：每次解码的窗口读取 88-114 -> 33，短对话 22.4-24.6 -> 23.5-25.9 tok/s，长生成 39.8-44.2
（均值 42.1）-> 42.1-44.3（均值 43.4）tok/s。一次解码约 31 ms 中约 26 ms 花在加速器分段上，所以减少读取只带来小幅提升。

#### 读取提示：提前暂存专家、显式读取 PLE 行，2026-11-08

按阶段拆分一个提示块的耗时，可见 GPU 之前有两项主机开销：

- 每个卸载层在其 MoE 图运行前暂存所路由的专家（分层复制与文件读取），每层约 20 ms。提示几乎会路由到每个专家，所以现在在 GPU 运行前一个段时，
  在线程上把下一个卸载层的专家整体暂存，其 MoE 图直接绑定（`TS_HOST_MOE_STAGE_PREFETCH`）。关键路径上的暂存每 30 层从约 600 降到 24 ms。
  只用一个缓冲区，在上一层计算完成后复用：两个缓冲区在 48 GB Mac 上的 16K 提示让 Metal 内存不足。
- PLE n-gram 行（每 token 从 29 GB 表中取 16 行）原来通过映射缺页读取：一个 4096 token 块的 65K 行需要 1.1-3.1 s。现在提示规模的 gather
  在原生 I/O 线程组上每行一次 `pread`，每块 0.52-0.54 s，与 Strata 报告的速度相同。

两者暂存的字节相同，所以 logits 逐位一致（`PromptExpertPrefetch_AnswersAsStagingEachLayer_Metal`、
`PleRows_ReadExplicitly_AnswerAsTheMapping_Metal`）。先按块选择的 QSA（先选约 515 个最佳块，再选其 cell）试过后放弃：没有可测的收益，并且会改变
批量 arena 一致性测试所固定的截断处的并列选择。

| 配置（同一客户端，DFlash2 Q4_K_M，3 次） | 4K TTFT | 16K TTFT |
| --- | --- | --- |
| QSA 池化 key（`df2-qsa`） | 8.9-9.6 s | 42.9-45.4 s |
| + 提前暂存专家、显式读取 PLE（`df2-pf1`） | 8.46-8.81 s | 38.0-38.3 s |
| Strata DFlash2 | 6.32 s | 24.4 s |

剩下的是块的计算，每 4096 token 约 7.5 s：路由专家（约 1.5 s）、ggml 的 gated delta net（约 0.9 s）、hyper-connection 与 GDN 块逐 token 的
逐元素与布局操作（约 3 s：[T, 10240] 转置、conv 输入拼接、q/k/v 拷贝、q/k 头重复），以及稠密投影（约 1.6 s）。Strata 用融合的提示内核完成这些
（`gdn_prompt.metal`：conv + 归一化 + 门控、按列并行的状态扫描、门控归一化）。

#### 提示内核：GDN 递推与 hyper-connection 逐元素步骤，2026-11-08

提示的两类工作从 ggml 的算子移到了 TensorSharp 自有的 Metal 内核（`tsm/`）：

- GDN 递推（`tsm_gdn_prompt.metal`，移植自 Strata 的 `gdn_prompt.metal`）：conv + SiLU + q/k L2 归一化 + 门控一遍完成，按列并行的状态扫描
  （一个线程组在寄存器中保存一个头的 32 列状态），以及门控 RMS 归一化。它替代 ggml 的 `[T, conv_dim]` 转置、conv 输入拼接、`ssm_conv`、
  q/k/v 拷贝、q/k 头重复、gated delta net 与归一化。conv 历史与状态按 ggml 的布局原地更新，因此运行 ggml 算子的解码可以直接接着用
  （`TS_METAL_GDN_PROMPT`）。
- hyper-connection 步骤：每个半层在 up 投影之后的门控流均值，以及其散射 `res + b * 2 sigmoid(inject / hc)`，各一遍完成。ggml 原来在
  `[hc * n, T]` 上运行算子链：sigmoid、乘积、一次拷贝和三次加法、缩放；然后是缩放、sigmoid、一次 repeat、乘积、加法。

（当时图在每个内核处切分。自 2026-12-25 起，这些内核从 17 行起就是图中的节点，超连接的读取与写入运行在 `TS_METAL_STEP_KERNELS` 的内核上；
它们各自的开关已删除。在 M5 级 GPU 上，递推也运行在这些内核上，以 16 行为一块。）

span 的图 arena 也在提示的各块重建之间保留。新建 Metal 缓冲区映射并驻留约每 GB 75 ms，而窗口每块都在增长（16K 时 3.1 -> 3.5 -> 4.2 GB），
所以每次重建要付出 100-400 ms。

一致性（`PromptKernels_AnswerAsGgmlsOps_Metal`：合成夹具上 160 token 的提示和六步解码）：使用 GDN 内核时相对误差 4.3e-5，argmax 全部相同。

| 16K 提示，按阶段计时（M5 Pro） | 每个 4096 token 块的计算 | 提示 + 50-70 token |
| --- | --- | --- |
| ggml 的算子 | 7.6 / 8.3 / 9.0 / 9.5 s | 44.3 s |
| + GDN 内核 | 6.3 / 6.8 / 7.4 / 8.0 s | 36.9 s |
| + hyper-connection 内核 | 5.2 / 5.7 / 6.3 / 6.9 s | 33.1 s |

| 配置（同一客户端，DFlash2 Q4_K_M，3 次） | 短对话 | 长生成解码 | 4K TTFT | 16K TTFT | 多轮首轮 |
| --- | --- | --- | --- | --- | --- |
| 之前（`df2-pf1`） | 0.30 s / 15-25 tok/s | 41-43 tok/s | 8.46-8.81 s | 38.0-38.3 s | 5.7-6.2 s |
| 提示内核 + 保留的 arena（`df2-pk`） | 0.30-0.33 s / 22-25 tok/s | 42.7-43.3 tok/s | **6.04-6.44 s** | 27.2-28.1 s | 4.1-4.6 s |
| Strata DFlash2 | 0.56 s / 19 tok/s | 47.8 tok/s | 6.32 s | 24.4 s | - |

4K 提示的读取速度现在与 Strata 相当。16K 时，每块仍比前一块多出约每 4K 窗口 0.55 s：QSA 层把每个 cell 的块分数收集到 `[cells, T]`，
对每一行排序取前 2051 个 cell，并对整个窗口做稠密注意力。

选择改由 TensorSharp 内核完成（逐 token 基数选择允许的最佳 2051 个 cell，直接写入注意力掩码）之后，span 的 arena 不再随窗口增长（16K 提示的
每一块都是 3.4 GB），每块减少 0.1-0.6 s。（共享运行时改用 ggml 的 indexer 按整块选择，这些内核已删除。）此后随窗口增长的是注意力本身，它会
读取窗口中的每个 cell。

从 12K 窗口起，注意力也只读取每个 token 所选的 cell（`TS_METAL_QSA_ATTN`）：选择内核把它们写成升序列表，每个（token，kv 头）一个线程组每次收集
32 个，以该 kv 头的 12 个查询头作为矩阵乘的行（Strata `qsa_attn_mm` 的排布，用于 F16 缓存）。与 ggml 在相同 cell 上的 flash attention 相比仅有舍入
差异（4.7e-5）。它的开销与窗口宽度无关，ggml 的则随窗口增长：4K 窗口每块 +0.40 s，8K +0.20 s，12K -0.23 s，16K -0.62 s，因此阈值为 12K
（`TS_METAL_QSA_ATTN_MIN_CELLS`）。

第一版内核用 simdgroup 矩阵计算，单位工作量比 ggml 的 flash attention 慢约 3 倍：在 M5 上，ggml 的注意力运行在 Metal 4 tensor API（矩阵单元）上。
该内核也改写到了这个 API 上：采用 ggml tensor flash attention 的结构（四个 simdgroup 上
用 `matmul2d` 计算 Q.K^T 与 P.V，惰性重缩放，O 存于 cooperative tensor），所选 cell 的 key 与 value 收集到线程组内存。它以 Metal 语言 4.0 编译为
独立的库，只在 M5 级设备上使用（ggml 的规则），因此没有该 API 的设备或 SDK 不影响其他内核，并回退到 simdgroup 内核。按 Flash Next 的形状
（4096 token、24 个查询头对 2 个 kv 头、16K 窗口）每层 42 ms，此前 79 ms；与双精度参考相比误差 1.9e-4。
相对 ggml 的 flash attention，每块：4K 窗口 +0.18 s，8K -0.20 s，12K -0.57 s，16K -0.97 s，因此这里的阈值为 8K。16K 冒烟测试：各块
5.06 / 5.24 / 5.29 / 5.34 s，用 ggml 的注意力时为 5.06 / 5.44 / 5.86 / 6.31 s。

（自 2026-12-25 起，M5 级 GPU 上提示的注意力是单独的一个节点 `tsg_prompt_attn`，因果掩码与所选 cell 都由它处理，窗口宽度不限：
32 行（token，查询头）共用一个线程组，读取它们所选 cell 的并集。它取代了第二版内核；第一版仍用于没有 tensor API 的 GPU。见
[qwen4_zh-cn.md](qwen4_zh-cn.md#ggml_metal-上提示的注意力)。）

| 配置（同一客户端，DFlash2 Q4_K_M，3 次） | 短对话 | 长生成解码 | 4K TTFT | 16K TTFT | 多轮首轮 |
| --- | --- | --- | --- | --- | --- |
| + QSA 选择与注意力内核（`df2-sa`） | 0.30-0.32 s / 21-25 tok/s | 38.4-42.7 tok/s | **5.92-6.14 s** | **24.48-25.25 s** | 4.0-4.5 s |
| + tensor API 上的注意力、route tail skip（`df2-mm`） | 0.30-0.32 s / 20.5-25.8 tok/s | 43.0-45.0 tok/s | **5.97-6.22 s** | **23.91-24.23 s** | 4.0-4.5 s |
| Strata DFlash2 | 0.56 s / 19 tok/s | 47.8 tok/s | 6.32 s | 24.4 s | - |

### ggml_cuda 上的并发请求，2026-11-09

在 `--backend ggml_cuda` 上同时发送的请求曾经失败（RTX 5090，32 GB；ISTA Q2_0 加 MTP 头，MAX_CONTEXT 131072）：

- 每个并发请求的缓存 holder 都是整个窗口：3.6 GB 的 K/V 与索引键。
- 19.1 GB 的专家层级只剩约 4.6 GB，第二个请求的状态就占满了 GPU 的最后一点显存。
- 随后它的 token span 无法分配，所有并发请求都返回 HTTP 500。
- 在更早的一次运行中，第四个请求的每 slot cuBLAS 句柄无法创建，ggml 终止了服务。

现在：

- 并发请求的 holder 从 2048 行开始，随请求增长（与 Metal 相同）。
- 状态放不下（需留 1 GB 余量）的请求会等待正在运行的请求（调度器推迟它）。其状态按 8192 行加循环状态计，
  F16 下约 0.5 GB；prefix cache 会先逐出保留的会话。
- lane 数让专家层级为相应数量的序列预留这部分空间。4 条 lane 预留 1.5 GB：层级从 19.1 GB 降到 17.7 GB，
  覆盖的已分析路由从 94.2% 降到约 92%。
- 拿不到 cuBLAS 句柄的每请求后端只让该请求失败，而不是整个进程。

客户端同上。引擎基准的 256-token 解码各跑两次；standard-v1 并发为三轮、每轮四个请求。

| 配置 | 长生成解码 | parallel_2 | parallel_4 | standard-v1 并发 |
| --- | --- | --- | --- | --- |
| 修改前 | 85.6-94.2 tok/s | HTTP 500 | HTTP 500 | 12 个全部失败 |
| 1 条 lane | 80.7-98.1 tok/s | 59-65 tok/s，2/2 正确 | 92-95 tok/s，4/4 | 12 个全部完成，每个 31-37 tok/s |
| 4 条 lane | 79.0-88.6 tok/s | 66-75 tok/s，2/2 | 91-94 tok/s，4/4 | 12 个全部完成，每个 30-36 tok/s |

这些请求的首 token 仍需约 5 s，单独一个 73 token 的提示也需 1.1-1.4 s。65-127 行的提示跨度宽于独立显卡分层的拆分宽度
（64），又窄于 seam 开始流式传输的宽度（128），于是每层的每条路由都在主机上计算：计算耗时 1.1-1.4 s，64 行时为
0.27-0.29 s。现在分层拆分到流式传输起点（见上文专家分层）。

之后，在 1 条 lane 下、紧接四个并发请求之后，一个 4K 提示失败了：草稿头对其 1,045 行分块的追赶需要 1.29 GB，而 GPU
只剩约 1.4 GB。图放不下时，草稿头的追赶现在按两半进行，与目标模型的提示跨度相同（那次运行减半为 1.32 GB -> 660 ->
330 -> 165 MB）。

| 配置，两项修复后 | 长生成 TTFT / 解码 | standard-v1 并发 TTFT | parallel_2 | parallel_4 | 4K / 16K TTFT |
| --- | --- | --- | --- | --- | --- |
| 1 条 lane | 0.20-0.23 s / 90-97 tok/s | 0.84-1.47 s | 91-106 tok/s | 93-128 tok/s | 5.8 / 21-27 s（在并发轮之后） |
| 4 条 lane | 0.20-0.25 s / 90-92 tok/s | 1.20-1.72 s | 90-104 tok/s | 122-126 tok/s | 5.8 / 22.1 s |

两种配置都没有请求失败。

贪心一致性只在让每个序列走自己的单行 span 的精确配置下成立：

- 精确配置关闭 prefix cache、route tail skip、层级自适应与 hybrid misses
  （`TS_SCHED_PREFIX_CACHE=0 TS_MOE_ROUTE_TAIL_SKIP=0 TS_MOE_TIER_ADAPT=0`，并关闭 GPU 对缺失专家的份额）。
- 再关闭 arena decode 时，同时发送的四个请求与单独运行的文本一致（4/4），单独重复运行也一致（4/4）。
  该配置跑一轮 parallel_4 需 18.5 s，使用批处理 arena 时为 14 s。
- 使用批处理 arena 时，并行与单独一致的只有 0 到 1/4，有无投机解码都一样：ggml 按行数选择矩阵内核，
  批处理步的舍入与单个请求不同，贪心文本可能在近似并列处分叉。
- 默认设置下单独重复运行也不一致（1/4），与直接引擎相同。

ggml 路径通过页缓存读取 host 专家与 PLE n-gram 表。在本机的网络卷上（文件每次被打开都会丢弃页缓存），ggml_cuda
解码只有 1.8-4.7 tok/s；上面的测量从内存（`/dev/shm`）读取 PLE 分片。

## 多 GPU

两种放置方式及其混合（`--tp T --layer-split P`，每个阶段的层在自己的 T 个设备上以按 rank 的计算图运行）都由共享运行时提供。

- **`--tp N`** 在 `cuda`、`ggml_cuda` 和 `ggml_vulkan` 上运行按 rank 的图。Vulkan 通过主机内存对部分和做归约。
  每个 rank 追踪每一步中自己的分片：注意力与
  GDN 的 head 按 Qwen 3.5 的方式切分（一个 rank 拥有一段连续的 key head 及读取它们的 value head），每个路由专家与共享
  专家按宽度切分（gate/up 按输出行，down 按输入块并落在量化块边界上）。hyper-connection 混合器、PLE 层与 QSA 的 indexer
  在每个 rank 上用复制的权重和本 rank 的状态副本完整运行，因此所有 rank 选出相同的块。每个块的部分和以 F32 all-reduce
  后再并入本 rank 的残差流副本。并行度不能整除注意力 head、KV head 或专家宽度时，加载阶段即拒绝。
  本地单阶段张量并行可指定 `--n-cpu-moe` 或 `--cpu-moe`。如未指定，`ggml_cuda` 和独显 `ggml_vulkan`
  可按显存余量将前几层的专家留在主机。该路径不适用于混合放置或多节点张量并行。
- **`--layer-split N`** 把完整的层放到各个设备上（`ggml_cuda`、`ggml_vulkan` 与 `cuda`）。hyper-connection 流作为残差行
  在 stage 之间传递；每个 stage 保留自己那些层的 K/V、QSA、GDN 与 PLE 状态。在 `ggml_cuda` 上，未指定
  `--n-cpu-moe` / `--cpu-moe` 时每个 stage 自行规划专家放置。
- **跨节点**：在 `ggml_cuda` 上给任一模式加上 `--tp-node-id` 与 `--tp-peers`，N 为每个节点的 GPU 数。多节点流水线
  不保留 slot。启动顺序与其余限制见[多节点指南](../multi-node-inference.md)。

覆盖情况（`InferenceWeb.Tests/Qwen4ExpRuntimeTests.cs`，基于 `Qwen4ExpSyntheticModelBuilder` fixture，QSA 稠密与选择
两种）：按整层的 stage 与 per-rank 图在托管 CPU 的模拟设备上（`StagesMatchOneDeviceOnTheManagedCpu`、
`RankGraphsMatchOneDeviceOnTheManagedCpu`、`RankGraphsSelectTheSameQsaBlocksAsOneDevice`）以及两张 CUDA GPU 上
（`StagesOnTwoGpusMatchOneGpu`、`RankGraphsOnTwoGpusMatchOneGpu`、`HostExpertsOnTwoGpuStagesMatchOneGpu`）都与单设备
结果一致。`eng/ForcedLogitProbe` 在固定相同 token 历史下比较完整模型 logits，避免早期贪心分歧掩盖后续 decode 的数值误差。

在两张 RTX PRO 4000 Blackwell（各 24 GB，PCIe，无 NCCL；`Q2_0` 预设，`MAX_CONTEXT=16384`、`TS_Q4E_HC_Q8=1`、
`TS_Q4E_MTP_EXPERTS=q2_0`；512/128，取两次最佳）上实测：`ggml_cuda --tp 2` 预填 1,935 tok/s、解码 73.5 tok/s，
5,130 token 的提示词预填 4.0 s（两段层切分为 3.4 s）。该模型族对所有部分和做精确求和，没有 NCCL 时每 32,764 个浮点数
调用一次集合通信（该提示词需 18.4 s），直到 TensorSharp 的对等内存精确 all-reduce 接管较宽的部分和。直接 CUDA 的数据、
张量并行解码步的录制以及这些数字的演变见 [unified-execution.md](../design/unified-execution.md)（英文）第 9.6 与 9.7 节。

**历史：`Qwen4ExpModel` 的张量并行。** 已移除的实现在 `ggml_cuda` 的 `--tp` 下只切分 FFN：gate/up 产生本地中间通道，
以 FP32 汇集后由 down 计算互不重叠的输出行；注意力、GDN、QSA 与 PLE 复制运行，输出头在 rank 0。它要求固定几种
FFN 权重类型的精确条带 MMQ kernel（IQ1_M 与浮点 FFN 被拒绝），保留重叠的 128 行边界 tile，并在 TP 下禁用前缀检查点。
其数值 fixture（`eng/tests/qwen4exp-tensor-parallel.py`、`eng/tests/qwen4exp-tp-quantized-ffn.py`）调用的原生入口
已随其移除，脚本也已删除。配合其批量 decode arena，两块 H100 NVL（Q8_0、`--tp 2`、贪心、每个请求 384 token）在
1 / 2 / 4 / 8 / 16 路时为 64 / 92 / 123 / 146 / 165 tok/s，逐个解码为 64 / 62 / 32 / 28 / 31。下面的验证章节测量的都是它。

### UD-Q2_K_XL 的 TP2 验证，2026-10-05

> **历史（`Qwen4ExpModel`）。** 本节与下一节测量的是已移除实现只切分 FFN 的张量并行，不描述运行时的 `--tp`。

提供的检查点现可在两张 NVIDIA A40 上使用 `--backend ggml_cuda --tp 2`，
保留原始量化字节及上游 MMQ 算术。部署的原生库 SHA-256 为
`a7d30f8ac0648372b8fd63881b9a2c915032b75ee2e51299265d61349d793301`；
上游 ggml 保持未修改，revision 为
`ffa4e8b80930029a35991f94e7c8a93cd67730ab`。
该 VM 的 CUDA peer access 行为探测失败，F32 FFN 汇集使用 NCCL 共享内存传输。

- 托管 TP 测试全部 39 项通过，无失败或跳过。
- 原生 strip 检查通过 410 项 CPU 比较和 820 项 CUDA 比较，覆盖全部 14 种支持格式，
  每张 A40 各 410 项。CUDA gate/up 输入宽度为 2560；token 宽度包含
  1、4、8、9、17、31 和 129。
  其中 524 项使用自有 MMQ strip 路径，296 项使用小形状下选择的上游 CUDA 路径。
- 26 项完整合成 FFN 比较均逐位一致，hidden 宽度 2560、FFN 宽度 640、16 个专家且选择 10 个。
  覆盖 IQ2_XS/IQ4_NL 路由 gate/down 与 Q5_K/Q8_0 共享权重组合，以及
  IQ3_XXS/IQ4_NL 与 Q6_K/Q8_0；宽度为 1 至 9、17、31、128 和 129。
- 5 个完整模型固定历史案例，每例 24 行，共 29,798,400 个 F32 logits，
  与原始 layer-split-2 二进制逐字节一致。5 个贪心回答通过算术、提取、Python 行为、
  有序平方数和思考检查；回答也与候选构建的 layer-split-2 逐字节一致。
- 精确使用 `--interactive --think --max-tokens 20000`，配合本模型及
  `--backend ggml_cuda --tp 2`，完成两轮并以 EOS 结束，回答分别为 `703`、`720`。
  实际生成 163、76 个 token，报告速率为 46.1、45.4 token/s；第二轮复用 256 个提示 token 中的 232 个。

启用 CUDA 图的数值检查通过。针对 Q5_K、使用 `GGML_CUDA_DISABLE_GRAPHS=1` 的
memcheck 报告零错误；启用图的 sanitizer 尝试报告已处理的 CUDA 图更新 API 状态 910，
不计为干净的图捕获 sanitizer 验证。这两轮短交互不验证完整的 20,000-token 生成；
本轮未评估长上下文、视觉、困惑度、TP4 或其他设备。生成证据保存在被忽略的
`docs/validation/qwen38-q2-tp/`；可复用回答检查工具为
`eng/validation/validate-qwen4exp-tp-answers.py`，请求夹具为
`InferenceWeb.Tests/Fixtures/Qwen4Exp/tp-quality-requests.jsonl`。

四次新 CLI 启动按 layer2、TP2、TP2、layer2 的顺序比较，使用 F16 KV、上下文 4096、
两个 CPU 线程及固定输入 pp512/tg128。每次均正常预热内核，再计时四轮。
吞吐单元格依次为**首轮 / 第 2–4 轮中位数 / 全部四轮范围**，单位 token/s；加载不含预热。

| 模式 / 启动序号 | 加载（秒） | 预热（秒） | pp512：首轮 / 中位数 / 范围 | tg128：首轮 / 中位数 / 范围 |
| --- | ---: | ---: | --- | --- |
| layer2 / 1 | 20.49 | 138.68 | 942.0 / 998.6 / 942.0–1010.6 | 53.6 / 53.9 / 53.6–54.1 |
| TP2 / 2 | 46.56 | 2.47 | 806.8 / 882.2 / 806.8–884.6 | 49.4 / 51.5 / 49.4–52.2 |
| TP2 / 3 | 48.42 | 2.43 | 797.2 / 824.8 / 797.2–841.8 | 48.5 / 50.3 / 48.5–51.4 |
| layer2 / 4 | 19.51 | 138.08 | 942.2 / 986.2 / 942.2–998.1 | 52.8 / 53.4 / 52.8–53.6 |

合并每种模式的六个后续轮次，中位数为 TP2 **848.0 pp / 51.4 tg**，
layer2 **997.4 pp / 53.65 tg** token/s；该负载下 TP2 的 prefill 慢 15.0%，decode 慢 4.2%。
在此 VM 上追求本轮实测最高吞吐时，使用 `--layer-split 2`。
TP2 需要额外计算重叠边界行、复制注意力，并在每层 FFN 做两次 F32 汇集；本轮未单独隔离各项开销。
两种模式在不同启动阶段上传权重，评估启动耗时时需同时看加载和预热。

四次不计时的完整贪心序列（prefill 加 128 个 decode token）均一致，运行二进制哈希及
干净上游身份在前后保持不变。计时使用重复的 17-token 输入周期，可能受益于 PLE 行和专家局部性；
未清除 OS 缓存，GPU 时钟未锁定。结果不含自然对话格式化、HTTP、调度或采样，
不代表真实文本、长上下文或冷存储吞吐。完整日志、计时和身份快照保存在被忽略的
`docs/validation/qwen38-q2-tp/benchmark-20261006T010554Z-21317/` 目录。

### 先前的 UD-IQ4_XS 验证

UD-IQ4_XS 检查点在 NVIDIA A40 上，TP2、TP4 各有 120 行完整词表 logits 与稳定舍入后的普通 layer2 执行逐字节一致：
三个文本 prompt、一个单 token 合成 prompt、一个 128 token 合成 prefill，每例固定历史运行 24 步。
TP2 两种路径均使用 native `da25f156`；TP4 使用 native `1ba6d7a4`，与保存的 `da25f156` 普通执行参照比较。
下述最终 HTTP 与投机检查使用 native `473ee64d`。
所用 ggml 为未修改的 `353b63b439f27ab2cc19dac97ab1681ba6d2d084`。
CUDA prefill 舍入稳定化可能改变旧二进制的 logits 或低 margin 贪心选择；旧参照向量单独保留，不宣称与旧版逐位兼容。
最终 HTTP 对比中，与旧二进制的首个 logits 向量相对 L2 误差为 0.0416；16 个文本结果有 14 个完全相同，
另两个仅有标点差异。该历史数值对比不通过严格一致性门限。

最终 CUDA TP2 HTTP 测试与同版本 layer2 执行在全部 16 个文本 prompt、4 个工具调用往返和 4 个图像回答轮次上一致，
首个真实 prefill 的 248,320 个 logits 逐字节相同。学习型 MTP 和 n-gram 投机在文本与图像测试中
均保持全部 96 个普通贪心 token 一致。压力配置为 `TS_SPEC_DRAFT=7 TS_SPEC_PMIN=0`；
MTP 在两个场景中均实际达到验证宽度 8，并覆盖拒绝回滚。所有进程正常退出，运行前后检查确认二进制未改变。

另一次六进程启动基准使用 2× NVIDIA A40、UD-IQ4_XS、上下文 4096、F16 KV、128 token 内核预热及两个 CPU 线程。
下表按执行顺序保留每种模式的两次启动。每个进程对固定输入的 pp512/tg128 计时五轮，
另以不计时的完整 128 token 贪心序列检查正确性。吞吐单元格依次为
**首轮 / 第 2–5 轮中位数 / 全部五轮范围**，单位 token/s；加载时间不含内核预热。

| 模式 / 启动序号 | 加载（秒） | 预热（秒） | pp512：首轮 / 中位数 / 范围 | tg128：首轮 / 中位数 / 范围 |
|---|---:|---:|---|---|
| 旧版 layer2 / 1 | 64.85 | 20.67 | 259.2 / 406.60 / 259.2–439.7 | 24.9 / 29.45 / 24.9–36.6 |
| 当前 layer2 / 1 | 48.98 | 21.51 | 262.7 / 427.75 / 262.7–446.5 | 30.3 / 37.90 / 29.2–38.0 |
| 当前 TP2 / 1 | 85.68 | 10.78 | 229.0 / 345.75 / 229.0–358.9 | 22.0 / 24.10 / 18.2–25.9 |
| 旧版 layer2 / 2 | 68.74 | 22.14 | 255.9 / 419.25 / 234.0–454.1 | 29.2 / 30.40 / 29.2–35.7 |
| 当前 TP2 / 2 | 80.22 | 12.56 | 230.3 / 349.15 / 213.9–356.7 | 18.6 / 27.30 / 14.2–34.3 |
| 当前 layer2 / 2 | 25.66 | 18.13 | 258.3 / 414.65 / 234.9–422.1 | 30.3 / 33.85 / 30.2–37.8 |

六个进程均正常退出，并通过运行时文件身份检查。当前 layer2 与 TP2 的两次启动均生成完全相同的完整贪心序列。
汇总稳态吞吐为 layer2 **421.20 / 35.875**，TP2 **347.45 / 25.70** token/s：
此机器上 TP 的 **prefill 慢 17.5%，decode 慢 28.4%**。Attention 与循环状态在各 rank 复制，
每层两次精确 F32 FFN 集合通信增加了这些 PCIe GPU 的通信开销（`NCCL_P2P_DISABLE=1`）。
本次实测按层切分更快。

旧二进制的合成贪心序列从 decode 下标 50（从零计数）起与全部当前运行产生分歧，
严格兼容性对比仍然失败；当前与旧版的吞吐比值未通过 token 一致性资格检查。
这些加载是未清除页缓存的混合/热缓存测量，GPU 时钟仅记录、未锁定。
明显的计时和加载波动不支持冷存储或普遍加速的结论。

另有一次相同二进制和设置的 TP2 诊断，仅改为
`GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_BF16_THRESHOLD=0`。
完整贪心序列及运行时检查通过，但性能取舍不一致：pp512
**216.3 / 309.15 / 202.7–321.4**，tg128 **16.5 / 30.30 / 16.5–40.1**
（首轮 / 稳态中位数 / 全部五轮范围），加载 100.69 秒、预热 10.05 秒。
这一次启动的 prefill 更慢，不足以支持更改默认 NCCL 传输。

下列历史性能数据（在 `Qwen4ExpModel` 上）仅对应按层切分。

实测：2× A100-80GB，Qwen3.8-Flash-Next-UD-Q2_K_XL（73.4 GiB）：

- 1 卡与 2 卡运行的贪心输出**逐字节一致**（SHA-256 相同）。
- 显存 24.2 GB + 26.2 GB——大约每张卡各放半个模型，而不是一张卡放下全部。
- 吞吐不变：两种情况下 prefill 都在 ~1520–1550 t/s，decode 都在 ~56 t/s。
  作为参照，同一台机器上的 llama.cpp：1 张 GPU pp1536 1094 / tg128 61.2；
  2 张 GPU `-sm layer` 1200 / 61.5——也就是说 llama.cpp 从第二张卡上同样只拿到
  约 10% 的 prefill 提升、decode 基本为 0。

启动时会打印实际走的是哪种模式，以及每张 GPU 分到的层数 / 字节数。

## 在 `--backend cuda` 上服务

`--backend cuda` 通过共享解码运行时（`Qwen4ExpRuntimeModel`）服务该模型族，其图运行在 CUDA 图执行器上。服务契约与
`ggml_cuda` 上的运行时相同：每个请求有自己的 slot，运行中请求的 decode 步一起执行，`--tp N` 运行 per-rank 图，
`--layer-split N` 按整层放置，`--n-cpu-moe` / `--cpu-moe` 把路由专家交给主机；`--tp T --layer-split P` 让每个阶段在自己的组上运行按 rank 的计算图。
预设为 `config/qwen3.8-flash-next-cuda.json`，其中的 `TS_Q4E_HC_Q8` 与 `TS_Q4E_MTP_EXPERTS` 由运行时读取。自直连引擎移除后，
这条路径尚未在 GPU 上测量，本卡中的数字都不描述它。

## 基准矩阵

[`benchmark_config_glm53_qwen38.json`](../../benchmarks/engine_comparison/benchmark_config_glm53_qwen38.json)
以 `qwen38-flash-next` 的名字把本模型注册到固定的 Hugging Face revision 上，并挂上
它的 `mmproj-BF16.gguf`，好让 `image` 场景能跑。其中两条事实值得在这里重复。

一是已发布的 Q8_0 分片里**完全没有** `nextn` / `mtp` 张量，因此 `mtp_supported`
为 false，`--mtp on` 的格子会带着理由被跳过，而不是悄悄按普通解码跑掉。

二是**本模型只能跑在会传 `--layer-split N` 的那一列上**。原因就在上一节：切分度来自 `--layer-split`，
所以在不传 `--layer-split` 的后端列上，TensorSharp 只会建单设备上下文，175.3 GiB 会全部压到
一张卡上。因此配置里给了它 `min_tp`（4，仅按权重算出的下限——8 才是这台 8×A40 机器
应当使用的度数），在不传 `--layer-split` 的那一列上，这些格子会被记为
`needs --tp 4 (does not fit 1 GPU(s))` 的跳过，而不是留给它去 OOM。这里的 `--tp` 是
基准工具保留的 GPU 数量选择参数；所选后端列向 TensorSharp 传入的是 `--layer-split`。跑法：

```
python run_matrix.py --config benchmark_config_glm53_qwen38.json \
    --models qwen38-flash-next --backends ggml_cuda_split
```

那一列会让 llama.cpp 用 `--split-mode layer` 切在同样这些 GPU 上，于是参照列两边是
同一种整层放置方式。这里的历史结果只验证层切分，不代表上文新增张量并行的性能。
