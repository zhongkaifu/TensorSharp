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
| Apple Silicon，48 GB | `config/qwen3.8-flash-next.json` | ISTA-DASLab GSQ-RCO `Q2_0`（两个分片，66.4 GB）+ DFlash2 Q4_K_M 草稿模型，`ggml_metal` | M5 Pro：解码 43-48 tok/s，4K / 16K 提示首 token 5.8-6.0 / 22.7-24.3 秒，四个请求并发合计 43.4 tok/s，Strata 的 12 项正确性检查全部通过 |
| NVIDIA，32 GB 显存 + 约 45 GB 内存 | `config/qwen3.8-flash-next-cuda.json` | 同一 `Q2_0` + 共享 MTP 头，`--backend cuda`（共享运行时运行在 CUDA 图执行器上） | 尚未在运行时上重新测量；已移除的直连 CUDA 引擎在 RTX 5090 上实测：解码 131-250 tok/s，4K / 16K / 100K 提示首 token 1.0 / 4.2 / 30.4 秒 |
| Apple Silicon，UD-Q2_K_XL 文件 | `config/qwen3.8-flash-next-ud-q2_k_xl.json` | UD-Q2_K_XL（三个分片）+ 共享 MTP 头 | M5 Pro：解码约 31 tok/s（之前的预设） |

`Q2_0` 文件来自 [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)（固定在 `ed59f920`），草稿模型来自 [incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF)（固定在 `4f5a39be`）；预设会自动下载并校验（sha256）。

## TensorSharp 如何运行它

该模型族由一种实现服务：

- 所有后端（`ggml_metal`、`ggml_cuda`、`ggml_vulkan`、`ggml_cpu`、`cpu` 与 `cuda`）都运行在共享解码运行时（`Qwen4ExpRuntimeModel`）上；`--backend cuda` 上它的图运行在 CUDA 图执行器上（见[在 `--backend cuda` 上服务](#在---backend-cuda-上服务)）。这与 Qwen 3.5 是同一个运行时。模型族只添加自身特有的部分：
  - hyper-connection 流；
  - sigmoid 门控递归；
  - PLE 层，其 n-gram 行从磁盘上的表中读取；
  - QSA：在 indexer 预算内（发布 checkpoint 为 2,051 个 cell）为稠密注意力，超出后按整块选择。
- `--backend mlx` 会被拒绝。

每一步运行为一张图。Metal 的 prompt kernel 作为图分段之间的设备操作运行：

- GDN 递归；
- 融合的 hyper-connection read；
- hyper-connection scatter；
- 宽窗口上的 QSA 选择注意力。

每个请求各有 slot，因此连续批处理、前缀缓存与张量并行都由共享运行时提供，不是模型族代码。下列能力同样如此：

- `--tp N`：`cuda` 与 `ggml_cuda` 上的 per-rank 图（ggml 的执行器只在 CUDA 上运行按 rank 的图，`ggml_vulkan` 不行）。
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
- **长请求之后的并发（已修复）。** 刚启动的服务端 4 路并发合计 66-69 tok/s，同一进程跑过 4K token 提示和长回答之后降到 49-51（2 路：57 -> 42）。2026-11-09 的代码（已移除的引擎）两种情况都是 63。二分查找定位到引起它的提交：Qwen-VL 视觉塔加载时的预热（0abb5235，2026-11-23）让投影器权重一直绑定在 GPU 上，这 1.4 GB 常驻（wired）内存是纯文本服务端从未用过的，它占用了主机专家读取所用的内存。现在当语言模型从主机内存提供专家时，视觉塔跳过预热，并在每个请求的图片编码完成后释放设备副本：4 路并发刚启动时 66.0，跑过图片、4K token 提示和长回答之后 67.3（2 路 56.8 与 55.6）；第一张图片的首 token 0.87 s，有预热时为 1.06-1.16 s。`--mmproj none` 测得相同结果（65.8 / 68.6）。之后多个序列共用 6 行 verify，而不是 8 行（`Qwen4ExpRuntimeModel.ExpertVerifyRowBudget`；四个及以上一起普通解码）：4 路刚启动 82.0、之后 81.6（2 路 57.3 与 55.1）；预设基准 2 路合计 43-50 tok/s，4 路 63-64（上文为 36-39 与 43-47）。

### 在 A40 上的验证，2026-11-30

NVIDIA 预设（`config/qwen3.8-flash-next-cuda.json`：同样的 `Q2_0` 分片加 MTP 头，`--backend cuda`），单张 A40 48 GB（sm_86，CUDA 13.2），50 GB 主机内存，ggml `bb877c0c`，`eng/qwen38-engine-bench.py`，每项两次：

- **速度。** 长生成 decode 代码 141-151 tok/s、散文 107-117、复述 103-110；4.86K token 提示首 token 1.84-1.94 s，之后 105 tok/s；18.7K 提示 7.4-7.5 s，之后 109-116。2 路并发合计 93-101 tok/s，4 路 135-144。llama.cpp master `77783978` 在同一第一分片上（`llama-bench -fa 1`，无投机解码）：1,654 / 74.0 tok/s。
- **并发。** 两路合计只与单路相当是模型本身的代价，不是性能回归：每个 verify 行都路由到 512 个专家中自己的 10 个，所以一步的耗时与行数大致成正比（单序列 4 行窗口 19.5 ms 得 2.6 个 token，两个序列共 8 行 31.7 ms 得 4.4 个）。被运行时取代的直连 CUDA 引擎（main `038fb303`，其 GGML 库不带 CUDA 构建）在同样的提示上单路 101 tok/s、2 路 93、4 路 139；运行时为 99、109、158。现在多个序列共用 6 行 verify，而不是 8 行（`Qwen4ExpRuntimeModel.ExpertVerifyRowBudget`：两个序列各 3 行，三个各 2 行，四个及以上一起普通解码）：2 路 118 tok/s，4 路 162（预设基准为 102-104 与 142-143），跑过 4K 与 16K 提示之后不变。
- **质量。** 短对话、JSON、工具调用、多轮（每轮缓存 2.9-3.0K token）、长生成与并发用例均通过，并发答案全部正确；`quality_tasks` 与 Mac 上一样因 2-bit 模型的求和错误而失败。

> **历史章节。** 下文描述 GGML 后端的带日期章节记录的是 `Qwen4ExpModel`，它已于 2026-11-13 移除，包括其 token span、arena、保留 holder、单 token verify 行 kernel 与专家缓存。其 GGML 专属开关随之移除（verify 行 kernel 与行提交、arena decode、QSA 池缓存与稀疏注意力、显式按层切分、PLE 预取、Metal 融合、erf 视觉 merger 与保留缓存预算），专家缓存的 `TS_HOST_MOE_EXPERT_CACHE_*` 以及调试 dump 也一并移除；下文按作用描述这些开关。现在设置这些开关会让服务端或 CLI 在启动时报错退出并给出移除说明。`--backend cuda` 过去加载的直连 CUDA 引擎（`Qwen4ExpCudaModel`，即 Q4e kernel）随后也已移除；下文关于它的章节同样是历史记录，其开关现在会让服务端或 CLI 在启动时报错退出（见[单卡放不下专家时的直接 CUDA 引擎](#单卡放不下专家时的直接-cuda-引擎2026-11-07)）。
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
- 复用**仅限精确前缀**：部分匹配会重新 prefill。复用可以越过相同的图像或视频 span；媒体内容、span 边界或会话
  scope 改变时不能使用其他会话的状态。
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

### 在已移除的 `Qwen4ExpModel` 上的测量

> **历史。** 下文的测量、其中提到的限制以及下一节的 verify 行 kernel 都属于 2026-11-13 移除的 `Qwen4ExpModel`；
> 运行时的投机解码见上文。

在 `Qwen4ExpModel` 上，图像请求也能使用学习得到的草稿头（调度器在每个投机 prefill 块之前排入对应的图像 embedding，
并保留其 MRoPE 位置），但只限从位置 0 开始 prefill 的单独请求。

2026-09-27 另以 UD-IQ1_S、两张 RTX PRO 4000 Blackwell、`--layer-split 2`、
上下文 1024、常驻共享 Q8_0 MTP 头及 BF16 视觉伴随文件验证。一次预热后，三轮实测的
文本/图像输出均与普通贪心逐 token 一致，MTP 与 ngram 都有实际起草。文本在 64 token
上限停止；图像回答在 204 个可见 token 后以 EOS 完成，数字与颜色描述正确。MTP 的逐轮
配对 decode 工作线程计算时间加速比中位数为文本 1.215 倍、图像 1.292 倍。图像请求计时
不包含同步图像准备与编码；这些短文本复制检查不代表通用质量或完整媒体请求延迟。
另外，普通/MTP HTTP 两种模式各通过 24/24 文本请求与 3/3 图像场景，包含附件顺序与
历史图像。该配置因余量不足拒绝保留缓存，因此后续轮次重新 prefill。本地证据：
`docs/validation/model-matrix-20260927/qwen38/SUMMARY.md`（不提交）。这批历史测试未验证跨节点执行；当前支持范围见[多节点指南](../multi-node-inference.md)。

`Qwen4ExpModel` 的 MTP 头只为从位置 0 开始 prefill 的单独请求做投机（与其他序列共享的步，以及延续保留 holder
或共享前缀克隆的轮次，都按普通方式解码——草稿头有自己的 K/V，无法跨越它从未重放过的位置起草）。在 UD-Q2_K_XL、三 GPU 按层切分
（A40）上以 `--spec-draft 3` 实测：

- **一致性。** 192 token 的代码复制流与普通贪心完全一致，在其验证行 kernel 下速度为普通 decode 的
  1.69 倍（2026-09-17 下文改动之前为 1.75-1.96 倍；141/141 草稿被接受，无回滚）；投机 prefill（`SpecForward`）在相同分块下与普通 prefill 逐位一致。2026-09-17 之前，4 行
  verify 的舍入与 1 行 decode 步不同，可能把普通贪心写出的裸 JSON 对象变成 ```` ```json ```` 围栏
  回答；此后其验证行改用单 token kernel（见下文）。
- **散文不划算。** 18 个散文请求的接受率为 68-70%（每次 verify 3.0 个 token），但一次 verify 约 45 ms，
  部分接受还要加约 43-46 ms 的回滚（恢复递归状态、重新前向保留的行），而被调速器暂停的步仍然要跑
  带隐藏状态捕获的单行投机前向（约 24-26 ms，普通 decode 为 19 ms）：512 token 散文在 c1 下 decode 为
  44-46 tok/s，普通为 52；8k prompt 之后为 34-38，普通为 40。

在 `ggml_metal` 上配合上面的专家层（48 GiB M5 Pro，UD-Q2_K_XL），MTP 头在代码与列表上有收益：4 行 verify
约 115 ms，普通一步约 50 ms（旧放置下约 197 ms，因为主机要计算 verify 约 3 倍的专家集合），接受率 81%（每次
verify 3.4 个 token）。在 `ggml_metal` 上这些行默认作为一次批量前向来验证（与 NInfer、llama.cpp、vLLM 相同）：
每次 verify 95 ms，代码上比逐行用单 token kernel 验证快 1.3 倍。此时贪心文本会与普通 decode 不同，并取决于
governor 选的 verify 宽度；CPU 与 CUDA 保留精确验证行（投机文本与普通贪心逐位一致）。
部分接受时不再恢复循环状态并重新前向保留的行（每次约 60 ms）：verify span 保留每一行的 GDN conv/SSM 状态
（上游 `ggml_gated_delta_net` 的逐行快照）与 PLE conv 历史，直接把被接受的行复制进实时状态（NInfer 的 ReplaySSM
思路；状态在主机可见内存中时用 `memcpy`，在 `ggml_cuda` 与 `ggml_vulkan` 上用一个设备端复制图，状态跨设备的
layer split 则仍走旧的回滚）。使用精确验证行时，投机文本仍与普通贪心完全一致。

批量 verify 还会让窗口读取与 GPU 计算重叠，与 NInfer 的流式窗口同一思路：每行最多两个未命中窗口的专家交给后台
（第二个 I/O 线程组）读取，GPU 同时计算槽位里已有的路由，读到的专家在第二个切点之后计算；这个切点只等待后台读取，
某层没有延迟读取时直接跳过，不额外提交。4 行 verify 的主机时间从约 17–19 ms 降到 3–5 ms，GPU 时间增加约 9 ms
（多出的切点和第二组的乘积），单次 verify 从约 97–99 ms 降到约 94 ms：MTP decode 31.2 / 26.5 / 32.5 →
32.5 / 27.2 / 33.6 tok/s（代码 / 文章 / 列表，贪心文本不变）。单 token decode 与精确验证行仍只用一组。
`TS_MOE_TIER_STATS=1` 会统计后台读取次数。

### 验证行使用单 token kernel

> **历史（`Qwen4ExpModel`）。** 这些 kernel 及其开关已随其移除。本节记录为什么在 CUDA 上多行 verify 的舍入与单行步骤不同。

一次 verify 以及对其接受前缀的重放，都会把 2–8 个 token 放进同一张 span 计算图（同样长度的 prefill 也是如此），
而在 CUDA 上 ggml 会按批宽度选择多个 kernel。在这些宽度下，一行的舍入方式与它对应的单 token decode 步并不
相同：F32 投影超过 3 列后离开 `mul_mat_vec_f`，改走 tensor-core / cuBLAS TF32 路径（router logits 偏移
2.6e-3）；BF16 的 QSA indexer 投影从 2 列起走半精度路径（5.9e-3）；路由专家换成多 token MoE kernel
（4.8e-7）；flash attention 换成多 query 启动（2.9e-5）。经过 48 层 MoE 与 QSA 路由，这已不是最后一位的
噪声：在三张 A40 上的 UD-Q2_K_XL 里，3,248 token prompt 之后 teacher-force 前 48 个贪心 token，2、3、4 行
verify 的每一行都与其 decode 步不同，logits 最多相差 2.5，48 行里有 4–6 行改变了贪心 token——并不只发生在
近似平局处。

因此在 CPU 与 CUDA 上，2–8 个 token 的 span 计算图用其单 token 图会运行的 kernel 构建每一行：浮点投影把 token 放在
广播轴上（CUDA 上一次 `mul_mat_vec_f` 启动）。只有实测过的 NVIDIA A40 上的 Q4_K、Q5_K、Q6_K、Q8_0 投影
按至多 4 行一块运行；其他设备和量化类型在广播轴上使用单列归约。Turing 与 GB10 在宽度 1 时的 MMVQ 归约
与 A40 不同，不能全局套用四行分组。路由专家与注意力
逐行展开，每个注意力行读取的 KV 窗口与 mask 行恰好就是它的 decode 步所读的那些。不超过 8 个 token 的图
（包括 decode）还会让两个是否融合取决于内存复用的 ggml-cuda 融合（MoE 加权归约；RMS norm + RoPE）的输入
保持分配，于是这两个融合在任何宽度下都会发生。单 token kernel 不变。CUDA 超过 8 token 的 prefill
会在顺序求和前物化专家加权输出，避免依赖内存分配的 FMA 融合使层切分与张量切分产生不同舍入。
CPU 与 Metal 保留现有的 prefill 图构建方式。

CPU 与 CUDA 将每轮草稿限制为 7 个 token；验证还包含待提交的 anchor，合计最多 8 行。
该硬上限同样约束显式 `--spec-draft` 和自定义 drafter，默认首选窗口仍为 3 个草稿 token。

补充测试现覆盖宽度 1–8 的每一行。macOS ARM CPU 也需要此构建方式：原路径在宽度 2、4 时，虽然保存的 GDN、PLE、
KV 状态相同，logits 仍与逐 token decode 不同。启用 CPU 路径后严格的 fixture 测试通过；测试耗时不视为性能基准。
下方耗时仅来自原 A40 测量，不能作为其他 GPU 架构或广播回退路径的性能结论。

在同一环境下交替重复三次实测：宽度 2、3、4 的每个验证行现在都与其 decode 步逐位相同（48 行中 0 行不同，
没有贪心翻转）。4 行 verify 耗时 32.4–33.1 ms，此前为 29.3–29.6 ms（+11%）；3 行 28.3–29.9 对 26.8–27.2（+8%）；
2 行 24.5–24.8 对 24.1–24.3（+2%）；decode 步（20.6–20.7 ms 对 20.6–21.1）与 3,248 token 的 prefill
（2,335–2,338 ms 对 2,324–2,359）不变。在 192 token 的代码复制流上端到端测量（每种 kernel 各 6 轮，所有输出
都与普通贪心一致），MTP 投机为 83.2 tok/s，此前为 86.5（相对普通 decode 从 1.84 倍变为 1.69 倍）；n-gram 投机为
73.8，此前为 79.5；普通 decode（49.1 对 47.0）与 prefill（830 对 804 tok/s）没有退化：精确性的代价由投机承担。

## 超出内存运行

UD-Q2_K_XL 文件共 78.9 GB，分三个分片：28.8 GB 的 n-gram（PLE）表、46.1 GB 的路由专家，以及约
4 GB 的其余部分。每个 token 只读这张表的 16 行，以及每层 512 个专家中的 10 个，因此 TensorSharp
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
    `TENSORSHARP_MOE_PROFILE_DIR` / `TENSORSHARP_MOE_PROFILE`）。预算按"每字节覆盖最多路由"在各层之间分配，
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
`--cpu-moe` 优先。`--tp` 下不做规划，也没有专家放到主机：per-rank 图不运行主机专家，而该模型族只能以图运行，
因此 `--tp` 加 `--n-cpu-moe` / `--cpu-moe` 的步骤会被拒绝。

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
`--tp N`、`--layer-split N` 及其混合（`--tp` 下的主机专家会被拒绝）；这些尚未在 GPU 上测量。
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

### 单卡放不下专家时的直接 CUDA 引擎，2026-11-07

> **历史：已移除的引擎。** 本节及其子节（直到[ggml_metal 上的 DFlash2 草稿模型](#ggml_metal-上的-dflash2-草稿模型2026-11-08)之前）
> 记录的是 `--backend cuda` 在 2026-11 移除之前加载的直连 CUDA 引擎（`Qwen4ExpCudaModel`，即 Q4e kernel）。
> `--backend cuda` 现在在 CUDA 图执行器上运行共享运行时，这些测量都没有在那里重做。引擎自有的开关随之移除，
> 包括 `TS_MOE_TIER_ADAPT_SWAPS`、`_EVERY`、`_ASYNC` 与 `_PROMPT_SWAPS`；现在设置其中任何一个都会让服务端或 CLI
> 在启动时报错退出，下文按作用描述这些开关。运行时仍读取 `TS_Q4E_HC_Q8` 与 `TS_Q4E_MTP_EXPERTS`。这些章节提到的
> `config/qwen3.8-flash-next-cuda-4lanes.json` 叠加配置已删除。

`--backend cuda` 把一个 decode 步骤作为一张捕获的 CUDA 计算图运行。它以前要求所有路由专家都在 VRAM 中；
UD-Q2_K_XL（42.9 GiB 专家）和 ISTA-DASLab 的 `Q2_0`（31.6 GiB）都放不进 32 GB 的显卡。现在它按 Strata 运行
该模型的方式规划**专家驻留**：

- 按路由画像跨所有层最热的专家占用 VRAM 槽位（RTX 5090 上 `Q2_0` 覆盖 98.4% 的画像路由，UD-Q2_K_XL 覆盖
  86.4%）。每个堆叠的专家权重带一张每个专家一个地址的表，专家内核按表读取。
- **主机专家**（Strata 的 doorbell）：其余专家一次性复制进锁页主机内存。在最多 8 行的 decode 步骤或验证窗口中，
  每层把输入和选择结果发布到主机映射内存；主机线程用 ggml 的 CPU 内核计算未命中的专家，同时 GPU 计算驻留的专家，
  一个 GPU 内核等待主机的求和结果并把它加上。步骤从不离开它的计算图，也没有专家经过总线传输。未命中专家的表项指向
  VRAM 中一个全零的专家，因此 GPU 那一份对它的贡献为零。有未命中的步骤与全驻留运行在最后几位上不同（主机像 ggml
  的 CPU 内核那样量化激活）。
- prompt 在步骤内用复制内核把未命中的专家暂存进 VRAM。
- 主机工作线程组使用两个自旋线程（流等待和 doorbell 服务线程）之外剩下的 CPU：在 VM 的 13.6 CPU 配额上，6 个线程
  为 65.5/45.9/58.8 tok/s，10 个为 69.0/48.0/63.5，16 个（超额订阅）为 63.4/45.1/58.0。`--cpu-moe-threads` 可覆盖。
- `TS_MOE_TIER_ADAPT=1`（需显式开启；开启后文本取决于历史）：主机统计每个步骤的选择，每 8 步把每层最多两个更热的
  主机专家与该层最冷的 VRAM 专家互换位置。槽位中的字节换到主机专家的打包位置，内存占用与规划一致。
- 在 CPU 和总线之间拆分每层的未命中（Strata 的 PCIe share）经过测量后已删除：主机线程数在 10 个以上时，它比把所有
  未命中都交给 CPU 更慢（每层 1 个未命中交给 CPU 时为 56.2/41.1/49.0），因为复制位于 GPU 的关键路径上，而 CPU 的工作
  与之重叠。Strata 报告该拆分只在 CPU 线程池很小时才有收益。

引擎现在也能读取 ISTA 的 `Q2_0` 文件：warp-per-row 内核中加入了 Q2_0、Q4_0 和 Q5_0 解码器；为 BF16 的超连接和 PLE
value 矩阵加入了使用 F32 激活的 BF16 内核；为输出行很少的稠密投影加入了 split-K（10240 -> 320 的超连接 down 投影之前
只用 80 个 warp 运行）。没有 split-K、Q2_0 仍按整块 64 值划分时，引擎运行 `Q2_0` 只有 55.9/43.1/56.9 tok/s，低于
ggml_cuda。

RTX 5090（13.6 CPU 配额），`requests.jsonl`（code / prose / list，各 256 token，贪心，无 MTP），固定路由画像，各运行一次：

| 文件、后端 | code | prose | list |
| --- | --- | --- | --- |
| UD-Q2_K_XL，ggml_cuda 分层 | 52 | 52 | 48 |
| UD-Q2_K_XL，cuda，仅暂存 | 52.0 | 38.7 | 45.7 |
| UD-Q2_K_XL，cuda，主机专家 | 70.6 | 47.9 | 64.5 |
| UD-Q2_K_XL，cuda，主机专家 + `TS_MOE_TIER_ADAPT=1` | 71.6 | 50.8 | 77.4 |
| `Q2_0`，ggml_cuda 分层 | 82.6 | 46.4 | 88.4 |
| `Q2_0`，cuda，主机专家 | 94.6 | 65.6 | 97.3 |
| `Q2_0`，cuda，主机专家 + `TS_Q4E_HC_Q8=1`（Strata 的 Q8_0 超连接读取） | 106.0 | 70.4 | 109.1 |

一个 `Q2_0` 步骤的 GPU 时间（未捕获，开启引擎的阶段计时）约为 11 ms（`TS_Q4E_HC_Q8=1` 时为 9.9 ms，其超连接阶段为
2.3 ms）：超连接 3.3 ms，路由专家 2.0，共享专家
1.2，GDN 投影 1.1，注意力输出 0.9，router 0.7，GDN 核心 0.7。它读取的权重按显卡带宽约需 2.3 ms；超连接和共享专家阶段
主要耗在内核边界上，这正是 Strata 融合内核领先的地方。

上面这些 `Q2_0` 数据其实是在**未捕获**状态下跑的。第 10 层共享专家的 down 投影是 IQ4_NL，输入宽度 640；decode 尺寸的稠密内核原先只在
256 的倍数宽度上接受 IQ4_NL，于是第一次捕获就失败，此后引擎每步都逐个发射内核（日志 `decode steps run uncaptured`）。现在对按块解码
的格式（Q4_0、Q5_0、Q8_0、IQ4_NL、MXFP4）只要求整 32 值块。捕获后，普通长生成 decode 从 98 提升到 103 tok/s：这一步受 GPU 限制，
而不是受内核发射限制。

#### `--backend cuda` 上的投机解码，2026-11-07

- **MTP 头。** `--draft-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` 把共享 NextN 块挂到直接引擎上，全部使用主干的内核：
  - token 行嵌入到全部四路流；
  - 每路流拼接 `[rms(e) * enorm, rms(h_s) * hnorm_s]`，由两次跨步拷贝排布；
  - `eh_proj` 按 token x 流的行运行；
  - 接着是该块的注意力（每个序列有自己的 KV）和 MoE；
  - 最后是它自己的输出混合器，再接主干的 LM 头。

  草稿器读取的是输出混合器之前的四路主干流，与 GGML 后端一致。在合成夹具上，连续三步草稿的 logits 与原生 MTP 执行器的相对误差在
  0.5-0.8% 以内，argmax 相同。
- **验证窗口**最多 8 行，作为一个 ubatch 运行，返回每一行的 logits 和流；按（序列、QSA 阶段、行数）捕获为 CUDA graph。被接受的前缀
  通过在其上重放递推来提交，与对同样 token 的普通 decode 逐位一致。
- **一次融合发射**完成半层的超连接 scatter 和下一个混合器的第一遍，每步约少 95 次发射，逐位一致。

RTX 5090，`Q2_0` 加 `TS_Q4E_HC_Q8=1`，与上面对比使用同一客户端：

| 配置 | 短对话 TTFT / decode | 长生成 decode | 4K TTFT | 16K TTFT | 缓存后续轮 TTFT |
| --- | --- | --- | --- | --- | --- |
| 普通，未捕获（修复前） | 0.11 s / 65 | 98.1 | 2.67 s | 11.4 s | 0.12 s |
| 普通，已捕获 | 0.10 s / 69 | 103 | 2.70 s | 11.4 s | 0.11 s |
| MTP，窗口 3，已捕获 | 0.13 s / 62 | 110（接受率 87%） | 3.36 s | 14.2 s | 0.13 s |
| Strata，MTP | 0.24 s / 114 | 306 | 0.92 s | 2.75 s | 0.12 s |

MTP 目前收益不大，因为 4 行的验证窗口需要 27-32 ms，约等于三次 decode；一步草稿 0.62 ms，融合的追赶加首步 0.88 ms。MTP 头的
2.9 GiB（Q8_0 专家）占用了专家槽位的显存，常驻路由从 97.6% 降到 95.0%，CPU 要计算的缺失专家约翻倍；而验证窗口的各行缺失的专家
是单行 decode 的四倍，GPU 在每一层都要等 CPU。同样的原因，挂上该头后 prompt 需要暂存更多专家，读取也更慢。

4 行验证窗口的 GPU 时间分布（阶段计时，未捕获，与 1 行对比）为 18.5-23.6 ms 对 10.9 ms：路由专家 5.8-10.7 ms 对 3.1 ms；
稠密投影和 LM 头随行数增长：注意力投影 1.8 对 0.33 ms，GDN 投影 1.9 对 1.1 ms，LM 头 1.1 对 0.3 ms，因为 decode 尺寸的稠密内核
对每个激活行都重读一遍权重行。把窗口缺失的专家改为经总线暂存、而不是由 CPU 计算，窗口仍是 27-30 ms。
所以下一步是一次读取权重行即可服务多行的稠密内核，以及融合的专家内核，而不是 CPU 一侧。

更大的 prompt ubatch（2048 行，默认 512）让每个缺失专家每 2048 行而不是每 512 行暂存一次：4K prompt 从 2.70 s 降到
1.75 s，16K 从 11.4 s 降到 7.5 s（2,290 tok/s）。它的 scratch 从专家槽位中占去 1.2 GiB（常驻路由从 97.6% 降到 96.6%），普通 decode
从 103 降到 98 tok/s。Strata 读取同样的 prompt 用时 0.92 s 和 2.75 s。

#### 移植 Strata 的验证窗口，2026-11-08

Strata 在同一块 RTX 5090、同一个 `Q2_0` 文件上的自测（`STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1`）：验证窗口平均 2.4-2.75 行
（`--spec 4 --spec-min-p 0.5`），每个窗口 GPU 时间 7.2-7.7 ms，产出 1.9-2.3 个 token。99.8% 的路由专家命中其显存缓存（缓存每个窗口都在
自适应调整），因此每个窗口 CPU 只需计算约 16 个专家。已移植的内容（每项都相对它之前的改动测量）：

- **门铃跳过。** 若一层所选专家都有显存槽位，就不再通知主机：publish 内核在设备内存中记录这一点，wait 立即返回；以前每一层都要等主机回应，
  Nsight 跟踪中占 GPU 时间的 20%。结果逐位一致。
- **每个窗口只读一次稠密权重。** 以 warp 逐行计算的格式（Q2_0、Q4_K、Q5_K、IQ4_XS 等）的验证行改为所有行共用一个 block、每个输出行一个 warp：
  4 行窗口的 LM 头从 1.11 ms 降到 0.48 ms，与单行内核的求和逐位一致。
- **共享专家使用独立 stream。** 在 decode 步和验证窗口中，它与路由器、路由专家并行，在合并处汇合，都在捕获的 graph 之内；逐位一致。
- **短专家行。** 640 宽的专家 down 投影改为每行 8 个 lane，而不是一个 warp。
- **按文件中的 BF16 读取路由器**：字节数是 F32 展开的一半，求和相同。
- **更小的草稿专家。** `TS_Q4E_MTP_EXPERTS=q2_0` 在加载时重新量化 MTP 头的专家（Strata 的草稿层就是这样发布的）：2,550 MiB 降到 675 MiB，
  空出的空间留给目标模型的专家；对 GGML 后端同样适用。
- **该模型在所有后端上的逐 token 草稿门限为 0.5**（Strata 的 `--spec-min-p`）：头不确定的草稿要付出一整行验证的代价；`--spec-pmin` 仍可覆盖。
- **为验证窗口启用自适应驻留。** 门铃内核在设备上统计每层的专家选择；每 4 次前向（decode 步、验证窗口、批量步都算）最多做 8 次交换，按收益从大到小，
  把一层中最常被选的主机专家与最少被选的显存专家互换。以前自适应只在单 token 步之后运行，因此在 MTP 下从不运行；实际命中率约 88%，而路由
  profile 预测为 96.8%；自适应使缺失减半。自 2026-11-08 起默认开启（输出会依赖历史；`TS_MOE_TIER_ADAPT=0` 关闭），可用 `TS_MOE_TIER_ADAPT_EVERY` 与
  `TS_MOE_TIER_ADAPT_SWAPS` 调整。

RTX 5090，`Q2_0`，`TS_Q4E_HC_Q8=1`，MTP `--spec-draft 3`，同一客户端（长生成是连续三次约 1,190 token 的回答；自适应的运行会随学习而变快）：

| 配置 | 长生成 decode | 4K TTFT | 16K TTFT | 4 行验证 | 每个 4 行窗口交给 CPU 的专家 |
| --- | --- | --- | --- | --- | --- |
| 本轮之前的 MTP（已捕获） | 109-112 | 3.36 s | 14.2 s | 23.9 ms | |
| 上述除自适应外的全部改动，Q2_0 草稿专家 | 115-125 | 3.02 s | 12.7 s | 21.1 ms | 229 |
| ……再加 `TS_MOE_TIER_ADAPT=1` 和 0.5 门限 | 132-167 | 2.99 s | 12.4 s | 18.3 ms | 123 |
| 同上，32K 上下文（`MAX_CONTEXT=32768`） | 145-180 | 2.53 s | 10.6 s | 15.5 ms | 52 |
| Strata，MTP（131K 上下文，int8 KV，常驻 32K） | 306 | 0.92 s | 2.75 s | 2.5 行约 7.5 ms GPU | 约 16 |

32K 那一行说明 131K 上下文的 F16 注意力缓存要占去 2.9 GiB 专家槽位；Strata 的 KV 用 int8，并且只把最近 32K 个位置放在显存里。32K 下一个
4 行窗口剩下的时间：专家（含 CPU 部分）3-4 ms，GDN 投影 1.9 ms，注意力投影 1.8 ms，超连接 3.1 ms，路由器 1.2 ms。

在 Mac 上（M5 Pro 48 GB，`ggml_metal`，`Q2_0`，MTP，32K）草稿一侧的改动同样适用：

| 配置 | 长生成 decode | 4K decode | 16K decode | 接受率（代码 / 散文 / 列表） |
| --- | --- | --- | --- | --- |
| 门限 0.15，Q8_0 草稿专家（之前） | 25.4-26.8 | 25.3-27.5 | 24.7-26.3 | 88 / 66 / 70% |
| 门限 0.5，Q8_0 草稿专家 | 29.9-31.0 | 30.7-36.2 | 27.5-30.3 | 90 / 72 / 79% |
| 门限 0.5，Q4_0 草稿专家（`TS_Q4E_MTP_EXPERTS=q4_0`） | 29.3-30.4 | 32.0-37.5 | 29.0-34.4 | 90 / 72 / 81% |
| 门限 0.5，Q2_0 草稿专家 | 29.1-30.6 | 29.6-35.5 | 29.5-32.6 | 89 / 68 / 80% |

Metal 的专家分层位于统一内存中，按其预读窗口工作，因此上面的自适应只适用于 CUDA。

#### 直接引擎上的 Q8_0 KV 缓存，2026-11-08

在直接引擎上，`--backend cuda` 默认使用 `q8_0` KV 缓存，除非 `--kv-cache-dtype` 指定其他类型（`f16` 保持 F16）：12 个注意力层的 K、V 以 int8 编码保存，每 32 个值一个 F16 缩放（ggml 的 Q8_0
算法；编码与缩放分开存放，一个 lane 一次读入自己的 8 个编码），字节数是 F16 缓存的一半，规划器把省下的显存交给专家槽位。`q4_0` 会在
stderr 上说明后改用 F16。与 F16 缓存相比，合成测试模型的 logits 相对变化 3.7e-3 到 4.8e-3；Q8_0 缓存上的验证窗口与同一缓存上的普通
decode 完全一致。

> 这个引擎已随 #371 删除，它的 `q8_0` 默认值也随之取消。现在承载 `--backend cuda` 的运行时为 Flash Next 保留 F16 缓存，除非
> `--kv-cache-dtype` 指定其他类型。在 CUDA 执行器上，QSA 层的索引键、QSA 选择和稀疏注意力只读取 F16 缓存，而 qwen4exp 只能以整图
> 前向运行（没有逐算子路径），因此运行时无法在 `--backend cuda` 上以 `q8_0` 缓存运行 Flash Next：显式指定
> `--kv-cache-dtype q8_0` 时模型可以加载，但第一步会失败并报告 `qwen4exp runs only as graphs on the shared runtime, which this
> step cannot use (KV dtype Q8_0 with qwen4exp's attention routes on this backend's executor).`。该执行器的整图完全不接受 `q4_0`
> 缓存，因此 `q4_0` 也会同样失败（`KV dtype Q4_0 on this backend's executor`）。在 `--backend cuda` 上运行 Flash Next 时请保持
> `f16`。

同一会话，RTX 5090，`Q2_0`，`TS_Q4E_HC_Q8=1`，MTP（Q2_0 草稿专家），`TS_MOE_TIER_ADAPT=1`，131K 上下文：

| KV 缓存 | 显存中的专家（profile 路由覆盖） | 长生成 decode | 4K TTFT / decode | 16K TTFT / decode | 4 行验证 | 每窗口 CPU 专家 |
| --- | --- | --- | --- | --- | --- | --- |
| F16 | 15,901（96.9%） | 123-162 | 2.99 s / 87-96 | 12.5 s / 63-78 | 17.9 ms | 113 |
| `q8_0` | 17,085（98.0%） | 135-165 | 2.67 s / 98-104 | 11.1 s / 84-85 | 16.9 ms | 82 |

#### Prompt 分组、拆分注意力与更轻的 MTP 追赶，2026-11-08

在 RTX 5090 上对 4K prompt 做的阶段计时剖析显示了直接引擎的时间去向。每个 512 行 prompt ubatch 的 311 ms GPU
时间里，路由专家占 197 ms，几乎全部用于经总线暂存没有显存槽位的专家，而下一个 ubatch 又会把其中大部分再暂存一次。prompt
结束后，第一次起草要让整个 prompt 走一遍完整的 MTP 层（覆盖整个 prompt 的注意力和每一行的专家：4K prompt 后 59 ms，16K
prompt 共 320 ms，最后一部分计入回答的 decode 时间）。4 行验证窗口中 12 个注意力层在 4K 上下文耗时 2.4 ms，16K 时 4.9 ms：
每个头每行一个 block，逐个依次读取最多 2,051 个单元格。改动如下：

- **按层读取 prompt**（默认每组 4096 行；单 GPU、启用专家驻留时）。每一层先跑完组内所有 ubatch 再进入下一层，
  并在这些 ubatch 之间保留已暂存的专家（`ts_dsv4_moe_stage_copy_from` 只复制某个 ubatch 新增的专家），所以缺失专家每层每组只经总线
  传输一次。logits 与按 ubatch 顺序逐位一致（`APromptReadLayerByLayer_AnswersBitForBitAsUbatchOrder`）。组的流共 160 MiB，占用
  专家槽位（驻留 16,954 个而不是 17,085 个，profile 路由覆盖 97.9% 而不是 98.0%）。
- **拆分注意力**（默认 16 份）。decode 规模中超过 256 个单元格的行把它们分给 16 个 block，最后完成的 block
  合并各部分结果（flash decoding），全部在捕获的图内。更短的行整行计算，与之前逐位一致；更长的行只有浮点重结合带来的差异（测试
  上限为相对误差 1e-4），验证行仍然算出与各自 decode 步相同的结果。
- **只写 K/V 的 MTP 追赶**（默认开启）。追赶的行只写入 MTP 层的 K/V；层的其余部分只在最后一行起草时为它
  运行（Strata 的 `record_front` / `record_rest`）：4K prompt 后从 59 ms 降到 23 ms，16K prompt 共从 320 ms 降到 45 ms。
- **在设备上做贪心验证**（默认开启）。普通贪心采样器直接从捕获窗口中的 argmax 内核取得每个验证行的首个
  最大值，而不是让每行 1 MB 的 logits 经总线传到主机再扫描。token 完全相同。
- **设备上的草稿链**（默认开启；单 GPU、无采样惩罚）。一个窗口的草稿作为一条链运行：挑选内核取得每一步的首个
  最大值 token 及其 top-10 置信度并送入下一步，主机每个窗口只调用一次，也不读取草稿 logits。每个窗口的起草时间从 2.1-2.2 ms 降到
  1.9-2.1 ms；端到端数字仍在运行间噪声范围内（短对话 74-102，长生成 141-175，4K 108-131，16K 154-170 tok/s）。一个草稿步的大部分
  时间是 GPU 工作（覆盖 248K 个 token 的 LM head）。
- **Q2_0 的 prompt 行走张量核**（默认开启）。ISTA 把部分注意力投影、多数共享专家和 PLE key 存为
  `Q2_0`，共享的 prompt 路径不能解码它们，所以这些 prompt 行原先走 warp-per-row 内核，每行都要重读一次权重（4K prompt 中占 0.23 s
  GPU 时间）。现在为本次调用把权重反量化为 F16 副本并使用 cuBLAS GEMM：4K TTFT 从 1.85 s 降到 1.69 s，16K 从 7.4-7.5 s 降到
  6.7-6.9 s，decode 不变。
- **自适应驻留从 prompt 学习**（`TS_MOE_TIER_ADAPT_PROMPT_SWAPS`，默认 64）。在设备上统计 prompt 的专家选择，按 128 行的分量计入，
  并在回答 decode 之前让它最常选中的主机专家最多交换 64 个进入显存。16K prompt 之后，每个窗口交给 CPU 的专家从 156-200 个降到
  64-136 个；4K prompt 之后基本不变。

RTX 5090，ISTA `Q2_0`，`TS_Q4E_HC_Q8=1`，MTP（Q2_0 草稿专家，`--spec-draft 3`），q8_0 KV，自适应驻留，131K 上下文，相同客户端和
场景，每项重复 3 次（TTFT / decode tok/s；每次运行均 15/15 PASS）：

| 运行 | 短对话 | 长生成 | 4K prompt | 16K prompt | 多轮首次 TTFT |
| --- | --- | --- | --- | --- | --- |
| 改动前（2026-11-08 上午） | 0.10 s / 62-80 | 130-167 | 2.65 s / 79-115 | 11.1 s / 74-85 | 1.75-1.87 s |
| prompt 分组、拆分注意力、只写 K/V 的追赶 | 0.10 s / 63-78 | 141-173 | 1.85 s / 89-129 | 7.5 s / 137-141 | 1.24-1.30 s |
| ……再加设备上的贪心验证 | 0.10 s / 69-74 | 142-179 | 1.78-1.86 s / 96-132 | 7.5 s / 132-153 | 1.27-1.30 s |
| ……再加从 prompt 学习的驻留（即现在的默认） | 0.08-0.10 s / 75-96 | 137-175 | 1.77-1.86 s / 112-137 | 7.3-7.5 s / 152-164 | 1.24-1.28 s |
| Strata（MTP `--spec 4`，int8 KV 且 32K 常驻，开启 route tail skip） | 0.24 s / 93-115 | 300-307 | 0.92 s / 376-408 | 2.75 s / 387-421 | 1.08-1.18 s |

剩余差距。长 prompt 之后，4 行窗口仍有 100-270 个专家交给 CPU，每个让窗口多花 40-50 us（有 20 个 CPU 专家时 4 行窗口耗时
12.7 ms，有 170-270 个时 20-22 ms）。Strata 每轮最多交换 96 个专家（这里 `TS_MOE_TIER_ADAPT_SWAPS=96` 让 4K 请求之后的 16K 请求
降到约 50 个，但每轮复制期间 GPU 都要停下等待），并跳过窗口每一行都以第 7 名或更低排名路由到的缺失专家（`STRATA_ROUTE_TAIL_SKIP=7`，
默认开启，会改变输出）。prompt 读取速度仍是 2,150-2,250 tok/s，而 Strata 为 4,360-5,950，且 Strata 的窗口多容纳第五个 token
（`--spec 4`）。

#### 直接引擎上的 route-tail skip（默认开启），2026-11-08

Strata 默认跳过一个窗口只在尾部路由到的缺失专家（`STRATA_ROUTE_TAIL_SKIP=7`）。直接引擎现在也这样做（`TS_MOE_ROUTE_TAIL_SKIP`，
默认 7；`TS_MOE_TAIL_SKIP_MAX_CACHED`，默认 90；开关名与 GGML 后端的专家分层共用）。在 decode 步或验证窗口中，窗口每一行都以
0 起始排名 7 或更低（Flash Next 10 个中的第 8 到第 10 个）路由到的主机专家（没有显存槽位）既不由 CPU 计算也不等待。它的路由
不贡献任何值，权重不重新归一化，因此回答成为近似结果（Strata 在 2-3 bit 包上测得 KL 0.003-0.006，top-1 一致率约 98%）。门铃
内核（其 route-tail 形式，现已删除）据此决定一层是否需要唤醒主机，所以缺失专家全在尾部的层不产生往返；主机服务器据此处理被
唤醒层的槽位。所有专家都驻留、90% 或更多专家有槽位、以及处理 prompt（prompt 会暂存每条路由）时不启用。
`TS_MOE_ROUTE_TAIL_SKIP=0` 计算每条路由；一致性测试固定使用该值。

RTX 5090，ISTA `Q2_0`，MTP，同一构建和客户端，各重复 3 次（TTFT / decode tok/s；两者均 15/15 PASS）：

| route-tail skip | 短对话 | 长生成 | 4K prompt | 16K prompt | 4K / 16K 之后每窗口 CPU 专家 |
| --- | --- | --- | --- | --- | --- |
| `0`（每条路由） | 0.08-0.10 s / 87-113 | 140-175 | 1.62-1.70 s / 119-144 | 6.75-6.87 s / 150-170 | 185-242 / 95-147 |
| `7`（默认） | 0.08-0.11 s / 83-99 | 153-188 | 1.62-1.70 s / 128-176 | 6.76-6.87 s / 163-183 | 128-140 / 42-96 |
| Strata（其默认 `7`） | 0.24 s / 93-115 | 300-307 | 0.92 s / 376-408 | 2.75 s / 387-421 | |

同日尝试后放弃：一个把同一 KV 头的查询头放进同一 block 的 prompt 注意力内核（每个单元格的 K、V 只读入共享内存一次，每个头的
在线 softmax 由一个 warp 完成）读取 4K prompt 用时 1.72 s，对比 1.69 s；16K 为 7.0 s 对比 6.8 s。一个 warp 依次处理一个头的所有
单元格，比八个 warp 分担更慢。

#### 不再停顿的自适应驻留，2026-11-08

CPU 计算的每个专家让验证窗口多花 40-50 us，而长 prompt 之后每轮 8 次的阻塞交换在很多窗口里仍留下 100-170 个这样的专家（每轮
96 次，即 `TS_MOE_TIER_ADAPT_SWAPS=96`，追得更快，但复制期间 GPU 要停下）。现在一轮与 decode 并行（`TS_MOE_TIER_ADAPT_ASYNC`，
默认开启；Strata 的重叠自适应层）：它的复制放在独立的 stream 上，分三步，每步相隔一个前向边界，所以窗口的表从不指向正在传输的
字节。先把每次交换的两个专家复制到 prompt 暂存区（decode 时空闲），然后表切换到这些副本，同时副本复制到最终位置（热专家进入冷
专家的槽位，冷专家进入热专家的主机打包位置），最后表切换到最终位置。prompt 或宽步会先完成正在进行的一轮。没有了停顿，一轮可以
交换 64 个。

RTX 5090，ISTA `Q2_0`，MTP，相同客户端，各重复 3 次（TTFT / decode tok/s；15/15 PASS）：

| 自适应 | 短对话 | 长生成 | 4K prompt | 16K prompt | 4K / 16K 之后每窗口 CPU 专家 |
| --- | --- | --- | --- | --- | --- |
| 每轮 8 次阻塞交换 | 0.08-0.10 s / 88-102 | 154-182 | 1.62-1.70 s / 135-160 | 6.71-6.88 s / 167-184 | 115-171 / 69-98 |
| 每轮 64 次重叠交换（2026-11-10 之前的默认） | 0.07-0.09 s / 75-110 | 174-179 | 1.61-1.69 s / 137-188 | 6.76-6.81 s / 183-198 | 31-146 / 26-33 |
| 每轮 96 次重叠交换 | 0.07-0.09 s / 82-100 | 169-180 | 1.61-1.69 s / 151-193 | 6.71-6.79 s / 151-193 | 32-96 / 17-28 |

#### 更大的自适应轮次，2026-11-10

与 decode 重叠的一轮最多可以交换暂存槽位所能承载的数量（Flash Next 为 254），默认预算从 64 改为 256（设置了
`TS_MOE_TIER_ADAPT_SWAPS` 时仍用于每一轮）。长 prompt 的回答所路由的专家与 prompt 之前驻留学到的不同，每轮 64 次时，
很多窗口仍缺失这些专家。让主机计算每个缺失的专家来统计：序列中第一个 16K 回答在窗口 1-8
每窗口缺失 49 个，窗口 17-64 为 21 个；每轮 256 次时为 13-17 和 5-6。在 prompt 结束时让 GPU 等待、把 prompt 的专家换入
（原型，未合并）效果更小（32 / 5），且每个 4,096 token 的预填充块增加 50-280 ms TTFT。

RTX 5090，ISTA `Q2_0`，MTP：四个 prompt（4K、16K、4K、16K token 的仓库文本），每个回答 768 token 的摘要；两组各 3 轮
轮换；每个 prompt 之后按窗口位置的 4 行验证窗口耗时中位数（ms）：

| 每轮交换数 | 窗口 1-8 | 9-16 | 17-64 | 65-256 |
| --- | --- | --- | --- | --- |
| 64（2026-11-10 之前） | 13.41 / 12.73 | 11.54 / 11.53 | 11.01 / 10.63 | 10.64 / 10.25 |
| 256（默认） | 10.88 / 10.86 | 10.67 / 9.36 | 10.70 / 10.25 | 10.49 / 10.25 |

其他方面（各 3 轮交替）：engine bench 的 16K TTFT 中位数 3.28 -> 3.15 s，四个并发请求 152-175 -> 150-191 tok/s；长回答之后
紧接的 16K prompt 预填充不变（同步的分阶段耗时：路由专家 772 -> 781 ms，全部阶段 3,951 -> 3,885 ms；TTFT 4.22-4.26 ->
4.12-4.24 s）。不增加显存（一轮借用 prompt 暂存区），请求期间总线传输更少（主机到设备 111-129 GB，64 时为 133-192），
因为需要暂存的缺失专家更少。

#### 提前暂存 prompt 的下一层，2026-11-08

按层读取时，4K prompt 仍要花 0.26 s GPU 时间在自己的 stream 上暂存每层的缺失专家，该层等待复制内核。现在暂存区分成两半，各有
自己的计划（默认开启）：一层在存放其专家的那一半上运行时，复制引擎把下一层的所有主机专家拷入另一半。
主机按主机索引顺序打包存放一层的专家，这正好就是暂存槽的顺序，所以每个矩阵只需一次 2D 复制，计划（槽位、列表、指向副本的该层
表）由主机写入；下一层等待这些复制，而不是按 ubatch 暂存。一半在两层之后、它的层取消暂存后再被复用。主机专家放不进一半的层（5090
运行中每层最多 228 个，一半为 256 个）在整个暂存区上按 ubatch 暂存。内核读取的字节相同，所以 prompt 结果逐位一致（prompt 分组
测试现在也覆盖它）。第一个版本在第二个 stream 上使用复制内核：它的 block 占着该层需要的 SM 等待总线，4K prompt 用了 1.82 s。

RTX 5090，ISTA `Q2_0`，MTP，相同客户端，各重复 3 次（TTFT / decode tok/s；15/15 PASS）：

| prompt 暂存 | 短对话 | 长生成 | 4K prompt | 16K prompt | 多轮首次 TTFT |
| --- | --- | --- | --- | --- | --- |
| 按 ubatch（重叠交换之后） | 0.07-0.09 s / 75-110 | 174-179 | 1.61-1.69 s / 137-188 | 6.76-6.81 s / 183-198 | 1.09-1.15 s |
| 提前暂存下一层，复制内核 | 0.07-0.09 s / 84-105 | 168-189 | 1.82-1.84 s / 98-148 | 7.37-7.39 s / 194-199 | 1.27-1.33 s |
| 提前暂存下一层，复制引擎（默认） | 0.07-0.09 s / 72-102 | 172-174 | 1.44-1.46 s / 135-146 | 5.84-5.87 s / 173-195 | 0.89-0.95 s |

#### 两个受延迟限制的 decode 内核，2026-11-08

一次长生成的 nsys 采样（RTX 5090，ISTA `Q2_0`，MTP）显示有两个内核在等待各自的加载。草稿步的挑选在一个 1,024 线程的 block 中
读取 248,320 个 logits：每步 115 us，每个窗口两到三步。现在每 1,024 个 logits 一个 block，各自保留其片段中最大的十个值和
最大值的首个索引，再由一个 block 按相同规则合并这些候选：12.8 + 12.0 us，token 和置信度逐位
一致。BF16 router（512 x 2560，每个专家一个 warp）每个 lane 一次只发出一个加载；现在保持四个加载在途，求和顺序不变：4 行的层
14.2 -> 12.6 us。合计约占约 13 ms 窗口中的 0.3 ms，在下面客户端的运行间噪声之内；窗口受 CPU 计算的缺失专家（三分之一的层窗口
要为它们等待 85-135 us）以及专家和稠密内核限制。

同一轮中尝试后放弃的：多行稠密内核每个权重单元只读一次、每行一个和（每次调用 18.9 us，现有内核 17.8 us：它对一行的后续遍历
已命中 L1；表中第二行的构建包含它）；decode 专家按专家分组，使窗口中共享同一专家的 slot 只读取一次（验证窗口 12.8-13.1 ms，不分组 10.3-11.6 ms：
负责的 block 串行处理其 slot，网格也变小）；以及让主机专家线程组在层之间自旋而不是睡眠（无变化：一层的等待是专家的计算，
而不是唤醒）。

相同客户端，各重复 3 次（TTFT / decode tok/s；15/15 PASS）：

| decode 内核 | 短对话 | 长生成 | 4K prompt | 16K prompt | 多轮首次 TTFT |
| --- | --- | --- | --- | --- | --- |
| 之前（提前暂存下一层 prompt） | 0.07-0.09 s / 72-102 | 172-174 | 1.44-1.46 s / 135-146 | 5.84-5.87 s / 173-195 | 0.89-0.95 s |
| 两阶段挑选、router 加载在途 | 0.07-0.09 s / 82-102 | 169-182 | 1.38-1.44 s / 140-185 | 5.79-5.86 s / 189-193 | 0.89-0.95 s |

#### 在 tensor core 上计算 prompt 注意力，2026-11-08

prompt 的注意力原来每个 query 头和行一个 block，block 的 warp 每次对一个 cell 做一次 warp 宽的点积；共享一个 KV 头的 12 个
query 头各自重新加载并展开每个缓存的 key 和 value。这占 4K prompt 的 0.18 s，而 16K prompt 的每一行都要关注 2,051 个 cell。
现在 prompt 大小的调用每个行和 KV 头运行一个四 warp 的 block（默认开启）：该组的 query 头是一个 16 行
tensor core tile 的行，每个 warp 把 16 个 cell 的 key 再把 value 在共享内存中展开为 F16 一次，S = QK^T 和 O += PV 在
`mma.sync` 上运行（F16 操作数，F32 累加），配合在线 softmax；最后合并各 warp。decode 步和验证窗口保持原内核，所以验证行仍与
它自己的 decode 步结果一致。操作数舍入到 F16：在测试 fixture 上 prompt 的 logits 相对变化 4e-3 到 5e-3（`q8_0` 缓存相对
F16 变化 4e-3 到 5e-3），内核本身每行与 F32 内核相差不超过 5.3e-4（`Q4eAttentionMmaTests`）。需要 sm_80 或更新且模块为该 GPU 构建；提交的
compute_75 基线没有 tensor core 实现，此时引擎提示一次并保留旧内核。

RTX 5090，ISTA `Q2_0`，MTP，相同客户端，各重复 3 次（TTFT / decode tok/s；15/15 PASS）：

| prompt 注意力 | 短对话 | 长生成 | 4K prompt | 16K prompt | 多轮首次 TTFT |
| --- | --- | --- | --- | --- | --- |
| 每个头和行一个 block | 0.07-0.09 s / 82-102 | 169-182 | 1.38-1.44 s / 140-185 | 5.79-5.86 s / 189-193 | 0.89-0.95 s |
| tensor core（默认） | 0.07-0.09 s / 91-99 | 161-187 | 1.23-1.29 s / 99-161 | 4.99-5.08 s / 187-198 | 0.81-0.85 s |

#### 默认使用 1024 行的 prompt ubatch，2026-11-08

在提前暂存下一层、注意力改用 tensor core 之后，prompt ubatch 每次调用的固定开销（分组内核每 32 行一遍都要解码每个专家的权重、
一层的固定启动和同步）占比变大，1024 行的 ubatch 让 4K prompt 快了 17%。引擎现在默认每次前向 1024 行 prompt。更大的 scratch 占用 345 个专家槽位（VRAM 中 16,609 个而不是 16,954 个，覆盖 97.6% 而不是
97.9% 的 profile 路由）；长生成在运行间噪声之内。

RTX 5090，ISTA `Q2_0`，MTP，同一构建，相同客户端，各重复 3 次（TTFT / decode tok/s；15/15 PASS）：

| prompt ubatch | 短对话 | 长生成 | 4K prompt | 16K prompt | 多轮首次 TTFT |
| --- | --- | --- | --- | --- | --- |
| 512 | 0.07-0.09 s / 89-110 | 174-177 | 1.29 s / 121-155 | 5.05 s / 178-199 | 0.81-0.85 s |
| 1024（默认） | 0.07-0.09 s / 80-118 | 168-179 | 1.07-1.08 s / 114-185 | 4.16-4.19 s / 182-189 | 0.63-0.68 s |
| Strata（11-07） | 0.24 s / 93-115 | 300-307 | 0.92 s / 376-408 | 2.75 s / 387-421 | 1.08-1.18 s |

#### 只解码一次的稠密内核，2026-11-08

在 RTX 5090 上，验证窗口的稠密投影只有 0.3-0.7 TB/s。在 Flash Next 的形状上对内核做微基准（权重轮换以避开 L2）找到了原因：
多行内核的时间随行数增长（2560 -> 10240 的 IQ4_XS 投影一行 15 us，四行 33 us），因为每个激活行都重新解码每个权重单元，而且
IQ4 的每个半字节都要从查找表做一次字节加载。该包中的 Q3_K 投影（36 个 GDN gate 中的 25 个、18 个 qkv 投影）和
`TS_Q4E_HC_Q8` 的超连接走的是共享的 q8_1 内核，每次调用最多 90 us。

新内核（`TS_DENSE_FAST`，默认开启）每个单元只解码一次——IQ4 查找表放在寄存器中并用 `__byte_perm` 完成查表，与 llama.cpp 的
`get_int_from_table_16` 做法相同——再与每个激活行做点积，按形状每个输出行用 1、2 或 4 个 warp。它覆盖 Q8_0、Q2_0、Q3_K、
Q4_K、Q5_K、Q6_K、IQ4_XS 和 IQ4_NL，也包括 decode 步（一行），所以一行的和只取决于形状，验证窗口中的一行仍与它自己的
decode 步逐位一致（`Dsv4DenseRowInvarianceTests` 要求 2-16 行调用的每一行与单行调用一致，并与反量化权重相符）。router GEMV 每个
专家用一个 256 线程的 block（始终开启；其 `TS_DSV4_GEMV_BLOCK` 开关已在 DeepSeek 的 S11 阶段移除），PLE 和 MTP 的 group norm 改为每个组一个 block（和不变）。

4 行，RTX 5090，冷权重（us）：IQ4_XS 2560 -> 10240 33.4 -> 11.1；Q3_K 2560 -> 10240 32.8 -> 15.4；Q3_K 2560 -> 6144
22.9 -> 10.7；Q4_K 2560 -> 6144 18.9 -> 11.9；Q2_0 2560 -> 12288 18.7 -> 11.9；Q6_K 6144 -> 2560 21.4 -> 11.8；Q8_0
超连接 10240 -> 320 11.5（共享内核）-> 5.1，320 -> 10240 6.5 -> 4.9；2560 -> 151643 的 Q5_K LM head 298 -> 208；BF16
router 12.1 -> 4.4。尝试后更慢的：长输出形状每个输出 2 或 4 个 warp；保留按格式解码、一次遍历中对各行求和的“单遍”内核
（编译器没有共享解码：IQ4_XS 无收益）。

MTP，相同客户端，各重复 3 次（TTFT / decode tok/s；15/15 PASS）：

| 稠密内核 | 短对话 | 长生成 | 4K prompt | 16K prompt | 多轮首次 TTFT |
| --- | --- | --- | --- | --- | --- |
| 之前（d620953d） | 0.07-0.09 s / 84-108 | 166-178 | 1.07-1.08 s / 121-161 | 4.16-4.18 s / 179-189 | 0.63-0.68 s |
| 只解码一次、block router、group norm | 0.07-0.10 s / 86-127 | 202-222 | 1.07-1.08 s / 149-167 | 4.16-4.18 s / 207-217 | 0.63-0.69 s |

#### MTP head 的草稿词表，2026-11-08

每个草稿步都要在全部 248,320 个 token 上运行主干的 LM head：在 RTX 5090 上约占约 1 ms 草稿链中的 270 us。现在草稿链只对
token id [0, 151643) 打分，即 Qwen2 的基础词表；之后的 id 是后来加入的多语言 token
和特殊 token，在英文和中英混合文本中占 0.1-0.2%，纯中文 0.01%。草稿只是提议：验证窗口对所有 token 打分，所以答案不变。在让答案
不依赖历史（`TS_MOE_ROUTE_TAIL_SKIP=0 TS_MOE_TIER_ADAPT=0`）的运行中，开关前后的英文、中文和代码答案完全一致，没有任何 token
超出该子集，接受率变化在噪声之内：英文 58.3 vs 58.4%，中文 55.3 vs 56.0%，代码 85.9 vs 85.2%。草稿步的 head 只读 61% 的行
（约 165 us）。`eng/draft-acceptance.py` 用于这种对比（`run` 向服务器发送提示，`stats` 从其日志统计，`compare` 比较两次运行的
文本）。

同一构建，相同客户端，各重复 3 次（TTFT / decode tok/s；15/15 PASS）：

| 草稿 head | 短对话 | 长生成 | 4K prompt | 16K prompt | 多轮首次 TTFT |
| --- | --- | --- | --- | --- | --- |
| 全部 248,320 个 token | 0.07-0.10 s / 86-127 | 202-222 | 1.07-1.08 s / 149-167 | 4.16-4.18 s / 207-217 | 0.63-0.69 s |
| 151,643 以下的 id（默认） | 0.07-0.09 s / 109-154 | 214-234 | 1.07-1.08 s / 150-183 | 4.16-4.17 s / 203-223 | 0.62-0.68 s |

#### 每行 16 个 lane 的 gate/up 专家，2026-11-08

decode 专家的 gate/up 内核给每个 2560 宽的行一个 warp，以 16 值的 Q2_0 四分之一块遍历，每个 lane 五个相互依赖的步骤，四行依次
处理：在 RTX 5090 上一个 decode 步的十个专家要 22.7 us（相对其字节量 412 GB/s），而它们的 down 投影只要 3.9 us。现在每行 16 个
lane、每个 warp 两行，Q2_0 行按 32 值单元处理（`TS_MOE_GATEUP_HALF`）：4.4 us；4 行窗口的 40 个 slot 44 -> 23 us（其中 25 个
不同时为 14 us）。端到端没有可测的变化：在等待 CPU 专家的层（约三分之一）中，GPU 的专家只是更早算完然后等得更久，其余部分在
运行间噪声之内（长生成 210-224 vs 211-225 tok/s）。单行的普通 decode 步收益最大。

#### 由 GPU 分担缺失专家，2026-11-08

验证窗口中约三分之一的层要等待 CPU 计算缺失专家：主机以内存带宽速度计算每个（专家，行）路由，在 pod 的 7950X 上约 30-35 us，
而 GPU 算完自己的专家后只能等待（nsys 采样中约占 11-13 ms 窗口的 2 ms）。现在 GPU 可以自己接手一部分缺失专家
（每步至多若干个不同专家）：doorbell 内核先规划 GPU 的份额——这些专家的表项指向专家暂存区的 slot，
它们的 id 以 -1 传给主机——并立即为其余专家通知主机；随后暂存复制经总线读取规划好的专家（无论多少行用到，每个专家只复制一次），
GPU 的专家内核把它们与常驻专家一起计算。缺失专家全部由 GPU 接手的层不再敲 doorbell。这些都是设备端状态，捕获的步骤可以重放。

两种规则决定份额。`odd` 只接编号为奇数的专家，因此无论一次调用还选了什么，同一专家总在同一侧，份额足够时验证行与其
自身的 decode 步计算一致（`ExpertResidency_GpuShareOfMisses_VerifiesAsItsOwnDecode`）；`first` 按 slot 顺序接最前面的缺失专家——
接得更多，但一行的专家落在哪一侧取决于窗口。GPU 上的专家按全常驻方式计算，因此输出在主机计算的容差内变化，并且更接近全常驻：
接手全部缺失专家时与全常驻逐位一致（`ExpertResidency_GpuShareOfMisses_AnswersAsAllResident`）。

RTX 5090、ISTA `Q2_0`、MTP、长生成，同一构建与客户端（decode tok/s；4 行窗口的验证耗时与留给 CPU 的专家数，取自阶段计时）：

| 份额 | 长生成 | 4 行验证 | 每窗口 CPU 专家 |
| --- | --- | --- | --- |
| 0（全部缺失专家交给 CPU） | 208-217 | 11.7-13.3 ms | 41-66 |
| 2，`odd` | 214-226 | 11.2-12.9 ms | 20-35 |
| 4，`odd` | 214-232 | 11.3-12.8 ms | 20-33 |
| 2，`first` | 210-232 | 10.9-12.2 ms | 6-13 |

自 2026-11-08 起默认开启（份额 4、`first`）：每步四个缺失专家时 GPU 几乎全部接手（每个
窗口只剩一到三个留给 CPU）。同一客户端，旧构建在其他配置之前和之后各运行一次（ABBA），每项 3 次：

| 构建与份额 | 长生成 | 4 行验证 | 每窗口 CPU 专家 |
| --- | --- | --- | --- |
| 之前（无份额），第一次 | 215-226 | 11.6-13.1 ms | 41-64 |
| 本构建，无份额 | 213-229 | 11.4-13.0 ms | 40-67 |
| 本构建，2 `odd` | 216-236 | 11.1-12.3 ms | 22-35 |
| 本构建，2 `first` | 223-245 | 10.7-12.0 ms | 7-13 |
| 本构建，4 `first`（默认） | 231-239 | 10.7-12.1 ms | 1-3 |
| 之前（无份额），第二次 | 203-227 | 11.7-13.1 ms | 41-67 |

4K 与 16K 的 TTFT 以及多轮对话首轮 TTFT 没有变化（prompt 仍按原方式暂存缺失专家）。nsys 采样（份额 2，`first`）显示了
其中的取舍：doorbell 等待每窗口 2.0 -> 0.28 ms，暂存复制 2.7 ms（经总线约 47 GB/s，在专家内核之前的同一 stream 上）。
让这些复制与常驻专家重叠（为暂存专家再做一遍专家计算）是下一步。

#### 更小的 decode 内核，2026-11-08

逐个内核，结果与之前逐位相同（在 Flash Next 的形状下逐字节比较新旧内核，RTX 5090，CUDA graph 重放）：

- hyper-connection 的 partials（以及融合的 scatter-and-partials）把五个值——平方和与四个 scatter logit——依次做块归约，每次三个
  barrier；现在共用一个 barrier，每个值的求和顺序不变：4 行调用 2.56 -> 1.61 us，每个窗口约 90 次。
- 混合器的 collapse 现在同时写出输出的 q8_1 块，注意力、GDN、共享专家和路由专家的投影直接读取，不再重新
  量化：2.30 -> 1.58 us，路由专家路径上也少一次启动。
- QSA 选择在单个线程上遍历 256 个桶的直方图，每行四遍；改为块级扫描找到同一个桶：4K 上下文 15.2 -> 6.1 us，16K 26.5 -> 18.1 us。
- GDN 前端每个块两个 warp 而不是八个（48-192 个 warp 分到更多 SM）：5.26 -> 4.74 us。

尝试后放弃：拆分注意力中每个 warp 同时装载四个或两个单元（4 行 QSA 行 32.8 -> 38.6 与 37.5 us：寄存器占用降低的并发度超过了
重叠装载的收益）；把路由器的选择保存在 lane 中最后一次写出（4.81 -> 4.74 us，在噪声内）。tensor core 版的验证注意力（窗口各行
共享一次 KV 头单元的读取）没有实现：decode 步也必须运行同一内核，其行才能与验证行一致；而拆分内核处理 4 个 QSA 行约 33 us，
约占一个窗口的 0.4 ms。

#### 常驻 KV 窗口，2026-11-08

在 131K 上下文下，一个序列的注意力缓存与 QSA 索引键占用 RTX 5090 32 GB 中的 2.3 GB（Q8_0 K/V 1.7 GB、原始键 0.4、池化键 0.2），
约合 1,700 个专家 slot。Strata 让每个注意力层只在显存中保留 32K 个单元、其余放在主机内存（`--kv-resident 32768`）；
直接引擎现在为它的 QSA 层做同样的事（仅 Q8_0 KV）：

- 整个上下文的权威 K/V 以常规布局放在锁页、设备映射的主机内存中；显存中只有一个由 4 单元页面组成的窗口和一张页表（页面 -> slot）。
- 一个 decode 步或验证窗口（最多 16 行）每层最多读取 16 x 2,051 个单元：在注意力之前，一个线程块把它要读的每个页面调入显存——命中的
  打上本次调用的时间戳，缺失的分配给本次调用不用的 slot（轮转）——再由一个复制内核经总线读入缺页。两者都在捕获的步骤内执行。
  窗口至少容纳一次这样调用的页面（32,960 个单元；更小的设置会被提高到这个值）。
- K/V 写入内核把每个新单元写入主机副本，并在其页面常驻时同时写入该页面的 slot，因此 slot 永远不会过期（被拒绝的草稿单元会被重新写入）。
- prompt 读取整个上下文：每层在一个全上下文大小的暂存池上运行（每块 GPU 一个，131K 时 143 MB，各层轮流使用），每层、每个 prompt
  分组从主机副本填充一次；ubatch 新写入的单元经 DMA 写回主机副本，并移出窗口。
- 原始索引键改为一个 ubatch 加两个块大小的环形缓冲（一个块的原始键只在池化时读取）；池化键保持完整，因为每一步都要给所有块打分。

读取内核经页表读取，逐单元沿用常驻内核的算术，因此流式层与常驻层逐位一致（`AResidentKvWindow_AnswersBitForBitAsResidentCaches`：
600 个 token 的 prompt 按 128 行 ubatch 读取、150 个选择遍布整个上下文的 decode 步和一个验证窗口，经 448 单元的窗口，与常驻缓存对比）。
默认情况下，只要路由专家无法全部放入显存，引擎就以 Strata 的 32,768 个单元（提高到 32,960 单元的下限）流式运行；能放下时每层全部常驻。

自 2026-11-08 起，在专家无法全部放入显存时默认开启。在 RTX 5090 上（ISTA `Q2_0`、MTP、131K 上下文），窗口为每个序列腾出 1.43 GiB，
减去 136 MiB 的暂存池：显存中的专家从 16,608 个增加到 17,718 个，覆盖的 profile 路由从 97.6% 升到 98.4%。同一构建与客户端，
3 次重复（TTFT / decode tok/s；每个 needle 都被找到）：

| KV | 短对话 | 长生成 | 4K prompt | 16K prompt | 48K prompt | 100K prompt | 多轮首轮 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 全部常驻（`0`） | 0.07-0.09 s / 114-162 | 222-238 | 1.07-1.08 s / 167-172 | 4.16-4.18 s / 234-249 | 12.9-13.0 s / 184-210 | 29.5 s / 158-169 | 0.64-0.67 s |
| 32K 窗口（默认） | 0.07-0.09 s / 119-167 | 234-245 | 1.08 s / 181-185 | 4.38-4.40 s / 224-250 | 13.8-13.9 s / 201-221 | 31.7 s / 170-187 | 0.64-0.67 s |

decode 在所有场景都更快（常驻专家更多；一步缺失的页面很少也很小）。16K 及以上的 prompt 的 TTFT 增加 5-7%：每层的单元在每个
4,096 行的 prompt 分组中复制进暂存池一次，且在 prompt 的 stream 上执行。像专家那样在独立 stream 上提前暂存下一层，可以掩盖其中大部分开销。

#### 并发请求与 Strata 的 standard-v1 负载，2026-11-08

`eng/strata-standard-bench.py` 以 Strata 运行器发送的原样载荷重放 Strata 冻结的 `bench/prompts/standard-v1` 包（Strata 检出
146df3c4，已校验 `MANIFEST.sha256`）：开启思考（`reasoning_effort` xhigh、`preserve_thinking`、`reasoning_budget_tokens` 0），
temperature 1.0、top_p 0.95、top_k 20、每个请求独立的种子、512 token 上限；短、4K、16K 请求各三次，12 个按 Strata 规则评分的
健全性检查，以及三轮每轮四个同时发出的请求。服务器对这些字段的理解与 Strata 相同：GGUF 中的聊天模板就是 Strata 的
`serve/chat_template.jinja`（文本相同），`xhigh` 以 `high` 传入模板，模板再把它映射回 xhigh；`preserve_thinking` 被报告为忽略，
而模板在缺省时的默认值同样是 `true`；预算 0 在两边都表示不限。

并发是差距所在。在专家驻留下，规划只为一个序列的 131K 上下文缓存（2.3 GB）预留显存，第二个请求找不到 slot 只能等待
（"The model has no device slot for another concurrent request"）：同时发出的四个请求依次以单流速度运行，TTFT 为 0.1 / 3 / 6 / 9 s。
lane 数（1-16，默认 1）让规划为相应数量的序列预留显存；并发请求随即拥有各自的 slot 并一起解码。配合常驻 KV 窗口，
一条 lane 约占 1.5 GB（四条 lane：常驻专家覆盖 92.9% 的剖析路由，而不是 98.4%）。

并发请求也一起投机。调度器的每一步先在各自的 slot 上为每个序列起草 MTP 链，再在一次前向中验证所有序列的窗口
（`Q4eCudaEngine.ForwardBatchedVerify`）：递归层从各序列自己的状态扫描它的行，注意力像该序列自己的验证那样发出它的窗口，
提交时为拒绝了草稿的序列重放保留的行。贪心请求从设备取每行的首个最大 token；采样请求取每行的 logits，由各自的采样器抽取
（各序列并行），抽到的 token 与草稿相同就保留该草稿，与单独一步相同。为此先改了两处：

- MTP 块保存自己的 KV，过去拒绝在它从未重放过的位置之后起草，因此与其他请求并排（以普通方式）预填的请求永远无法开启投机，
  并发请求每步只解码一个 token。现在该块在这样的间隔末尾重启自己的缓存（`Q4eCudaEngine.MtpRestart`；位置从重启处计数，
  RoPE 分数只取决于距离），复用前缀的轮次也因此能够投机。
- 不同序列的行很少共享专家，验证成本几乎与行数成正比：4 / 8 / 12 行分别用 9.5 / 14.5 / 24.4 ms，每个草稿约 0.62 被保留。
  三个序列各用 4 行窗口时总计 211 tok/s，而普通批量步约 296。每步默认最多 8 行：
  两个序列各验证 4 行，三或四个序列各 2 行（四个序列时 365 tok/s），更多序列改为普通解码。

批量步（批量 decode 与批量验证）经 CUDA graph 捕获运行，slot 无法分配或增长时会让出显存。

RTX 5090、ISTA Q2_0 加 MTP 头、`--sampling-precedence request`，各三次，总计 tok/s：

| | engine-bench parallel_2 | engine-bench parallel_4 | standard-v1 并发（四个同时） |
| --- | --- | --- | --- |
| Strata `--batch 4` | 214-216 | 293 | 293-329 |
| Strata，单独 | | | 231-243（串行） |
| TensorSharp，本轮开始时（1 lane） | 149-169 | 161-165 | 148-161（串行） |
| TensorSharp，1 lane（默认） | 191-203 | 198-216 | 200-201（串行，每个请求都投机） |
| TensorSharp，4 lane，普通批量 decode | 202-212 | 282-296 | 263-272 |
| TensorSharp，4 lane，批量验证 | 162-196 | 281-286 | 243-258 |

单个请求而言，批量验证每秒解码 92-116 个 token，普通批量 decode 为 79-89。并发轮次中过去四个请求里有一个要等待 3-6 s 才拿到
slot：lane 规划没有计入回退检查点的副本，作为引擎当前选择而被拒绝释放的 slot 再也没有释放，共享的回收逻辑也停在无法释放的
保留 slot 上。修复之后，每个请求的 TTFT 都在 0.62-0.67 s。健全性检查保持 12/12，没有失败的请求。关闭依赖历史的捷径（`TS_MOE_ROUTE_TAIL_SKIP=0 TS_MOE_TIER_ADAPT=0`，关闭 GPU 对缺失专家的份额，并关闭前缀复用）时，
四个同时发出的请求的贪心答案与逐个发出时逐字节相同：4/4，两次单独运行之间也是 4/4。使用默认设置时，即便两次单独运行也会不同
（1/4），这正是路由尾部跳过与自适应驻留的设计。

ggml_cuda 无法在 32 GB 显卡上服务该模型：decode 为 0.5-4.7 tok/s（专家从网络卷读取），四个请求同时到来会在 ggml 内部耗尽显存，
导致进程中止；它没有 ggml_metal 那样的准入检查。

#### 分块计算 prompt 的 DeltaNet 递推，2026-11-09

prompt 的门控 DeltaNet 层原来逐行推进（KdaScan：每个 value 头一个 block，每个 token 对 128 x 128 的状态做一次秩一更新）。
这占 16K prompt 的 0.49 s，而 Strata 只用 0.07 s。现在单个序列 128 行及以上的 prompt 改用 Strata 的分块形式
（默认开启），移植到 `tensorsharp_q4e_kernels.cu`。准备内核以 FP32 为每个 32 token 的块构建 WY
因子（块内三角求解与门控乘积）。扫描内核随后把一个块当作两个小矩阵乘积来应用，而不是 32 次秩一更新；它以 16 个 key 头 x
8 个列 tile 运行，每个 384 个线程，在 GPU 上一波完成，并在共享内存中跨块携带状态。每 2,048 行一个超级块，限制了 scratch
大小（约 25 MB，在第一个长 prompt 时分配）。decode 步、验证窗口、批量步、捕获的图以及不足 128 行的 prompt 保持 KdaScan。
全部保持 FP32，但求和顺序不同：与逐 token 扫描相比，输出相对变化 3e-7，状态每个头最多 6.2e-7（`Q4eGdnChunkedTests`，128、
200 与 4,171 行）。扫描内核每个 block 需要 93,696 字节的 opt-in 共享内存，并需要至少 128 个 SM 的 GPU，使所有 block 一波
完成；SM 更少时会分波运行，反而更慢。不满足条件时引擎保持 KdaScan。

RTX 5090，ISTA `Q2_0`，MTP，模型位于 `/dev/shm`，同一构建（另一组为旧扫描）。三次运行的 TTFT，第一次为
冷启动；引擎基准的长 prompt 与长生成 needle 两组均为 6/6 通过：

| prompt 递推 | 4K prompt（3,541 token） | 16K prompt（14,094 token） | 引擎基准 4K / 16K TTFT | 长生成 |
| --- | --- | --- | --- | --- |
| 逐 token | 1.06 / 0.79 / 0.79 s | 3.36 / 3.35 / 3.35 s | 1.00 s / 4.20-4.22 s | 239-242 tok/s |
| 分块（默认） | 0.99 / 0.71 / 0.70 s | 3.04 / 3.02 / 3.02 s | 0.91 s / 3.79 s | 242-249 tok/s |

#### 在 int8 tensor core 上计算 Q2_0 prompt 专家，2026-11-09

prompt 的路由专家原来在 `ts_dsv4_moe_mma_f32` 上运行。每个 128 token 的组，每个 CTA 都把所属专家的 Q2_0 权重展开为 F16
（scale 乘 code，用浮点运算），把激活也转为 F16，再以 F32 累加运行 F16 `mma.sync`；GeForce 显卡执行这种累加只有 F16
速率的一半。SwiGLU 与 down 乘积的输入是对 F32 缓冲区的单独遍历。这是 16K prompt 中最大的阶段：专家用 1.08 s，而 Strata
用 0.32 s。

Strata 在 int8 tensor core 上计算这些专家，现在已移植（`TS_Q2_0_EXPERTS_INT8`，默认开启），即
`tensorsharp_dsv4_kernels.cu` 中的 `ts_dsv4_moe_q2i8_*`：

- Q2_0 的 code 0..3 原样作为 int8 操作数送入 `mma.m16n8k32`。
- 激活每 32 个值舍入为 int8。scale 为 amax / 127，与 decode 内核的 q8_1 行相同，但保持 F32。每个块存储自身之和的负值，
  因此 code 的 -1 偏移没有代价：一次整数加法就把整数点积精确地变成浮点数。
- 八个特征的 gate 行与 up 行共用一个 m16 tile，因此 SwiGLU 以及把其输出舍入为 down 乘积的 int8 激活都在寄存器中完成。
- Strata 会重新打包权重；这些内核则通过专家驻留表就地读取 GGUF 块。每个流水线阶段用 `cp.async` 复制每行的两个 18 字节
  块（36 字节，位于 4 字节边界）。
- scratch 复用该路线不再写入的 F32 gate/up 输出。
- 需要 sm_80 或更新且模块为该 GPU 构建。在提交的 compute_75 基线上运行 F16 内核。

舍入方式与 decode 内核相同。在模型的专家形状上（`CudaMoeQ2_0Int8Tests`），相对以双精度计算的专家块，int8 内核偏离
9.77e-3，逐 slot 的 q8_1 内核（ggml-cuda MMQ 的算法）偏离 9.73e-3，F16 内核偏离 1.9e-4。

在真实模型上（`Qwen4ExpQ2_0Int8PromptTests`，六个 22 到 12,347 token 的 prompt，关闭依赖历史的捷径），最后一个 prompt
行的 logits 相对 F16 内核变化 4.9e-2 到 1.1e-1。把同样 prompt 的专家放到逐 slot 的 q8_1 内核上运行（ggml-cuda 的算法），
变化为 4.8e-2 到 1.8e-1。使用 int8 时，6 个 prompt 的第一个 token 全部相同，64 token 的贪心续写有 4 个保持一致。另外两个
在几乎打平的位置分开（"1." 对 "-"，"scan through the document" 对 "scan the document"）；q8_1 也在其中第一个位置分开。
F16 对照组两次运行逐位相同。

512 个专家、top 10、1,024 行的一层专家用时从 1.64 ms 降到 0.85 ms。

RTX 5090，ISTA `Q2_0`，MTP，模型位于 `/dev/shm`，同一构建（F16 内核用 `TS_Q2_0_EXPERTS_INT8=0`）。三次运行的 TTFT，第一次
为冷启动。引擎基准的 short_chat、long_prompt_4k/16k 与 long_generation 检查两组均为 8/8 通过：

| prompt 专家 | 4K prompt（3,540 token） | 16K prompt（14,092 token） | 引擎基准 4K / 16K TTFT | 长生成 |
| --- | --- | --- | --- | --- |
| F16 tensor core | 0.99 / 0.71 / 0.70 s | 3.04 / 3.02 / 3.03 s | 0.86-0.90 s / 3.79-3.80 s | 248-255 tok/s |
| int8 tensor core（默认） | 0.84 / 0.57 / 0.55 s | 2.48 / 2.47 / 2.47 s | 0.74-0.75 s / 3.13-3.14 s | 240-249 tok/s |

#### 在 tensor core 上计算 prompt 的 QSA 块分数，2026-11-09

QSA 层先为一行能看到的每个完整块打分（四个 indexer 头上 relu(块 key . query 头) 之和），再保留最好的块。prompt 的行
原来在 CUDA core 上每个块用一个 warp 计算，每一行都重新读取每个 key：这占 16K prompt 的 0.10 s，而 Strata 只用 0.02 s。

Strata 在 tensor core 上为 prompt 的行打分，现在已移植（默认开启），即
`ts_q4e_qsa_scores_mma_f32`：

- 四个 warp 组成的 block 处理 16 行（它们的四个头，64 个 query 行）对 64 个块的 key，因此每个 key 每 16 行才读取一次。
- Strata 的 key 是 F16；TensorSharp 的 pooled key 保持 F32。因此两个操作数都以 F16 高、低两半送入：
  q . k = qh . kh + ql . kh + qh . kl，F32 累加。省去的 ql . kl 项低于乘积的 2^-22。
- 各头的 relu 仍按头的顺序相加。
- decode 步、验证窗口和批量步保持 warp 内核，因此一行的分数仍与它自己的 decode 步相同。
- 需要 sm_80 或更新且模块为该 GPU 构建；提交的 compute_75 基线保持 warp 内核。

在从上下文开头开始、以及位于第 3,000 与 9,000 个位置之后的行上（`Q4eQsaScoresMmaTests`），分数与以双精度计算的分数
相差不超过 |q . k| 之和的 4.6e-7（warp 内核：6.1e-8）。选择保留的块在全部 1,045 行中都相同，其中 712 行超过选择宽度。

RTX 5090，ISTA `Q2_0`，MTP，模型位于 `/dev/shm`，同一构建（另一组为 warp 内核）。三次运行的 TTFT，
第一次为冷启动。引擎基准的 short_chat、long_prompt_4k/16k 与 long_generation 检查两组均为 8/8 通过：

| prompt QSA 分数 | 4K prompt（3,541 token） | 16K prompt（14,093 token） | 引擎基准 4K / 16K TTFT |
| --- | --- | --- | --- |
| 每个块一个 warp | 0.85 / 0.58 / 0.56 s | 2.48 / 2.47 / 2.47 s | 0.74 s / 3.12-3.13 s |
| tensor core（默认） | 0.84 / 0.56 / 0.55 s | 2.39 / 2.38 / 2.38 s | 0.73-0.74 s / 3.00-3.01 s |

#### 每个 prompt 组只把一层的稠密权重反量化一次，2026-11-09

prompt 的稠密投影（ISTA 包中的 Q4_K、IQ4_XS、Q5_K、Q3_K、Q4_0 与 Q2_0，以及 `TS_Q4E_HC_Q8=1` 下 hyper-connection 的 Q8_0
副本）在为本次调用反量化出的权重副本上以 F16 tensor core GEMM 运行。prompt 组（4,096 行）已经让每一层
连续处理它的四个 1,024 行 ubatch，但每个 ubatch 都重新反量化这一层的权重。在 16K prompt 上，反量化与转换共用 242 ms，其中
183 ms 是这一部分（nsys）。Strata 每个 8K token 的分块反量化一次。

现在（默认开启）一层的第一个 ubatch 把每个权重反量化到组的 F16 arena 中，其余 ubatch 复用该副本。副本就是
同一内核的输出，因此每个乘积逐位相同。`APromptGroupsDenseWeights_DequantizedOncePerLayer_AnswerBitForBit` 让每层运行两个 520 行
的 ubatch，并检查 prompt 与 decode 步的 logits 不变。

arena 保存最大一层的量化投影的 F16 形式：ISTA 包为 194 MiB，即带 PLE key 的 GDN 层。驻留规划会像为组的流预留空间一样为它
预留，因此显存中少留 147 个专家（17,632 -> 17,485，所分析路由的 98.4% -> 98.3%）。这可能改变 decode 步的结果，因为 decode
步在 CPU 上计算主机专家。

RTX 5090，ISTA `Q2_0`，MTP，模型位于 `/dev/shm`，同一构建（另一组每个 ubatch 反量化一次）。三次运行的 TTFT，
第一次为冷启动。引擎基准的 short_chat、long_prompt_4k/16k 与 long_generation 检查两组均为 8/8 通过：

| prompt 组中的稠密权重 | 4K prompt（3,541 token） | 16K prompt（14,093 token） | 引擎基准 4K / 16K TTFT | 长生成 |
| --- | --- | --- | --- | --- |
| 每个 ubatch 反量化 | 0.85 / 0.56 / 0.55 s | 2.39 / 2.38 / 2.38 s | 0.74 s / 3.00-3.01 s | 241-244 tok/s |
| 每层每组一次（默认） | 0.80 / 0.53 / 0.51 s | 2.28 / 2.27 / 2.27 s | 0.70 s / 2.85-2.86 s | 237-252 tok/s |

#### 每个 prompt 组只运行一次路由专家的 gate/up，2026-11-09

在 int8 内核上，1,024 行的 ubatch 平均每个专家约 20 个 token，而每个 ubatch 都重新读取每个专家的权重。16K 时仅重复读取就约
476 GB，以 RTX 5090 的带宽计算，未做任何运算就要 264 ms。一层的 gate/up 在 1,024 行上用 0.52 ms，在 4,096 行上用 1.27 ms
（`CudaMoeQ2_0Int8Tests` 计时）。Strata 以 8K token 的分块读取 prompt。

在 prompt 组中，下一层要等组内所有 ubatch 都跑完这一层才开始。因此组内的 ubatch 现在把路由专家留到这一层的最后
（默认开启）：

- 每个 ubatch 暂存它缺失的专家（整层保留），并运行它的 router 与共享专家。
- 它把选择结果、int8 激活、共享专家输出与 scatter logits 留在组的缓冲区中。
- 最后一个 ubatch 之后，一次分组计划和一次 gate/up 覆盖整个组，因此每个专家的 gate 与 up 权重每层每组只读取一次。
- down 仍按 ubatch 运行，因此其逐 slot 输出保持原大小。每个 ubatch 的 down 通过组的计划读取其 slot 的 H
  （一个 row-map 内核（现已删除）与 down 内核的 act-row 映射），随后是合并与写入流的 scatter。

每个 slot 的乘积都与按 ubatch 顺序相同，因此 prompt 的结果逐位相同
（`APromptGroupsExpertGateUp_RunOncePerLayer_AnswersBitForBit`：每组 192 行的 64 行 ubatch，Q2_0 专家）。

4,096 行时这些缓冲区占 85 MiB，主要是共享专家输出与 H，因此显存中少留 64 个专家（17,485 -> 17,421）。组的最后一个
ubatch 不超过 16 行时，该组保持 ubatch 顺序，因为该 ubatch 运行逐 slot 内核；int8 路线不接管的层也一样。

RTX 5090，ISTA `Q2_0`，MTP，模型位于 `/dev/shm`，同一构建（另一组按 ubatch 运行 gate/up）。三次运行的
TTFT，第一次为冷启动。引擎基准的 short_chat、long_prompt_4k/16k 与 long_generation 检查两组均为 8/8 通过：

| prompt 组中路由专家的 gate/up | 4K prompt（3,541 token） | 16K prompt（14,092 token） | 引擎基准 4K / 16K TTFT | 长生成 |
| --- | --- | --- | --- | --- |
| 每个 ubatch | 0.81 / 0.53 / 0.53 s | 2.28 / 2.27 / 2.27 s | 0.70 s / 2.86 s | 240-251 tok/s |
| 每层每组一次（默认） | 0.79 / 0.51 / 0.49 s | 2.23 / 2.21 / 2.21 s | 0.67 s / 2.74-2.76 s | 243-254 tok/s |
| Strata（11-07） | | | 0.92 s / 2.75 s | 300-307 tok/s |

#### 以 64 位键做 router 选择，2026-11-09

decode 步的 router 是一个 512 x 2560 的 BF16 GEMV，随后在 512 个 softmax 分数上做 top-10 选择（`ts_dsv4_moe_select_f32`）。
选择每行用一个 warp。原来每次选取都是一次 shuffle argmax，每步要用三次 shuffle 同时传递分数、权重和专家编号；随后胜出的
lane 按顺序重新扫描自己的 16 个分数。在 graph 捕获的 decode 剖析中，选择每层用 5.8 us，比它之前的 GEMV（4 行 5.1 us）还多。

带键的选择（`ts_dsv4_moe_select_keys_f32`，始终开启；其 `TS_DSV4_SELECT_KEYS` 开关已在 DeepSeek 的 S11 阶段移除）把每个排序分数变成一个 64 位键：保序的分数位在上，
专家编号的补码在下。键越大，分数越高；分数相同时专家编号越小，与 argmax 的顺序一致。

- 每次选取是每步两次 shuffle 的键最大值。
- 胜出的 lane 用四步树形归约重取自己的最佳值。
- lane k 保存第 k 个选择。
- 权重最后从共享内存读回，按选取顺序求和。每个 lane 写出自己的选择。原来是 lane 0 逐个写出选择，再从全局内存读回权重做缩放。

选择与权重与浮点 argmax 逐位相同。`Dsv4RouterKernelTests` 在 2,048 个专为排序边界情况构造的行上比较两个内核：各名次上的完全
并列、-inf、NaN、+inf、带符号的零，以及没有候选的行。这些行覆盖 64-512 个专家、top 6-32、全部三种 gating、有无 bias。
两个内核也都与主机端参考实现比较。

RTX 5090，每个 graph 192 次启动，48 个冷 router 矩阵（每次调用 us）：

| 行数 | BF16 GEMV | 选择，浮点 argmax | 选择，带键 |
| --- | --- | --- | --- |
| 1 | 2.78 | 4.83 | 3.11 |
| 4 | 4.22 | 4.85 | 3.11 |

引擎基准，ISTA `Q2_0`，MTP，同一构建（`TS_DSV4_SELECT_KEYS=0` 为 argmax，该开关此后已移除）。每组两轮，交替运行。两组的贪心输出全部一致，
所有检查均通过：

| 选择 | 长生成 | 4 行验证窗口 | 1 行步 | 4K / 16K 验证窗口 |
| --- | --- | --- | --- | --- |
| 浮点 argmax | 231-244 tok/s | 10.09-10.10 ms | 7.01-7.03 ms | 13.37 / 10.63 ms |
| 带键（默认） | 232-246 tok/s | 10.02-10.04 ms | 6.93-6.94 ms | 13.28-13.33 / 10.56-10.58 ms |

尝试后更慢的：GEMV 的每个 block 计算 2 或 4 个专家，每个线程只加载一次激活供它们共用。4 行时用 4.75 和 6.45 us，
而原来是 4.22 us，因为 grid 变小后同时在途的权重读取更少。

#### 稠密内核的行和改为一次 reduce-scatter，2026-11-09

每个只解码一次的稠密内核最后对每个激活行做一次 warp 求和：每次 5 次 shuffle，4 行窗口共 20 次；而在 Flash Next 2560 宽的行上，
主循环每个 lane 只处理一两个权重单元。4 行及以上的窗口现在把各行合并为一次 reduce-scatter（`ts_dsv4_rows_reduce_scatter`）。
在 warp 求和的 xor butterfly（16、8、4、2、1）的每一步，一个 lane 保留一半的行，并加上配对 lane 在这些行上的值：4 行只需 6 次
shuffle。每次加法都与 butterfly 中的那次加法相同（本 lane 的部分和加上配对 lane 的，配对关系与顺序都不变），所以每行的和在
每个宽度下都与原来逐位相同。

少于 4 行时，内核仍对每行单独做 warp 求和：在那里 reduce-scatter 把寄存器从 64-80 个增加到 128 个，2 行和 3 行的调用变慢。
router 的 block GEMV 用同样方法没有收益（4 行 4.21 -> 4.20 us），因此保持原有求和方式。

稠密内核的指纹（`Dsv4DenseFastFingerprintTests`）、宽度测试与行不变性测试均不变。RTX 5090，4 行，冷权重（us）：qkv IQ4_XS
2560 -> 10240 11.15 -> 10.65；注意力 q Q2_0 2560 -> 12288 11.91 -> 11.30；ssm_out Q5_K 6144 -> 2560 12.61 -> 12.16；超连接
up Q8_0 320 -> 10240 5.10 -> 4.48；down 10240 -> 320 5.27 -> 5.36。1-3 行不变。

引擎基准，两个构建，每组两轮交替运行。两组的贪心输出全部一致，所有检查均通过：

| 行和 | 长生成 | 4 行验证窗口 | 4K / 16K 4 行窗口 |
| --- | --- | --- | --- |
| 每行一次 warp 求和 | 232-245 tok/s | 10.02-10.03 ms | 13.36 / 11.05-11.07 ms |
| 一次 reduce-scatter（默认） | 234-248 tok/s | 9.89-9.94 ms | 13.28-13.30 / 10.93-10.96 ms |

#### MTP 追赶在设备上读取提示词的流，2026-11-09

长提示词之后，第一个草稿窗口会让 MTP 块处理提示词的最后 4,000 行。这些行只写入 K/V，即只写 KV 的追赶。在 RTX 5090 上它耗时
22.6 ms，约占 4K 回答 decode 时间的 8%，其中只有 4.6 ms 是内核。其余时间花在这些行的主干流上：4,000 x 10,240 个浮点数
（164 MB）。它们取自运行时的主机副本：每个 ubatch 先复制到锁页内存，再从主机复制到设备，而同样的值其实仍在设备上。

最后一个提示词组的输出流会一直留在该组的缓冲区里，直到下一个组运行。引擎现在记录该缓冲区保存的是哪个序列的哪些位置。
追赶对这些行直接在设备内复制流，只有其余的行仍从主机上传（默认开启）。

这些值与主机副本中的值相同，所以草稿逐位一致。在 `TheMtpCatchUpAfterAGroupedPrompt_ReadsTheLastGroupsStreams_BitForBit` 中
（300 token 的提示词按 192 行分组，从位置 150 开始追赶），最后一组的 108 行来自设备；草稿链选出相同的 token，置信度也相同。

引擎基准，同一构建，每组两轮交替运行（三个请求的 decode tok/s）。两组的贪心输出全部一致，所有检查均通过：

| 追赶行 | 4,000 行追赶 | long_prompt_4k | long_prompt_16k |
| --- | --- | --- | --- |
| 来自主机 | 21.6-22.7 ms | 177 / 186 / 206，170 / 185 / 241 | 206 / 230 / 257，209 / 234 / 256 |
| 来自设备（默认） | 5.8-6.1 ms | 179 / 198 / 219，176 / 201 / 255 | 208 / 257 / 277，211 / 253 / 278 |

提示词前向仍会把这些流复制到主机供运行时使用（164 MB D2H），所以 TTFT 不变。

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
  在原生 I/O 线程组上每行一次 `pread`，每块 0.52-0.54 s，与 Strata 报告的速度相同（`TS_PLE_EXPLICIT_READ`）。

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

`ggml_metal` 上提示规模的 span（64 行以上，`TS_METAL_PROMPT_OPS_MIN_ROWS`）把两类工作交给 TensorSharp 自有的 Metal 内核（`tsm/`），
在图分段之间编码到 ggml-metal 的队列上：

- GDN 递推（`tsm_gdn_prompt.metal`，移植自 Strata 的 `gdn_prompt.metal`）：conv + SiLU + q/k L2 归一化 + 门控一遍完成，按列并行的状态扫描
  （一个线程组在寄存器中保存一个头的 32 列状态），以及门控 RMS 归一化。它替代 ggml 的 `[T, conv_dim]` 转置、conv 输入拼接、`ssm_conv`、
  q/k/v 拷贝、q/k 头重复、gated delta net 与归一化。conv 历史与状态按 ggml 的布局原地更新，因此运行 ggml 算子的解码可以直接接着用
  （`TS_METAL_GDN_PROMPT`）。
- hyper-connection 步骤（`tsm_hc_prompt.metal`，参照 Strata 的 `gr_epi_up`）：每个半层在 up 投影之后的门控流均值，以及其散射
  `res + b * 2 sigmoid(inject / hc)`，各一遍完成。ggml 原来在 `[hc * n, T]` 上运行算子链：sigmoid、乘积、一次拷贝和三次加法、缩放；
  然后是缩放、sigmoid、一次 repeat、乘积、加法（`TS_METAL_HC_PROMPT`）。

span 在每个内核处切分图，作为 host-MoE 分段执行器的设备操作。内核的操作数放在每个槽位的 IO 缓冲区中：图分配器在张量的最后一个图消费者之后释放它，
没有消费者时则永不释放，所以留在图中要么把它们的内存交给后面的节点，要么让每一层的副本一直存活。残差在整个 span 期间留在该缓冲区里，由每次散射
原地更新。如果某个节点在内核运行之前读取其输出，构建检查会让该 span 失败。

span 的图 arena 也在提示的各块重建之间保留。新建 Metal 缓冲区映射并驻留约每 GB 75 ms，而窗口每块都在增长（16K 时 3.1 -> 3.5 -> 4.2 GB），
所以每次重建要付出 100-400 ms。

一致性（`PromptKernels_OnTsm_AnswerAsGgml_Metal`：合成夹具上 160 token 的提示和六步解码）：GDN 6.4e-5、HC 5.3e-5、两者同时 6.9e-5 相对误差，
argmax 全部相同；所有专家都在主机上时为 3.0e-4，Q8_K 激活放大了差异。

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

选择现在也由 TensorSharp 内核完成（`tsm_qsa_prompt.metal`，`TS_METAL_QSA_SELECT`）：每块的各头 relu 分数之和加 bias，然后逐 token 基数选择
允许的最佳 2051 个 cell，直接写入注意力掩码。cell 的比较方式与 ggml 的计算完全相同，所以保留的 cell 相同，只有截断处同一块内并列的 cell 可能不同
（窗口保留 2048 + 3 个 cell，所以大多数行会切开一个块）：ggml 的 top-k 按原子操作的顺序填入并列项，内核按最小下标优先，这也让选择可复现
（`QsaSelection_KeepsTheBestCells_TiesLowestFirst` 逐 cell 检查约定）。span 的 arena 不再随窗口增长（16K 提示的每一块都是 3.4 GB）。
16K，按阶段计时：块计算 5.2 / 5.7 / 6.3 / 6.9 s -> 5.1 / 5.3 / 5.8 / 6.3 s，提示 + 约 50 token 32.3 -> 30.4 s。现在随窗口增长的是
注意力本身，它会读取窗口中的每个 cell。

从 12K 窗口起，注意力也只读取每个 token 所选的 cell（`TS_METAL_QSA_ATTN`）：选择内核把它们写成升序列表，每个（token，kv 头）一个线程组每次收集
32 个，以该 kv 头的 12 个查询头作为矩阵乘的行（Strata `qsa_attn_mm` 的排布，用于 F16 缓存）。与 ggml 在相同 cell 上的 flash attention 相比仅有舍入
差异（4.7e-5）。它的开销与窗口宽度无关，ggml 的则随窗口增长：4K 窗口每块 +0.40 s，8K +0.20 s，12K -0.23 s，16K -0.62 s，因此阈值为 12K
（`TS_METAL_QSA_ATTN_MIN_CELLS`）。

第一版内核用 simdgroup 矩阵计算，单位工作量比 ggml 的 flash attention 慢约 3 倍：在 M5 上，ggml 的注意力运行在 Metal 4 tensor API（矩阵单元）上。
该内核也改写到了这个 API 上（`tsm_qsa_attn_mm.metal`，`TS_METAL_QSA_ATTN_MM`）：采用 ggml tensor flash attention 的结构（四个 simdgroup 上
用 `matmul2d` 计算 Q.K^T 与 P.V，惰性重缩放，O 存于 cooperative tensor），所选 cell 的 key 与 value 收集到线程组内存。它以 Metal 语言 4.0 编译为
独立的库，只在 M5 级设备上使用（ggml 的规则），因此没有该 API 的设备或 SDK 不影响其他内核，并回退到 simdgroup 内核。按 Flash Next 形状的探针
（`QsaAttention_FlashNextShape_Timing`：4096 token、24 个查询头对 2 个 kv 头、16K 窗口）每层 42 ms，此前 79 ms；与双精度参考相比误差 1.9e-4。
相对 ggml 的 flash attention，每块：4K 窗口 +0.18 s，8K -0.20 s，12K -0.57 s，16K -0.97 s，因此这里的阈值为 8K。16K 冒烟测试：各块
5.06 / 5.24 / 5.29 / 5.34 s，用 ggml 的注意力时为 5.06 / 5.44 / 5.86 / 6.31 s。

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

- **`--tp N`** 在 `cuda` 与 `ggml_cuda`（ggml 的融合张量并行 all-reduce 可用时）上运行 per-rank 图。ggml 的图执行器只在
  CUDA 上运行按 rank 的图，而该模型族没有逐算子路径，所以 `ggml_vulkan` 上没有 `--tp`。每个 rank 追踪每一步中自己的分片：注意力与
  GDN 的 head 按 Qwen 3.5 的方式切分（一个 rank 拥有一段连续的 key head 及读取它们的 value head），每个路由专家与共享
  专家按宽度切分（gate/up 按输出行，down 按输入块并落在量化块边界上）。hyper-connection 混合器、PLE 层与 QSA 的 indexer
  在每个 rank 上用复制的权重和本 rank 的状态副本完整运行，因此所有 rank 选出相同的块。每个块的部分和以 F32 all-reduce
  后再并入本 rank 的残差流副本。并行度不能整除注意力 head、KV head 或专家宽度时，加载阶段即拒绝。per-rank 图不运行
  主机专家，而该模型族只能以图运行，所以 `--n-cpu-moe` / `--cpu-moe` 不能与 `--tp` 同用：所有专家都留在 GPU 上。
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
这条路径尚未在 GPU 上测量，本卡中的数字都不描述它。已移除的直连引擎（`Qwen4ExpCudaModel`）在 2026-11-07 至 11-12
的服务测量（两张 H100 NVL 上的 sequence slot、批量 decode 图与双 decode 通道）作为历史记录保留在
[英文版](qwen38-flash-next.md#measured-on-the-removed-direct-cuda-engine-2026-11-07-to-2026-11-12)中。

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
