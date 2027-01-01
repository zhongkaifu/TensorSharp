# TensorSharp 中的分页注意力与连续批处理

[English](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md) | [中文](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md)

本文是 TensorSharp 当前 vLLM 风格分页 KV cache、Radix 前缀缓存以及迭代级连续批处理的实现参考。服务端通过这套引擎执行推理。

请把本文当作实现参考，而不是对所有路径的性能承诺。通用分页 K/V 池目前驻留在
主机内存中，仍是瓶颈；受支持的模型 / 后端组合则可以改走设备驻留的 token 批量
融合 decode。因此吞吐取决于实际选中且被模型接受的执行路径。
参见[并发实测表现](#并发实测表现)。

## 当前状态

| 范围 | 状态 |
|---|---|
| 服务端引擎 | `ModelService`（TensorSharp.Chat，服务端与 TensorAgent 共用）为每个加载的模型持有一个 `InferenceEngineHost`。`ChatGenerationPipeline` 将渲染后的 prompt 提交给引擎，并从 `InferenceRequestHandle` 流式读取 token。 |
| 调度器 | `ContinuousBatchScheduler` 负责接纳等待请求、在块压力下抢占运行中的序列、应用每步 token 预算，并从前缀缓存中为每个被接纳的 prompt 采纳可复用前缀。 |
| KV 存储 | `BlockPool`、`BlockTable`、`PagedKvStorage` 持有固定大小物理块，包含引用计数与 LRU 空闲顺序。块字节存放在**托管主机内存**中。 |
| 前缀缓存 | Radix 树（`PrefixTree`，由 `PrefixCacheCoordinator` 驱动）是服务端、CLI 生成与 TensorAgent 的默认前缀缓存：可复用页面、保留的会话状态与共享前缀检查点都在同一个索引里。`TS_SCHED_PREFIX_CACHE=0` 或 `--no-prefix-cache` 关闭复用。见 [Radix 前缀缓存](#radix-前缀缓存)。 |
| 批处理执行 | 实现 `IBatchedPagedModel.ForwardBatch` 的模型会把本轮所有序列打包到一次模型调用中，显式传入 `positions`、`slotMapping`、`queryStartLoc` 与每序列 block table。 |
| 回退执行 | 路径选择集中在 `ExecutionPlanner`：模型+后端能力（`ExecutionCapabilities`）、运维覆盖（`ExecutionOptions`）与每步请求特征共同产出 `ExecutionPlan`（选中路径、回退链、被拒原因）。模型仍可对某个具体 batch 抛出 `NotSupportedException`，该步会落入计划中的下一个候选，最终止于按序列 KV-swap 路径。 |
| 原生注意力 | `TSGgml_PagedAttentionForward` 在 C++ 中聚合分页 K/V 并派发 `ggml_flash_attn_ext`。 |
| 投机解码 | 为单序列（无并发）请求提供可选的投机解码，在共享解码运行时（Qwen 3.5 家族、Qwen 3.8 Flash Next 及其服务的其他模型族）上并发请求也可投机：学习型草稿头（内嵌 NextN / MTP、Gemma 4 独立的 `gemma4-assistant` GGUF、Qwen 3.8 Flash Next 的共享 MTP 头）、块级草稿器（DSpark、DFlash）以及无需权重的 n-gram 投机器。`BatchExecutor` 为实现了 `ISpeculativeTarget` 的模型驱动共享的 `SpeculativeExecution` 起草 / 验证 / 回滚核心。默认关闭；CLI 与服务端用 `--spec` 或 `--draft-model` 开启。详见 [投机解码（MTP / NextN）](#投机解码mtp--nextn)。 |
| 并发吞吐 | 通用的主机驻留 `BatchedPaged` 路径本身不能扩展合计 decode 吞吐；Gemma 4 的一次测量在约 **69 tok/s** 处饱和。模型实现 `TryForwardBatchedFusedDecode` 时，per-sequence-fused 路径会先尝试用一张设备图处理活跃 decode 子集，仅在该批次不满足条件或被拒绝时才按请求回退。参见[并发实测表现](#并发实测表现)。 |
| 队列 API | `/api/queue/status` 报告引擎的实时负载：正在处理的请求、等待批处理槽位的请求与已完成的请求。引擎之外没有任何地方把请求串行化。 |
| 扩散模型 | DiffusionGemma 不进入这套自回归 `ForwardBatch` 契约。CLI 生成使用 `DiffusionGemmaSampler`；Web UI 使用 `DiffusionBatchScheduler` 在 block 边界批处理去噪工作。 |

## 并发实测表现

下列结果与具体路径、模型相关：它们解释了通用的主机驻留分页路径为何仍然较慢，
并不代表成功进入 token 批量融合 decode 的模型 / 后端组合。

- **实测的主机分页路径没有把并发转化为总吞吐。** 在 gemma-4-E4B / 1x Blackwell
  上通过服务端 chat 接口实测，无论同时有多少序列在跑，`BatchedPaged` 路径都会
  在约 **69 tok/s** 处饱和。
- **原因在于 K/V 放在哪里。** `PagedKvStorage` 是托管主机内存，因此批处理路径在
  每一步的每一层都要把序列历史从主机内存聚合出来并推过总线。即便是原生内核也
  只对 Q 与 OUT 做零拷贝——`ggml_ops_paged_attention.cpp` 里就写着 "K and V are
  still passed as host scratch arrays (the caller gathers …)"。相对按序列 fused
  decode，这大约是 **7.7 倍的每 token 开销**，而且随总历史长度增长。
- **默认并发路径由能力决定。** 对声明了 `SupportsPerSequenceFusedForward` 的模型，
  `ExecutionPlanner` 在 N >= 2 时选择 `PerSequenceFused`。executor 会先把满足条件的
  decode 子集交给 `TryForwardBatchedFusedDecode`，让一张图摊薄权重读取（包括 Gemma 4 支持按序列缓存容量的内核）。共享解码运行时的模型族（包括 Qwen 3.5 / 3.6 / 3.8
  家族与 Qwen 3.8 Flash Next）改走统一步：所有运行中请求的行在同一次前向中、各自的 slot 上计算；模型拒绝时，同一步再回退为
  N 个相互隔离的 fused 前向；服务端会记录第一次成功的批次和第一次被拒绝的原因。
- **确实有效的部分。** 迭代级调度、前缀共享（默认为 Radix 树）、抢占、按序列原生 slot、
  per-request fused holder，以及按能力启用的 token 批量融合 decode。批次被拒绝时
  仍保持正确性与公平性，但吞吐可能回到 round-robin 上限。

## 分层架构

```text
Adapters (Web UI / Ollama / OpenAI)
        |
        v
ChatGenerationPipeline
  - 渲染 prompt
  - 准备多模态 embedding
  - 提交 SequenceState
  - 流式返回 InferenceRequestHandle token
        |
        v
InferenceEngine
  - worker thread
  - submit / abort API
  - completion future
        |
        +--> ContinuousBatchScheduler
        |      - waiting / running 集合
        |      - token 与序列预算
        |      - 块分配 / 抢占
        |      - 前缀采纳（Radix 树）
        |
        +--> BatchExecutor
               - 执行 ExecutionPlanner 选中的路径
               - 按序列 fused / 批处理 ForwardBatch /
                 按序列 KV-swap 回退
               - 采样 decode token
               - 捕获新写满的 KV 块
        |
        v
BlockPool + PagedKvStorage   (托管主机内存)
```

### 核心组件

| 组件 | 文件 | 作用 |
|---|---|---|
| `KvBlock` | `TensorSharp.Runtime/Paged/KvBlock.cs` | 物理块元数据与引用计数。 |
| `BlockPool` | `TensorSharp.Runtime/Paged/BlockPool.cs` | 分配、释放、引用计数与淘汰物理块。 |
| `BlockTable` | `TensorSharp.Runtime/Paged/BlockTable.cs` | 将每个序列的逻辑块映射到物理块。 |
| `PagedKvStorage` | `TensorSharp.Runtime/Paged/PagedKvStorage.cs` | 按物理 block id 索引的字节 slab。 |
| `PrefixTree` / `PrefixCacheCoordinator` | `TensorSharp.Runtime/Scheduling/PrefixCache/` | Radix 前缀缓存：基于 prompt token 与媒体身份的 radix 键、作用域、预算，以及每个节点可以从中续接的负载。 |
| `IPrefixCacheModel` | `TensorSharp.Runtime/Scheduling/PrefixCache/IPrefixCacheModel.cs` | 按家族的契约：模型声明自己的复用能力，只实现状态操作（物化、捕获、释放）。 |
| `PrefixCheckpointFileStore` | `TensorSharp.Runtime/Scheduling/PrefixCheckpointFileStore.cs` | 基于文件的 `IPrefixCheckpointStore`，让共享前缀检查点跨启动保留（服务端与 TensorAgent）。 |
| `PagedKvBatchOps` | `TensorSharp.Runtime/Paged/PagedKvBatchOps.cs` | 批处理 K/V scatter 与每序列最后 token gather。 |
| `ManagedPagedAttention` | `TensorSharp.Runtime/Paged/ManagedPagedAttention.cs` | 纯 C# 分页注意力正确性回退。 |
| `SequenceState` | `TensorSharp.Runtime/Scheduling/SequenceState.cs` | 每请求的状态、token、块、logits 与采样信息。 |
| `ContinuousBatchScheduler` | `TensorSharp.Runtime/Scheduling/ContinuousBatchScheduler.cs` | 带前缀缓存与抢占的迭代级调度器。 |
| `ISoloPrefillBudgetModel` | `TensorSharp.Runtime/Scheduling/ISoloPrefillBudgetModel.cs` | 可选的模型契约：由模型决定单个请求的 prefill 步长（启用流水化 prefill 的 Muse Spark），或让长 prompt 的第一部分先行计算（`PromptHeadTokens`：`ggml_metal` 上的 Qwen4），除非设置了 `TS_SCHED_SOLO_PREFILL_CHUNK`。 |
| `BatchExecutor` | `TensorSharp.Runtime/Scheduling/BatchExecutor.cs` | 执行计划中的步骤、采样并捕获 KV 块。 |
| `ExecutionPlanner` | `TensorSharp.Runtime/Scheduling/ExecutionPlanner.cs` | 纯函数路径选择：能力 + 覆盖 + 步特征 → `ExecutionPlan`。 |
| `ExecutionCapabilities` | `TensorSharp.Runtime/Scheduling/ExecutionCapabilities.cs` | 已加载模型 × 后端组合的声明式能力快照。 |
| `ExecutionOptions` | `TensorSharp.Runtime/Scheduling/ExecutionOptions.cs` | executor 级 `TS_*` 覆盖的结构化快照（唯一读取处）。 |
| `InferenceEngine` | `TensorSharp.Runtime/Scheduling/InferenceEngine.cs` | worker loop 与公开 submit/abort 接口。 |
| `InferenceEngineHost` | `TensorSharp.Chat/InferenceEngineHost.cs` | 由 `ModelService` 持有的按模型引擎宿主，服务端与 TensorAgent 共用。 |

## 请求流程

1. 协议适配器构造归一化的聊天请求。
2. `ChatGenerationPipeline` 渲染 prompt，解析采样参数，并准备图像 / 音频 / 视频 embedding。
3. Pipeline 创建 `SequenceState` 并调用 `InferenceEngine.SubmitRequest`。
4. 引擎 worker 向 `ContinuousBatchScheduler` 请求下一步工作。
5. 调度器在 token 与序列预算允许时接纳等待序列。分配新块前，它会向 Radix 前缀缓存查询该 prompt 最长的可复用前缀（页面、保留的会话状态或共享前缀检查点）并采纳它。
   只有当空闲块在扣除运行中请求尚需分配的 prompt 块之后，仍能容纳等待请求的整段 prompt 时，才会接纳它；否则它留在队列中，直到有请求结束（单独一个请求总会被接纳）。
   一步的 token 如何分给各个 prompt 和回复，见[下文](#一步计算哪些-prompt)。
6. 块池压力较大时（decode 增长不预留），调度器可以抢占排名低于需要块的那个序列的运行序列（优先级更低，或同优先级但提交更晚），提交其完整块、释放剩余块，并重新排入等待队列。序列绝不抢占比它更早的序列：它会等待一步，因此块池满时按从旧到新的顺序排空，而不是让长 prefill 彼此抢占形成活锁。正在生成语音的回复例外：其驱动器所选的音频码不作为 token 保留，无法重新计算，因此它从不被抢占，并且可以抢占任何其他序列；若只剩这样的回复且都无法继续，则最晚到达的一个以错误结束，其余的继续运行。
7. `BatchExecutor` 执行本步工作。它向 `ExecutionPlanner` 请求本步的 `ExecutionPlan`，并运行第一个接受该步的候选路径（见 [执行规划](#执行规划capability-model)）。
8. 引擎把采样 token 发给 request handle，检查 EOS / max-tokens / abort 状态和重复保护，并释放已完成序列的块。

重复保护（`RepetitionGuard`）会结束陷入精确循环的生成，结束原因为 `repetition`。每输出一个 token 检查一次，
只看输出 token，有两条规则：

- **短单元**：不超过 64 个 token，至少重复 8 次，且至少覆盖 128 个 token。例如 `","+` 重复 43 次，或同一个
  token 连续 128 次。
- **长块**：65 到 4,096 个 token，输出末尾的 `max(4096, 4 × 周期)` 个 token 必须是该块的逐字重复。也就是
  222 个 token 的块为 18 份，任何块至少 4 份。这条规则在输出达到 4,096 个 token 后才运行，之后每 64 个 token
  检查一次。每次只读取输出末尾固定大小的窗口，所以开销不随回复变长而增长。

两条规则都要求各份内容逐 token 完全相同。结构重复但每份都有变化的输出永远不会被停止：CSV 行、表格、
getter、列表，或标题相同的各个章节。工具调用参数（例如 `apply_patch` 写入的文件）里的循环也会这样被停止，
skills 循环会告诉模型重复了什么，并让它再试一次。`TS_SCHED_STOP_REPETITION=0` 为整个主机关闭重复保护。
设置了 `ignore_eos` 的请求会关闭重复保护（`SamplingConfig.StopRepetition = false`），一直生成到 token 上限。

前缀采纳会保留至少一个 prompt token 重新送入模型。这样即使可见前缀已经全部
命中前缀缓存，也能产生新的 logits 用于采样。

### 一步计算哪些 prompt

**各个 prompt 按顺序取用一步的 token。** 剩余待计算 token 最少的排在最前，相同时先到的在前，它用不完的部分留给下一个。
（前缀缓存能提供的部分不算待计算，所以长对话的下一轮是一个短 prompt；`priority` 优先于以上规则。）因此同时到达的
prompt 会一个接一个得到回答，而不是像平均分配那样全部等到最后。没有回复在运行时，如果一步能算完若干 prompt，这一步
就只包含它们。

**如果提前结束一步对更多请求有利，这一步就提前结束。** 一步里的所有 prompt 都要等整步算完才有首 token。因此只包含 prompt
的一步，可以在其中某个能算完的 prompt 之后停下，条件是到它为止的 prompt 因省去后面的行而提前的时间，多于其他请求因多出一步
而推迟的时间：每个请求推迟一步的固定部分，剩下的 prompt 还要多等中间那一轮回复，它们的首 token 和结束时间都因此推迟。即使这
一步比预计多花五分之一的时间，也必须仍然有利。16 个混合请求同时到达时（从 75 个 token 的聊天到 8K 的文档），首 token 的中位数
从 1.30 秒降到 0.63 秒，回复结束时间的中位数从 5.0 秒降到 4.2 秒，最后一个回复的结束时间与之前相同（12.0 秒，之前 11.9 秒；
M5 Pro 上的 Qwen4-35B-A3B）。引擎要先测到不同大小的步才知道固定部分，在那之前不会提前结束任何一步。同一个 prompt 可以被这样推迟一次；
要再次推迟，累计推迟的时间不能超过它自己的 token 所需计算时间的十分之一。所以源源不断的短 prompt 不会一直拖住长 prompt。
如果回复以客户端看不到的消息头开始（GPT-OSS、Inkling 2 和 Muse，以及开启思考时的 Gemma 4 和 LFM3），就不会为它提前结束一步：
它的首 token 还不是可见的文字，可见的文字反而要等下一步 prompt 算完才出现。

被其他 prompt 超过的 prompt，按“如果每步都平均分配，它现在还剩多少”来排序。所以源源不断的短 prompt 不会让长 prompt
比平均分配时明显更晚得到回答。

**如果设备能容纳的请求数少于配置允许的数量**，因没有 slot 而被退回的请求排到队列最前面，此后的名额按到达顺序分配。同时
运行的请求数保持在设备占满时的数量，下一个空出的名额归这个请求，不论在它之后来了多少更短的 prompt。同一步中一起被退回
的请求，按到达的先后顺序恢复运行。只要有正在运行的回复在等空间扩大缓存，就不会启动任何等待中的请求：结束的请求释放出
的空间归这个回复。已经取得缓存前缀的等待请求会把它交还，轮到自己时再取一次。正在运行的 prompt 缺少显存时也是如此：
等待请求交还前缀，等那个 prompt 读完后再开始。

**prompt 与正在运行的回复轮流执行。** 先用大约三分之一秒的一步只计算 prompt，然后回复单独运行这段时间的一半。引擎根据
最近几次 prompt 步的耗时（一个固定部分加上每个 token 的部分）推算这一步的 token 数。如果固定部分占了大部分时间（专家
权重从主机内存流式加载，无论多少 token 都要几秒），这一步的 token 数就取到其余部分与固定部分耗时相当为止。不超过
256 个 token 的 prompt 与回复一起计算，不需要等待轮次。在平均分配还不会有任何回复开始之前，prompt 仍然使用整步，提前开始
的回复在每一步之后单独运行该步用时的二十分之一：短回复当场就能结束，其他 prompt 几乎不受影响。如果它们是因为某一步提前结束
才开始的，就与那一步留下的 prompt 轮流执行。

这样无论有多少 prompt 在进行，回复都能得到三分之一的时间。在有回复运行时到达的多个长 prompt，会比“每步各计算 256 个
token”更晚算完，而回复的速度是那时的几倍。

**有人在听的语音最优先。** [实时对话](models/sophon-realtime-v2_zh-cn.md#一次实时对话)（因此也包括[语音通话](voice_calls_zh-cn.md)）
的回复，优先级高于其他所有请求；其次是为它们提前读入的 prompt。用户还没听到的语音不足半秒时，只有这个回复继续运行，其他请求都
等待。但每 64 步中有一步仍然包含其他请求：在笔记本电脑这样勉强跟得上说话速度的设备上，它们也能继续前进。在 A40 上，与这样的对话
（Sophon-Realtime v2，Q4_K_M）同时运行的另一个请求，读取 prompt 为每秒 218 个 token，生成回复为每秒 11.9 个；没有这条规则时为
310 个和 16.9 个。

设置 `TS_SCHED_PREFILL_CHUNK`（`--prefill-chunk-size`）会关闭轮流执行：与回复一起运行的每一步都包含所有回复，并按每个
进行中的 prompt 这么多 token 来计算 prompt。回复的停顿不会超过这样一步的时间（提前开始的回复除外，它们跟随整步的 prompt
一起运行），但 prompt 会更慢。

多个请求共享的一步，在 MLX 上最多包含 512 个 prompt token，在 `cuda` 上以 GPU 的空闲显存能容纳的数量为限。如果模型每步
只能单独运行一个请求（CPU 上的 GLM-5.2），每一步都包含所有回复和每个 prompt 的一部分，让模型当前保存着状态的那个请求
能一直继续。没有请求在运行时，这个状态所属会话的下一轮排在更短的 prompt 之前，因为后者会取代这个状态。

有些模型的 prompt 每轮只计算较少的行（Gemma 4 的滑动窗口：512）。如果多个 prompt 共用同一轮比一个接一个更快，同一优先级的
prompt 就轮流各取一轮的行数：独立显卡上如此（快 3–12%），Mac 的 GPU 上带路由专家的模型也如此（Gemma 4 26B-A4B：快 5–9%）。

## Batched Forward 契约

`IBatchedPagedModel.ForwardBatch(BatchedForwardContext ctx)` 接收一个紧凑的批描述：

| 字段 | 含义 |
|---|---|
| `Sequences` | 按输出顺序排列的调度序列。 |
| `InputTokens` | 本步所有序列拼接后的 prefill 或 decode token。 |
| `Positions` | 每个 token 的绝对位置。 |
| `QueryStartLoc` | `InputTokens` 的前缀和偏移，长度为 `numSeqs + 1`。 |
| `SlotMapping` | 每个 token 的分页写入槽：`blockId * blockSize + offset`。 |
| `BlockTables` | 每个序列在分页注意力中使用的物理 block table。 |

模型在拼接 token 轴上批量执行 embedding、projection、norm、FFN/MoE 与最终
logits；使用 `SlotMapping` 将新的 K/V 写入分页缓冲；注意力阶段再按每序列
block table 读取 K/V。返回值是每个序列一份 logits，顺序与 `ctx.Sequences` 一致。

## 执行规划（Capability Model）

路径组合（批处理 / 回退、融合 / 逐算子、多模态 / 文本、投机 / 标准、按模型
opt-out、`TS_*` 覆盖）的数量已经超出零散 `if` 链可维护的范围，因此路径选择
收敛为一个纯函数：

```text
ExecutionCapabilities（模型 × 后端，声明式）
        +
ExecutionOptions     （运维 TS_* 覆盖，集中读取）
        +
SchedulerConfig      （引擎配置，如 --spec）
        +
ExecutionStepFeatures（本步请求特征：N、待注入多模态、
        |             KV 驻留位置、fused cache 驻留、是否需换主）
        v
ExecutionPlanner.PlanStep(...)
        |
        v
ExecutionPlan
  - 选中路径 + 有序回退链
  - Rejections：每条本可选择但未选择的路径及其原因
```

要点：

- **声明式能力，而非异常探测。** 模型通过 `IBatchedPagedModel` 的 getter
  （`BatchedForwardAvailable`、`SupportsBatchedMultimodal`、
  `SupportsPerSequenceFusedForward` 等）与投机解码
  接口（`HasDraftHead`、`SpeculationProfitable`、`SupportsBatchedSpecTrunk`）声明
  自身能力，`ExecutionCapabilities.FromModel` 每步做一次快照。模型的静态限制
  （带 MoE 层或块量化 KV cache 的 Gemma 4、张量并行）会体现为
  `BatchedForwardAvailable=false`，planner 会提前绕开批处理路径；
  `ForwardBatch` 抛 `NotSupportedException` 仅保留为针对单个 batch 的拒绝，
  不再是路由机制。`--no-continuous-batching`（`TS_SCHED_DISABLE_BATCHED=1`）会关闭
  所有批处理路径。
- **候选有序且安全。** 可拒绝的候选（`BatchedPaged`：K/V 只在线性 cache 中的序列交给逐序列路径，模型也可拒绝某个 batch）会落入
  下一个候选；每个计划都以不可
  拒绝的路径收尾。`ExecutionPlannerTests` 扫描能力/特征空间验证该不变量。
- **可观测性。** `InferenceEngine` 启动时输出一次 capability 报告（哪些路径
  静态可用、不可用的原因）；`BatchExecutor` 在决策变化时（如并发切换）记录
  计划——选中路径、回退链、被拒原因——"这个请求为什么没走快路径" 从考古
  变成日志事实。
- **路径种类**（`ExecutionPathKind`）：`SpeculativePerSequence`、
  `PerSequenceFused`、`MixedMultimodalSplit`、`BatchedPaged`、`PerSequence`。
  不再有单独的 N=1 路径：单个序列走 `BatchedPaged`（若它已在每请求缓存中，或必须
  从另一个存活序列接管所有权，则走 `PerSequenceFused`），其后是 `PerSequence`。
  启用投机解码时也一样：其他请求仍在运行时，本步中唯一的请求先取得自己的缓存，再在其上投机解码。

## 执行路径

### 批处理路径

批处理路径把本轮所有序列打包进一次前向：它避免了 K/V 所有权交换，并在所有调度
token 上摊薄线性投影开销。它是唯一能在整批上摊薄权重读取的路径，但它的 K/V 池
驻留在主机内存，所以这份摊薄目前并没有变成吞吐（见
[并发实测表现](#并发实测表现)）。对声明了按序列 fused 前向的模型，planner 在
N >= 2 时改选 `PerSequenceFused`，因此 `BatchedPaged` 实际服务的是没有 fused
前向的模型——或在 `TS_PER_SEQ_FUSED=0` 下服务所有模型，此时它们的 K/V 放在共享的主机块池而不是按请求的设备端 holder。当前大多数批处理移植在
GGML 后端使用原生分页注意力：

| 内核 | 范围 | 说明 |
|---|---|---|
| `TSGgml_PagedAttentionForward` | 标准因果 / 滑窗注意力 | C++ K/V 聚合加 `ggml_flash_attn_ext`。Mistral 3 与大多数 GGML 分页注意力层默认使用。后端没有 flash kernel 的 head 大小（ggml-cuda：40/64/72/80/96/112/128/256 以及 grouped-query 的 192/320/512/576 之外的任何大小）改为以显式注意力运行并警告一次，而不是在 `fattn.cu` 中 abort。 |
| `ManagedPagedAttention.Forward` | 纯 C# 回退 | online-softmax 实现，用于正确性与未支持后端回退。 |

Mistral 3 与 Hunyuan Dense 在 GGML 后端上使用原生内核，其他后端使用托管实现。
GPT OSS 不使用这些内核：在共享解码运行时上，它的 sinks 是每个步骤计算图中注意力的一个操作数（见 [GPT OSS 模型卡](models/gptoss_zh-cn.md)）。

### 并发下的输出一致性

同样的批次必须逐位给出同样的 logits；不同的批次不必。哪些请求共处一步、每个请求
前向多少 token，决定了跑哪些内核：ggml-cuda 对 MXFP4 的
量化 `mul_mat_id` 在 Turing 与 Ampere 上不超过 7 个 token 时走 MMVQ（Volta、Ada 与
Blackwell 上为 8 个），超过时走 MMQ；而独自先到达的序列
最初几步是一个只有它自己的批次。这些内核只在浮点近似平局（near-tie）的范围内一致，贪心解码会
把一个近似平局变成另一段续写。因此，到达顺序没有固定的并发轮次，即使没有任何缺陷，
不同运行之间也可能产生不同的 token。调度出相同批次的两次运行则不可能不同。

区分这两种情况的方法：

- `TS_CB_DEBUG=1` 为引擎的每一步打印一行 `[cb] step#N <path>`，列出本步调度的每个
  请求（`id:P|D fwd=<token 数> computed=<本步之后的 token 数>`），以及它留下的 logits
  指纹：前两个 token、二者的差值（margin）和整行的哈希。逐步对比两次运行：如果在第一个
  哈希不同之前批次组成已经不同，属于近似平局一类；批次组成相同而哈希不同，就是缺陷。
- `AgentTurnBench --conc-gate` 让引擎的 compute gate 保持关闭，直到整轮并发请求都已
  入队，于是每次运行都以相同的批次接纳这一轮。这些行会记录 `ArrivalOrderFixed: true`，
  `compare.py` 要求它们的 token 完全相同。没有该标记的并发行，token 差异只作为信息
  报告，除非传入 `--require-concurrent-identity`。

**实测（2026-09-17，gpt-oss-20b MXFP4，1x A40，`ggml_cuda`，`TS_PER_SEQ_FUSED=0`，
`AgentTurnBench --conc 1,4,8`）。** 4 个并发贪心请求在不同运行之间于第 3-26 个输出
token 处分叉，连同一进程内的预热轮与测量轮之间也会分叉；在这些运行中 8 个并发请求则没有。步骤跟踪
显示两次运行的批次完全相同，而在第一个解码步，同一 token 的 logits 相差数个单位
（41.28 对 38.84），所有 margin 仍然很大。这是缺陷，不是近似平局。独立 MoE 内核
（`TSGgml_MoEFFNPrefillSwiGLUQuantF32`，已删除的旧 GPT OSS 模型的批处理分页路径用它计算专家）把每个
专家的 bias 作为图的叶子张量上传到可复用的计算缓冲区。分配器在 gate bias 的 `add_id`
之后释放了它，并把 SwiGLU 激活放在同一块内存上。ggml-cuda 在 1-7 个 token 时把
`{mul_mat_id, add_id, mul_mat_id, add_id, swiglu_oai}` 融合成一个 MMVQ 内核。该内核
在写激活的同时读取 bias，而它的内存重叠检查会跳过叶子张量，因为 llama.cpp 的 bias
都是权重。于是内核覆盖了它仍在读取的 bias。在这块 Ampere 卡上 8 个 token 走不做融合的 MMQ，这就是 8 请求
轮次保持稳定的原因；在 Ada 或 Blackwell 上 8 个 token 仍走 MMVQ，同样会受影响。现在图构建器用分配器的 output 标志固定住所有小的上传参数（ids、
路由权重、bias、post-norm 权重）。CTest `moe-fused-bias-alias-cuda`
（`GgmlOpsMoeFusedBiasAliasTest`）在 1、4、7 个 token 下把该内核与精确的主机计算结果
比较。修复前 4 个和 7 个 token 的误差分别高达 644 和 1118（容差为 21 和 25），且重复运行
结果不一致（1 个 token 的情况通过）；修复后与 CPU 后端一致。`moe-fused-bias-alias-metal`
在 Metal 上做同样的检查；Metal 不融合这条算子链，修复前也能通过。

修复后，在 `--conc-gate` 下，三轮运行在 1、4、8 请求轮次的每一步都给出逐位相同的
logits。不加 gate 时，三轮中仍有一轮改变了 8 请求轮次的输出：它的第一个请求在另外七个
到达之前被单独调度到旧模型的 N=1 fused 路径上（该路径已删除）。那一步的 logits 已经不同（42.94 对 42.86），
随后的 argmax 翻转发生在 0.011-0.11 的 margin 上。这属于近似平局一类，`compare.py`
只报告而不判失败。

### 带多模态输入的 prompt：分步不落在模型一起读取的行之间

有一件事绝不能随批次变化：一个多模态行是与哪些多模态行一起计算的。大多数家族的多模态行与文本一样是因果注意，
prompt 可以在任意位置切成多次前向。多模态行还会读取位于自己**之后**的行的模型则不同：一次前向如果在这些行之间结束，
靠前的行就是在没有靠后行的情况下算出来的，而它们的 K/V 行会一直留在缓存里。调度器过去在上限落到的位置结束一步
prefill（与 decode 步并行时为 256 个 token），于是同一个请求在繁忙的服务器上会给出不同的回答：Gemma 4 26B-A4B 单独
服务时在 120 个图像与视频问题上答对 118 个，另一个客户端的文本流同时在解码时只答对 113 个。

现在由模型声明这些分组（`IModelArchitecture.MediaStepPolicy`），所有切分 prompt 的地方都通过同一个规划器
（`MediaStepPlanner`）遵守它们：

| 策略 | 分组 | 由谁声明 |
|---|---|---|
| `Any`（默认） | 无：多模态行是因果的 | 除下面两类之外的所有家族 |
| `WholeSpans` | 一个多模态 span（一张图像的行会读到同一图像中靠后的行） | DiffusionGemma，以及 Gemma 4 的参考 "vision" 掩码 |
| `JointWindows(rows)` | 覆盖 prompt 位置的固定网格中，同一个窗口内的多模态行 | Gemma 4 12B、26B-A4B 与 31B（`rows` 为环形缓存的步长 512） |

- **Prefill 步。** 一步如果会在分组内部结束：当它在分组之前的 token 不超过 64 个（且不超过分组的八分之一）时，
  这一步延伸到分组末尾；否则在分组起点结束，由下一步处理整个分组。这是决定步长的最后一道规则，排在这一步分给它的
  token 数、检查点边界和规范分块之后，单独的请求与并行的请求都一样。从分组起点开始的一步会取下整个分组，
  可以超过 `TS_SCHED_PREFILL_CHUNK` 和 `TS_SCHED_MIXED_PREFILL_TOKENS`。
- **分组放不下时。** 如果一步在其他 prompt 工作之后剩余的空间放不下分组，分组等到下一步并排在最前（每个请求只记录
  一次日志）。大于 `TS_SCHED_MAX_BATCHED_TOKENS` 的分组照样执行，作为该步唯一的 prompt 工作，并在日志中说明一次：预算
  只决定一步取多少 token，而模型只声明它能在一次前向中算完的分组。分组绝不会被切开，也不会有请求因此被拒绝。
- **重放与复用。** 执行器重放丢失的尾部时按同样的方式切分。被复用的前缀不会结束在请求的某个分组内部：它会退回到
  分组起点，因为该分组的缓存行是在没有请求中切点之后各行的情况下计算的。被复用的前缀也不会包含读取过请求中不存在的
  多模态内容的行：在 `JointWindows` 下，前缀缓存按窗口为 span 命名，每一部分都与同一窗口中位于它之后的多模态内容一起
  命名（`MediaStepPlanner.CacheSpans`），因此如果一个 prompt 在某个窗口中去掉、替换或增加了靠后的图片，该窗口中靠前的
  图片会重新计算。
- **模型内部。** 长于环形缓存一步的前向会分成多段执行：一段在会被切开的图像之前结束（`WholeSpans`；行数超过一段
  容量的图像会被拒绝），或者在网格线上结束（`JointWindows`）。网格线是绝对位置，因此分段不随前向的起点移动。

纯文本 prompt，以及多模态行为因果注意的模型的 prompt，保持原有的分步方式。代价是正在解码的请求要等待一个与分组
一样长的步：测量结果见 [Gemma 4“图像行如何注意”](models/gemma4_zh-cn.md#图像行如何注意)。

### 按序列回退路径

回退路径仍运行在 `InferenceEngine` 内部；它不再是服务端外层并发原语。它会把
一个序列的 K/V 状态临时安装到旧模型 cache，调用 `model.Forward(tokens)`，捕获
写满的块，然后切换到下一个序列。这样旧路径或功能受限路径在移植到真正批处理
计算之前仍保持正确。

### 投机解码（MTP / NextN）

开启投机解码时——CLI 或服务端的 `--spec`（环境变量 `TS_SPEC=1`），或者
`--draft-model`（除非给出 `--no-spec`，它本身就会开启投机）——`BatchExecutor` 会为实现了
`ISpeculativeTarget` 的模型对**单序列（无并发）**请求运行共享的 `SpeculativeExecution` 起草 / 验证 /
回滚核心，主干是模型的线性缓存。每步流程：

1. **起草。** `--spec-type` 选中的投机器（默认 `auto`，即使用检查点自带的草稿器，没有草稿器时拒绝；
   `ngram` 不需要草稿器）最多提议
   `--spec-draft` 个 token（`TS_SPEC_DRAFT`；默认 `8`）。除非显式设置窗口，
   模型偏好的窗口会取代它：Qwen 3.5 家族的递归主干、GLM-5.3-Flash 与 Qwen 3.8 Flash Next 为 3，
   ggml 后端上的 Gemma 4 为 7（Metal 上 IQ4_XS 权重更短）。n-gram 另有偏好：`ggml_metal` 上矩阵以
   IQ4_XS 为主的稠密（非 MoE）Qwen 3.5 家族递归主干（非 TP）会把它放宽到 12（13 行验证）。`--spec-pmin`（`TS_SPEC_PMIN`）
   是草稿置信度门限，默认值按算法而定：逐 token 草稿头为 `0.15`，块级草稿器为 `0.35`，
   n-gram 为 `0`。
2. **验证。** 主干用一次批量前向验证所有起草 token。该请求自己的采样器（temperature、top-k/p、
   重复/存在/频率惩罚）对每一行采样，采到的 token 与草稿一致时草稿即被接受。每个输出 token 都采自主干的
   某一行，所以投机只改变一条输出流需要的前向次数，而不改变它可能包含的 token。不过多行验证与单行 decode
   是不同的内核，因此贪心输出只在 logits 近似平局处可能与标准 decode 不同（见
   [What greedy parity delivers](speculative_decoding.md#what-greedy-parity-delivers)，英文）。在 `ggml_metal` 上，所有请求合计不超过
   8 行的步骤以 F32 精度计算 K 量化乘积；9 行及以上把行取为半精度，乘积的偏差约为 2.5e-4，可能分开的平局因此略宽，文本的似然不变
   （Mistral 5 以 16 行窗口处理 55,296 个 token 的文本，困惑度为 6.059，F32 精度下为 6.058，99.1% 的位置 argmax 相同）。
3. **回滚。** 部分接受时，超出已接受前缀的 KV（及任何递归状态）在下一步前被回滚。

三种算法共用 `SpeculativeExecution` 核心，设计见
[Speculative Decoding in TensorSharp](speculative_decoding.md)（英文）：

| 算法 | 草稿器 |
|---|---|
| `draft-head` | 逐 token 草稿头。主干 GGUF 中内嵌的 NextN / MTP（`{arch}.nextn_predict_layers`：Qwen 3.6、Qwen 3.8 27B、GLM 5.2、GLM-5.3，以及共享解码运行时上的 GLM-5.3-Flash）；通过 `--draft-model` 加载的 Gemma 4 独立 EAGLE 风格 `gemma4-assistant` GGUF，其草稿层读取**目标**最后一个 local / global 层的 KV（自身无 K/V）；通过 `--draft-model` 加载的 Qwen 3.8 Flash Next 共享 MTP 头 GGUF，它保留自己的 K/V，因此只对从位置 0 开始 prefill 的请求投机。服务端和 CLI 只在本次运行用内嵌模块起草时（`--spec`，算法为 `auto` 或 `draft-head`）加载它；其他运行把它的权重留在文件里，请求的 slot 也不保留它的行。 |
| `block` | 通过 `--draft-model` 加载的块级草稿器：用于 Muse-Glimmer 与 Qwen 3.5 家族的 DFlash / DFlash2，以及 Mistral 5 的 DFlash2。DeepSeek V4.1 的 DSpark：`deepseek41-dspark` 草稿器或 1017 的 `dflash` 导出，在每个后端上。 |
| `ngram` | 无需权重：在序列自身的 token 上做后缀匹配。 |

草稿被拒时，Qwen 3.5 家族或 Qwen 3.8 Flash Next 主干（共享解码运行时）无需第二次前向即可提交已接受行之后的
GatedDeltaNet 状态（GGML 计算图为每个验证行保留状态；逐算子路径保留窗口的输入并重放已接受前缀）；Gemma 4 回退注意力 KV 位置，并放回被验证覆盖的滑动窗口行（其草稿器在给定 `(token, h)`
时无状态）；共享解码运行时上的 GLM-5.3-Flash 用保留行保存的 KDA 输入重新步进，而其旧引擎（已在 S11 阶段删除，2026-12-17）当时恢复 KDA 状态快照，再重新前向已接受的前缀。

投机只在模型声明有收益（`SpeculationProfitable`）时启用，这由各模型自己决定：Qwen 3.5/3.6/3.8 与
GLM 5.2 / GLM-5.3 在所有后端上；Gemma 4 在 ggml 后端（含 `ggml_cpu`）与纯 C# `cuda` 后端上；
Qwen 3.8 Flash Next 在其可加载的所有后端上；GLM-5.3-Flash 在所有后端上；Muse Spark 在 GGML 后端上（仅 n-gram），其原生 `--tp` 除外；Muse-Glimmer 在所有后端上；DeepSeek V4.1
在所有后端上（n-gram 草稿或 DSpark 草稿器）；Nemotron-H 在所有后端上（n-gram 草稿或 Nemotron 3.5 MTP 头）；GPT OSS 在所有后端上（n-gram 草稿或 gpt-oss-20b DFlash 草稿器）；Mistral 5 在所有后端上（MTP 头、DFlash2 草稿器或 n-gram 草稿）。Mistral 3 与
Hunyuan Dense 没有实现投机主干，对任何算法（包括 n-gram）都走标准 decode。在共享解码运行时之外，并发批次从不投机——当有多个
序列在运行时，每个序列都走普通的批处理 / 回退步骤；运行时的统一步则在一次前向中验证每个投机请求的窗口。无法挂载的 `--draft-model`（草稿器不匹配或不完整，
或模型拒绝投机）会在服务端启动时立即失败（`SpeculationStartupValidation`）。`--spec` 不会关闭 Radix
前缀缓存；Qwen 3.5 家族的 NextN 头会在复用前缀之后重启自己的私有缓存（见
[Arming after a reused KV prefix](speculative_decoding.md#arming-after-a-reused-kv-prefix)，英文）。

### 投机成本表与首次启动

投机步起草多少、验证多少行，由一张实测的成本表决定（`SpeculationCostTable`，见
[Windows and drafts from measured cost](speculative_decoding.md#windows-and-drafts-from-measured-cost)，英文）：各行数的验证步、
草稿过程、普通解码步，以及 2、4、8、16 条序列同时运行的步各需多少时间。模型与其草稿器在某个设备上首次启动时测量一次并写入磁盘，
之后的启动直接读取。`config/` 中的预设在一张 A40 上（`ggml_cuda`，模型文件已在页缓存中；从启动到 `/health` 首次应答；四次启动的中位数，
Qwen4-35B-A3B 需要测量时为五次，26B-A4B 读取成本表时为一次）：

| 模型 | 测量 | 就绪（需要测量） | 就绪（读取成本表） |
|---|---|---|---|
| Gemma 4 E4B Q8_0 | 2.9 秒 | 5.8 秒 | 2.7 秒 |
| Gemma 4 26B-A4B UD-Q4_K_XL | 3.3 秒 | 7.1 秒 | 3.7 秒 |
| Qwen4-35B-A3B UD-Q4_K_XL，DFlash2 | 8.2 秒 | 13.0 秒 | 4.8 秒 |

某个构建的第一次启动还要多 1.2 到 2.7 秒（每个模型两到三次启动）：它还要编译启动所用的方法，并为之后的启动记录下来。

每张表是一个约 2 KB 的 JSON 文件 `<model>-<hash>.json`，位于 `TENSORSHARP_SPEC_COSTS_DIR` 或 `~/.cache/tensorsharp/spec-costs/`
（遵循 `XDG_CACHE_HOME`）。它的键包含模型文件、架构、草稿器、后端、处理器与进程可用的线程数、`CUDA_VISIBLE_DEVICES`、模型所用每个 GPU 的名称、
调度器同时运行的最大序列数（`TS_SCHED_MAX_RUNNING_SEQS`）以及构建（托管程序集与原生库；换用另一个 ggml 版本重新编译也算）；其中任何一项不同（例如更新 TensorSharp 之后），启动时都会重新测量
并另存一个文件。加载日志会写明是哪种情况：`Speculation costs: measured in N ms, written to PATH` 或 `Speculation costs: read PATH`。
删除该文件即可重新测量。

服务器运行期间由 Web UI 或某个请求换上的模型，也用同样的方式读取或测量成本表；TensorAgent 在电脑上加载带草稿器的目录模型时也是如此（成本表放在
应用自己的数据目录里）。在手机上，应用不做测量，使用投机器自己的窗口和门限。

**可以分支的提议。** 过去的验证窗口只是一条链：第一个被拒的提议之后的行都白算。DFlash2 草稿器会给出相邻位置候选之间的全部得分，
因此在能够支持的模型和后端上，统一步改为验证一棵树（`DraftTree`，见
[Proposals that branch](speculative_decoding.md#proposals-that-branch)，英文）：按“回复走到该提议的概率”从高到低选取提议，这个概率在服务运行中
根据草稿器给出的概率、候选名次和深度学习得到；验证多少提议仍由成本表决定，每个请求最多 15 个，或显式设置的 `--spec-draft` 所允许的数量。每一行的位置由其深度决定，注意力掩码只让它看到
窗口之前的文本和它所跟随的行，递归层从它所跟随的行之后的状态继续。提交时，被接受路径上的行移动到链本应占据的单元。每个输出 token 仍采自其前文所在的那一行，
因此采样输出的分布不变。它在单设备、f16 或 f32 K/V 下用于 Muse Glimmer（`ggml_metal`、`ggml_cuda`、`ggml_cpu`）与 Mistral 5（`ggml_metal`），单个请求与多个并发请求均可。
其他模型和后端仍验证单链。有两个后端实测过，树并不更快，因为每一行自身的开销太大：Glimmer 1.5 的 INT4 乘积每多一行，直接 CUDA 后端多花 12 ms，
`ggml_vulkan` 在九行以内多花 3 到 20 ms（A40 上 38 条提示，树 49.2 tok/s，链 49.0 tok/s）。提示词查找的复制、显式设置的 `--spec-pmin`、`ggml_cuda` 的逐行不变模式（`TS_GGML_ROW_INVARIANT_DECODE=1`）以及 `TS_SPEC_TREE=0` 也验证单链。统计行中的 `treeSteps` 是提议发生分支的步数。

在 M5 Pro（20 个 GPU 核心）上对服务端发送贪心请求，每秒 token 数，先链后树（16 条代码、8 条散文、8 条中文、6 条推理提示的均值，每条最多 384 或 400 个 token）：

| 模型 | 代码 | 散文 | 中文 | 推理 | 四个请求并发 |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B INT4-Q4_K，DFlash2 | 90 → 104 | 40 → 46 | 24 → 29 | 80 → 95 | 190 → 201 |
| Mistral 5 Nano UD-IQ2_XXS，DFlash2 | 98 → 105 | 74 → 78 | 81 → 83 | 106 → 115 | 179 → 178 |

在 `ggml_cuda` 上（RTX PRO 6000 的一个 46 SM、24 GB 分区），Muse Glimmer 1.5 对同样提示的贪心回复：代码 131 → 150、散文 51 → 64、中文 37 → 43、
推理 125 → 139 tok/s；四个请求同时进行时合计 344 → 373 tok/s。在整张 A40 上（每条回复最多 256 个 token）：代码 183 → 208、散文 92 → 109、中文 63 → 71、
推理 175 → 208 tok/s，四个请求合计 427 → 448 tok/s。

**采样回复的提议。** 温度大于 0 时，每一行的 token 是抽出来的；草稿器若总是提议最可能的 token，抽到别的 token 时就会被拒。TensorSharp 的采样器给每个
token id 一个噪声值（`DrawNoise`），由回复的种子、该 token 在回复中的位置和该 id 决定，然后取“对数权重 + 噪声”最大的 token。这样每个 token 被抽中的概率正好是它的权重
（Gumbel-max 规则；最可能的 64 个 token 逐个比较，其余作为一组），而且后面各行的噪声在计算这些行之前就已知。因此 DFlash2 草稿器的候选按同样的噪声打分（`DraftLattice.Under`），链和树都适用：它提议的是可能被抽中的
token，而不只是概率最大的 token。回复本身不受影响：草稿的得分只决定验证什么，每个 token 仍按同一规则从自己那一行抽取，分布就是模型的分布；同一个种子在有无草稿器时得到同一条回复
（不同窗口所用内核之间的近似平局除外）。M5 Pro 上按预设的采样参数，每秒 token 数，先不用噪声、后使用噪声（三个种子、各 500 个 token 的平均；文本会在这类平局处分开，因此单个格子有百分之几的波动）：

| 模型 | 代码 | 散文 | 推理 | 中文 |
|---|--:|--:|--:|--:|
| Mistral 5 Nano，DFlash2 | 75.5 → 77.7 | 67.5 → 71.6 | 99.4 → 104.9 | 67.1 → 69.4 |
| Qwen4-35B-A3B，DFlash2 | 169.8 → 175.9 | 82.3 → 80.7 | 180.8 → 191.2 | 78.4 → 79.2 |
| Muse Glimmer 1.5，DFlash2 | 107.7 → 107.8 | 29.7 → 30.8 | 102.1 → 108.2 | 24.8 → 24.6 |

在 `ggml_cuda` 上（RTX PRO 6000 的一个分区），Muse Glimmer 1.5 对另外 22 条提示在温度 1 下的回复（各三个种子）：散文从 60.8 到 64.6 tok/s，中文从 40.7 到 39.7，推理从 124.0 到 130.2。
在 A40 上，温度 1 下的 44 条回复平均快了 3.9 %（Mistral 5）和 1.7 %（Qwen4-35B-A3B），标准误为 1.1 和 1.0。

`TS_SPEC_NOISE=0` 恢复为提议最可能的 token。逐 token 草稿头（MTP）的草稿在设备上选取，不使用噪声。

**在容器中**，主目录每次启动都是新的，因此每次启动都会测量。请把成本表的目录放在服务器用户可写的挂载上：新建的命名卷属于 root，而
`TensorSharp.Server.Host/Dockers` 的镜像以 uid 1000 运行。启动所用方法与 CUDA 内核的记录也可以放到同一个挂载上
（`TENSORSHARP_JIT_PROFILE_DIR`；默认在服务器二进制旁，也就是容器自己的可写层里）：

```bash
docker run ... -v /srv/tensorsharp-cache:/cache \
  -e TENSORSHARP_SPEC_COSTS_DIR=/cache/spec-costs -e TENSORSHARP_JIT_PROFILE_DIR=/cache/jit-profiles ...
```

同一镜像在同类机器上的下一个容器会直接读取它们：键中不含主机名，而每个容器都会得到新的主机名。以上由代码得出，尚未在容器中实际验证。
目录不可写时，只是每次启动各自测量（加载日志中为 `not written: this launch only`）。`TS_SPEC_ADAPTIVE=0` 跳过测量，同时也放弃了它的用途：
按实测成本选择的窗口与草稿长度，以及成本调节器。

## 模型状态

`--no-continuous-batching`（`TS_SCHED_DISABLE_BATCHED=1`）会让所有模型都走按序列路径。

| 模型家族 | 批处理 / 分页状态 | 子开关 |
|---|---|---|
| Mistral 3 | 默认 `ForwardBatch` 路径。使用分页 K/V、YaRN 感知位置、原生分页注意力，并在 prompt 准备后注入视觉 embedding。已在 Ministral-3-14B 上验证；长上下文原生分页注意力比旧按序列 GGML 路径快约 21%。 | 无 |
| Gemma 4 | 共享解码器运行时的批处理步骤（`Gemma4RuntimeModel`）：覆盖所有检查点（带 per-layer embedding 与 KV 共享层的 E2B/E4B、12B/31B、26B-A4B MoE）、多模态提示、块量化缓存与投机解码（通过 `--draft-model` 加载 `gemma4-assistant` 草稿头、n-gram、DFlash）。 | `--no-continuous-batching` 以及运行时自身的开关。 |
| Qwen 3.5 / 3.6 / 3.8 family | 共享解码器运行时（`Qwen35RuntimeModel`）。每个请求有自己的 slot：attention K/V 加上 GatedDeltaNet 递归状态。运行中请求的 decode 与 verify 步作为一张图执行（GGML 上为分页批量前向，其他后端为按 slot 的程序）。已结束的会话与共享前缀检查点由 radix 前缀缓存保留，仅限精确前缀，因为递归无法回退。投机使用内嵌的 NextN/MTP 块、DFlash / DFlash2 草稿器或 n-gram。所有后端（包括 `--backend cuda` 上的稠密 NVFP4 检查点）都运行这一运行时。 | `TS_RETAINED_FUSED_CACHE_MAX=0` 关闭保留；`--spec` 开启投机。 |
| GPT OSS | 共享解码运行时（`GptOssRuntimeModel`）。每个请求有自己的 slot，K/V 常驻设备；每个偶数层的 128 token 滑动窗口保存在 768 单元的环中。运行中请求的 prompt 分块与 decode 行在所有后端上作为一张图执行，`--tp` 与 `--layer-split` 下同样如此。已结束的会话与检查点通过运行时的 holder 适配器保留（捕获、克隆、交接 holder、导出 / 导入）；不提供 K/V 块快照，因为环不按位置寻址。投机使用 n-gram 草稿或 gpt-oss-20b DFlash 草稿器（`--draft-model`）。在一张 A40 上，服务端在 `ggml_cuda` 上 8 个并发请求的合计 decode 为 230.4 tok/s，已删除的旧模型为 151.0 tok/s（[模型卡](models/gptoss_zh-cn.md)）。 | 与其他运行时家族相同：`--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED`。 |
| Nemotron-H | 共享解码运行时（`NemotronRuntimeModel`）。每个请求有自己的 slot：Mamba-2 conv 窗口与 SSM 状态，以及注意力层的分页 K/V。运行中请求的各步在所有后端上作为一张图执行，`--tp` 与 `--layer-split` 下同样如此。已结束的会话与检查点通过运行时的 holder 适配器保留；缓存的前缀在其检查点处携带 Mamba-2 状态，因此续接时 K/V 行与递归状态一起恢复。图像与音频 embedding 作为排队的媒体行写入。投机使用 n-gram 草稿或 Nemotron 3.5 MTP 头。在一张 A40 上，服务端完成 8 个并发 Nemotron 3.5 Lightning 提示用时 2.4 秒，已删除的旧模型为 33.3 秒（[卡片](models/nemotron_zh-cn.md#11-迁移验证)）。 | 与其他运行时家族相同：`--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED`。 |
| GLM-5.3-Flash（`glm5next`） | 自 2026-12-15 起运行于共享解码运行时（`Glm5NextRuntimeModel`）。每个请求有自己的 slot：KDA 卷积与 delta-net 状态，以及 K = V latent 与 indexer 行。运行中请求的提示分块与任意批宽的 decode 行在一步内完成，`--tp`、`--layer-split` 及其混合下同样如此。radix 前缀缓存把该系列视为递归型并保留提示末尾检查点。投机使用 n-gram 草稿或 checkpoint 自带的 NextN 头。在四张 A40 上 `--layer-split 4` 时，C = 8 的合计解码为 82.3 tok/s，旧引擎 41.7（[卡片](models/glm_zh-cn.md#共享运行时上的服务)）。`ggml_vulkan` 与多节点 `ggml_cuda` 分别在 2026-12-16 与 2026-12-17 之前运行旧引擎；S11 阶段已于 2026-12-17 删除该引擎。 | 与所有运行时系列一样，`--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED`。 |
| Mistral 5（`nemochonk`） | 共享解码运行时（`NemoChonkRuntimeModel`）。每个请求有自己的 slot：32 个递归层的卷积窗口与 delta-product 状态，以及 8 个稀疏注意力层的 K/V 与 indexer 行。运行中请求的提示分块、decode 行与验证窗口在一步内完成，`--tp`、`--layer-split` 及两者混合下同样如此。radix 前缀缓存把该系列视为递归型并保留提示末尾检查点，图片之后也一样。投机使用 MTP 头、DFlash2 草稿器或 n-gram 草稿（[卡片](models/mistral5_zh-cn.md)）。 | 与所有运行时系列一样，`--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED`。 |
| GLM 5.x（`glm-dsa`） | 没有 `ForwardBatch`：MLA 每个 token 只存一行压缩表示，DSA indexer 又要对同一段连续历史打分，没有分页 KV 布局可批。并发改由原生**序列 slot** 承担（`TSGgml_GlmSlotAlloc` / `SetActiveSlot` / `SlotFree`）——绑定请求只是切换活动 slot，不搬运 KV 字节，每个 slot 的计算图独立缓存与捕获。在此之上默认启用批量融合 decode（一张图、每序列一个 token，整批只读一遍权重）：4 个并发请求时合计 decode 提速 1.81×。批处理会改变 GEMM 形状，而 2 bit MoE 可能把这点差别放大成不同的专家选择。 | `TS_BATCHED_FUSED_DECODE=0` 关闭批量 decode。 |
| Hunyuan Dense | 默认 `ForwardBatch` 路径，使用 F32 分页缓冲。块量化（`q8_0` / `q4_0`）KV cache 会保留 KV 快照换入路径，该路径能精确处理这些 dtype。 | — |
| Muse-Glimmer | 运行在共享解码运行时上：统一步把并发请求放在各自的请求槽位中批处理（39 个滑动窗口层保留 2560 单元的环），`--tp` 与 `--layer-split` 下同样如此。属于 Radix holder 家族（结束状态、检查点与检查点文件）。DFlash 需 `--draft-model`，n-gram 无需草稿模型。 | 与其他运行时家族相同：`--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED`。 |
| Muse Spark | 在 `ggml_cuda` / `ggml_vulkan` 上，原生整模型执行器用自己的**序列 slot** 处理并发（每个 slot 在各层所在 GPU 上持有 F16 K/V，`ggml_cuda` 上 `--tp N` 时则按 KV 组切分到各 GPU；46 个滑动窗口层使用环形缓冲）：所有运行中请求的 decode 步共享一张带按序列掩码的计算图，同时到达的文本提示在一张图中 prefill，图像嵌入在图内替换占位行。完成的 slot 会被保留并移交给延续该会话的请求（可先回退），模板前导与共享系统提示会被写入一个检查点 slot，再克隆进新会话。按层切分在 CUDA GPU 间流水化 prefill 时，单个 prompt 按模型选择的步长 prefill（8,192 token；见下文 `TS_SCHED_SOLO_PREFILL_CHUNK`）。逐算子路径（`TS_MUSE_SPARK_NATIVE=0`，以及 `ggml_vulkan` 上的 `--tp`）属于 Radix 页面家族；它的打包分页 `ForwardBatch` 需要 F32 KV 且只接受纯文本请求。 | `TS_MUSE_SPARK_NATIVE=0` 选择逐算子路径；`TS_MUSE_SPARK_PLAN_SLOTS` 在放置规划中预留 slot；`TS_MUSE_SPARK_PIPELINE=0` 关闭流水化 prefill（见 [Muse Spark 卡片](models/muse-spark_zh-cn.md#选项)）。 |
| DeepSeek V4.1 | 共享解码运行时（`DeepSeek41RuntimeModel`）。每个请求有自己的 slot：滑动窗口环、压缩注意力缓存、压缩器状态环与 Engram token 历史。运行中请求的各步在每个后端上作为一个计算图运行，`--tp`、`--layer-split` 及其混合放置下也是如此。已结束的会话与检查点通过运行时的 holder 适配器保留；按位置寻址的状态按位置回退。投机使用 n-gram 草稿或 DSpark 草稿器（`--draft-model`）。在四张 A40 上，30 个两轮会话的第二轮全部复用了前缀，已移除的引擎只复用了 14 个（[卡片](models/deepseek41_zh-cn.md#服务与-kv-复用)）。 | 与每个运行时家族一样使用 `--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED`。 |
| Qwen 3.8 Flash Next（`qwen4exp`） | 共享解码器运行时（`Qwen4ExpRuntimeModel`），与 Qwen 3.5 相同的 slot、批量步与保留机制，另加该家族的 hyper-connection 流、PLE n-gram 行与 QSA。`--layer-split N` 按整层放置，`--tp N` 在 GGML 与 `cuda` 上运行按 rank 的图。共享 MTP 头或 DFlash2 草稿器（`--draft-model`）负责投机。`--backend cuda` 同样运行这一运行时，其图运行在 CUDA 图执行器上。 | `TS_RETAINED_FUSED_CACHE_MAX=0` 关闭保留；`TS_MOE_HOT_TIER_GB` 设定主机专家在加速器上的 tier 大小。 |
| DiffusionGemma | 运行在共享解码运行时上的独立文本扩散路径。`Forward(int[] tokens)` 刻意不支持；生成会迭代去噪固定长度 canvas block，每一步都是基于提示缓存的一张计算图。Web UI 请求共享 `DiffusionBatchScheduler`，在 block 之间接纳并发请求。 | `DIFFUSION_STEPS`、`DIFFUSION_MAX_BATCH`。 |

### Radix 前缀缓存

跨请求的提示复用由一个索引统一负责，即 Radix 树（`TensorSharp.Runtime/Scheduling/PrefixCache/` 中的
`PrefixTree`，由引擎线程上的 `PrefixCacheCoordinator` 驱动）。它服务于服务端、CLI 生成与 TensorAgent。
请求的 radix 键是它的 prompt token，每个媒体区间以其内容身份为键；每个
节点记录请求可以从这里续接的状态：

- **页面**：主机 slab 上的 KV 快照或模型自己的分页块，用于没有续接 holder 的家族（Mistral 3、
  Hunyuan Dense、Muse-Glimmer）。
- **终态（end state）**：模型自己持有的续接状态。Gemma 4、Qwen 3.5 / 3.6 / 3.8 家族（`qwen35`、
  `qwen35moe`、`qwen3next`）、Qwen 3.8 Flash Next、Nemotron-H（其状态包含 Mamba-2 conv 与 SSM 状态）、Mistral 5、GPT OSS 与 DeepSeek V4.1 可以复制它，因此已结束的会话会被保留给下一轮，
  共享公开前缀末尾的状态会被做成检查点并克隆到每个新会话中。前提是它们运行按请求的状态：
  GGML 后端上使用 fused holder 的 Gemma 4，以及在共享解码运行时 slot 上、递归状态可复制时的 Qwen 3.5 家族、
  Flash Next 与 Nemotron-H（多节点流水线除外），且 `TS_PER_SEQ_FUSED=0` 时一律没有。GPT OSS 与 DeepSeek V4.1 在所有后端上都通过运行时 slot 做到这一点。其他情况下只续接主缓存。
  GLM-5.2 / GLM-5.3（`glm-dsa`，原生执行器）无法复制原生 slot：只能把它整体交给延续该会话的那一轮（只在
  `TS_RETAINED_FUSED_CACHE_MAX` 不为 0 时），也不做共享前缀检查点。

有些会话的工具相同、系统文本却各不相同（例如智能体把日期、工作目录或任务写进系统文本，而模板先渲染工具），它们没有
完整的共享前缀。因此 chat 层会把请求的公共前缀与最近几个请求的公共前缀比较；如果两者在 256 个 token 或更靠后的位置才分叉，
该请求也会在那里发布一个检查点，位置取 32 个 token 的整数倍（`ChatGenerationPipeline.ComputeRelatedPrefixTokens`）。
从第三个这样的会话起就可以从它开始，与第二个同时到达的会话会等它做好。它同样计入下面的预算；超出预算时，
两个公共前缀的共同祖先最先被淘汰，除非它已经服务过至少两个请求，并且有一个无人再用的前缀末尾可以代替它被淘汰。
它不写检查点文件，因为重启之后没有可供比较的前缀。Qwen4-35B-A3B 在 M5 Pro 上跑 31 个智能体任务（每个约 1,250 个提示 token，
其中 1,069 个是工具），每个任务首 token 的中位数从 0.62 秒降到 0.32 秒。

同时到达的请求不需要更早的请求来参照。调度器在分配一步之前，会把等待中请求的公共前缀与排在前面的提示逐一比较
（`ContinuousBatchScheduler.HoldBackSharedPrefixes`）。如果在两者本来就会共享的最后一个检查点之后、且在缓存已有的部分之后，
两者仍有 256 个或更多 token 相同，前一个请求就在那里做一个检查点。它用这一步的全部提示预算计算两者共有的部分
（这一段，或整个公共前缀），其他请求等它做好，再从这个检查点开始。在同一台 Mac 上同时启动四个这样的智能体（每个约 1,255 个提示 token，其中 1,056 个相同），
它们的提示处理时间从 1.31 秒降到 0.87 秒。

预算沿用已有的开关：`TS_PREFIX_CHECKPOINTS_MAX` 约束公共检查点，`TS_RETAINED_FUSED_CACHE_MAX` 约束保留的
按会话终态（未设置时取调度器的运行中请求上限且至少为 4，使每个并行运行的请求都保有自己会话的状态；
字节数由显存而不是这个数量约束）。复用要求
渲染出的 token 完全相同（包括工具 schema、聊天模板与思考设置），止于每个模型可续接的边界与显式的缓存断点，
并且总会留下至少一个 prompt token 去计算。下文的会话作用域规则照常适用，媒体身份也一样（区间以内容为键，
复用长度不会切断区间）。复用能否越过媒体区间取决于各家族的前缀缓存能力：Gemma 4、Qwen 3.5 / 3.6 / 3.8
家族、Qwen 3.8 Flash Next、Mistral 5、GPT OSS 与 DeepSeek V4.1 可以越过；其他树家族（Mistral 3、Nemotron-H、Muse-Glimmer、Hunyuan Dense、
GLM 5.x）的复用止于第一张图片、视频帧或音频片段。DiffusionGemma
与图像/视频模型不使用它。

在 Mac 上，字节数由 macOS 能给出的内存约束。那里 GPU 与其他一切共用同一块内存，保留的状态与权重一样被固定（wired），
所以在它分配之后测得的空余量永远不会低于已缓存的量：一个 Qwen3.8-27B 的 MLX 服务在 48 GB 的 Mac 上保留了 16 个按整段上下文
分配的会话，占用超过 34 GB，开始换页后解码慢了 3 倍。现在模型报告 macOS 不经压缩就能给出的内存（空闲与可清除页、干净的文件缓存）
比 7 GB 与内存 15% 中的较大者少了多少，前缀缓存在接纳请求之前、保留一个状态之后，按从旧到新、不动公共前缀的顺序，淘汰同样多字节的
保留状态（`IPrefixCacheModel.QueryHostMemoryDeficitBytes`）。克隆与 holder 池所依据的主机空余量也按同样的规则约束。其他平台不受影响。

淘汰时会留下马上又要读取的状态，因为下一次预填充只会再用掉同样多的内存。到达的请求先做复用规划，它要接着用的状态不会被淘汰。
缺口不超过上述保留量的一半时（`IPrefixCacheModel.ToleratedMemoryDeficitBytes`），很快会继续的会话也保留状态：
数量等于最近 2 到 4 分钟内同时运行的请求数，再加一个（例如正在等待子智能体的主智能体）；两分钟没有新请求后再归还。
缺口更大时，以及这两分钟过后，与严重内存压力时一样，只保留最近使用的那个会话的状态。
在 48 GB 的 Mac 上，Qwen4-35B-A3B 的可用内存一直比保留量少 0.3–4 GB。没有最后一条规则时，每一轮智能体调用只复用
7–22K token 的共享系统提示，并重新处理最多 44K 个会话 token；没有前面几条时，机器只差 4–480 MiB，四个同时运行的智能体
在 32 个后续轮次中就丢了 8 次自己的状态，现在差 1.5 GB 也不会丢。

权重以映射方式加载时，这个数字看不到 GPU 工作集已满：映射文件的干净页被算作可用。因此 `ggml_metal` 上的 Qwen 3.8 Flash Next
还会报告：释放空闲的计算图 arena 之后，工作集在保留余量之外还差多少才能放下再一个请求的状态；缺口取两者中的较大者。
在 Strata 的并发轮次中，一个请求在三个已结束会话仍被保留的情况下连续 42 s 拿不到 holder，随后改走没有准入检查的主缓存，
GPU 内存耗尽；现在会先淘汰这些保留的 holder。

`TS_SCHED_PREFIX_CACHE=0` 关闭复用；`--no-prefix-cache`（CLI 与服务端）会设置它，并同时跳过共享 system /
工具前缀的启动预热，以及服务端的检查点文件。`--spec` 不会关闭前缀缓存。（Radix 之前的块哈希共享及其各自独立的
复用路径已被移除；设置 `TS_PREFIX_CACHE_MODE` 会报错。）

### 保留的终态

模型可能无法从按字节保存的分页快照重建完整续接状态，但仍可拥有自包含的 per-request fused holder。
模型声明 `SupportsRetainedFusedCache` 后，正常结束的 holder 会成为其会话在 Radix 树中的终态；同一会话的
后续请求精确扩展已记录的 token 前缀时，再把它重新绑定给新请求。Gemma 4 保留其环形 attention K/V；
Qwen 3.5/3.6/3.8 与 Qwen 3.8 Flash Next 保留请求的 slot（attention K/V 与递归状态）；DeepSeek V4.1 保留请求的
slot（其缓存、压缩器状态与 Engram 历史）。`TS_RETAINED_FUSED_CACHE_MAX=0` 关闭保留，也包括 `glm-dsa` 交出的原生 slot
（原生执行器，一个 slot）。带作用域的会话在主（N=1）缓存上结束的请求，在 fused 步骤接管模型时也会以同样方式
保留，因此不会因为另一个会话插在它两轮之间到达而丢失自己的状态。

在单 GPU 的 `--backend cuda` 上，共享解码运行时（其上的每个模型族：Qwen 3.5/3.6/3.8、Qwen 3.8 Flash Next、Mistral 3、
Hunyuan Dense）自己核算设备内存，并把 CUDA 分配器缓存的大块计为空闲（需要时分配器会
把它们还给驱动）。已结束请求的 slot 原样保留（直接交出，不复制）：会话的下一轮就在这个 slot 上运行，并重放上一轮录制的
decode 步骤和验证窗口。只有较短的 slot（K/V 不超过 512 MiB）才会被复制，而且只复制到池中已能容纳它的 slot 里，这样另一个
会话的下一个请求可以在已结束请求的 slot 上运行并沿用它的录制。在为请求分配 slot、复制 slot（提示末尾的检查点、准入时的克隆）
或运行单个提示的一步之前，它按固定顺序腾出空间，代价最小的先放弃：先是池中的备用 slot，然后是暂存的 decode 录制，再是
保留的 slot 留着的小块验证窗口缓冲区（仅当它们本身就足以补上缺口时才释放；该会话下一轮会重新录制验证窗口），再是前缀缓存
保留的已结束会话（最旧的先释放），对提示步骤最后才清空缓存的计算图。这样被释放的会话下一轮会重新 prefill，并会在 stderr 打印一行说明
释放了几个、为了什么。新请求的 slot 放不下时，若有其他请求在运行它就等待；若只有它自己，则在它的提示运行之前就带着
具体数字被拒绝，而不是跑到一半以 CUDA error 2 失败。当空闲内存低于设备的预留余量（1 GB 与设备容量 1/32 中的较大者）
时，前缀缓存也会淘汰它最旧的条目；CUDA 分配器在采取最后手段（完整 GC 并清空所有缓存块）之前，也会先请模型释放已结束的会话。

在这里，请求的 slot 按设备的剩余空间确定大小，而不是固定为它的预留量（prompt + max_new_tokens + 验证窗口）。在不释放已结束
会话就放得下时，slot 取预留量再加八分之一后所在的容量档（4,096 个单元以内按 1,024 的整数倍，再往上是 2 的幂的 1.25、1.5、
1.75 和 2 倍）；放不下时取放得下的最大的 1,024 整数倍；只有为这一步需要的单元（提示及其第一个 token）才会释放已结束的会话。
slot 需要更多空间时一次扩容一个缓存张量，所以扩容只需要新增的单元和一个张量的空间，而不是 slot 的第二份副本；会话的下一轮
通常放得进它的 slot 已有的容量档。备用 slot 不会大于请求用过的最大的短 slot（结束时以副本保留的 slot，K/V 不超过
512 MiB），所以长会话不会留下数 GB 的备用 slot；已结束请求的 slot 只有在设备除预留余量和一个提示步骤之外还能再空出同样
大小时才放回池中。请求生成的 token 与它的 slot 得到的容量无关。

在 `--backend ggml_cuda` 与 `ggml_vulkan` 上，slot 的设备副本是主机张量的镜像，slot 按请求的预留量创建。请求的 slot（新建、从缓存前缀
克隆或扩容）在分配之前先收回运行中请求用不到的显存，同样是代价最小的先放弃，并且只收回所缺的部分：保留的图计算缓冲区、池中 slot 的副本、
没有运行中请求会重放的计算图，然后是前缀缓存保留的已结束会话，最久未使用的先处理。只要进程在其内存上限（内存 cgroup 的上限，并留出
2 GiB 与上限的 1/16 中较大者）内放得下，会话的行就移到主机，下一轮再上传回来；放不下时，最旧的会话被释放，它们的下一轮重新做 prefill。
新请求所延续的状态绝不会为它自己而释放。stderr 会用一行说明移动或释放了几个会话、为了什么。提示末尾的检查点以同样方式腾出空间，但只在
已结束会话占用的显存足以补上所缺时才这样做，否则不建立该检查点。有其他请求在运行时，仍放不下的 slot 等待其中
一个结束；只有它自己时，设备放不下其 slot 的请求在提示运行之前就被拒绝，并给出它需要的字节数与空闲的字节数（服务端返回 HTTP 507），
下一个请求照常运行。

计算图分配不到显存的步收回同样的内容，以及运行中请求在两个验证窗口之间保留的验证缓冲区，然后重新运行。仍分配不到显存的投机验证会被
放弃：它的请求从窗口之前的状态起普通解码，并且在这些请求结束之前，所有请求的验证合计不超过该窗口一半的行数。此后每连续再被放弃一次，
同样多的请求一起再次尝试完整窗口之前须先结束的请求数就加倍。如果一步因分配不到显存而没有运行任何请求的任何一行（无论这一步分成几次
前向，例如提示与回复分开运行），下一步就轮到没有参与这一步的请求：提示步之后是正在运行的回复，回复步之后是提示。如果那一步也什么都
没有运行，或者没有其他请求，则所有请求中最晚到达的一个交还它的 slot，等另一个请求结束后重新计算它的提示与输出：不会重复发送已发送的 token，它所
延续的会话仍然保留。因此不会反复执行毫无进展的步；只有设备上仅剩一个请求时才以该错误结束。（正在生成语音的回复会被跳过，与块池压力下相同。）

请求中的图片与录音以同样方式腾出空间，与模型家族的编码器无关：编码之前设备空闲显存少于一个 slot 的余量时，以及编码器的计算图分配不到显存时。
请求所延续的会话的缓存状态绝不会为它而释放。编码器的权重随它编码的第一个媒体上传到设备，上传之前先腾出它们所需的空间；有其他请求运行时，上传后仍留出一个 slot 的余量。
显存被运行中的请求占用时，媒体编码等待其中一个结束，期间新接纳的 slot 会留出这部分空间；没有
其他请求运行时编码器仍分配不到显存，请求同样以 HTTP 507 被拒绝。运行已编码行的提示词步分配不到计算图显存时处理方式相同；多设备模型则直接拒绝。（直接 CUDA 后端像其分配器那样收回空闲 slot。MLX、托管的 `cpu` 后端、跨多个节点服务的
模型，以及不在共享解码运行时上的 MiniMax-M3 与 Muse Spark，不收回显存，直接拒绝。）

### 跨请求的提示复用：会话作用域与媒体身份

所有跨请求复用——live 主缓存、保留的终态、共享前缀检查点和页面——都遵守两条规则。

**会话作用域。** 每个 `SequenceState` 携带一个 `CacheScope`（不透明的哈希）以及它的公开边界
`SharedPrefixTokens`（开头的 system/developer 消息加工具声明）。一个作用域在这个边界之后算过的内容可以给谁用
由设置决定：服务端默认给所有发来相同文本的请求用（见[会话之间共用](#会话之间共用)）。本节余下部分说明
`--prefix-cache-isolation lineage`，它让会话互相隔离。这时，其他作用域产生的状态只能复用到
公开前缀为止：通过被克隆的共享前缀检查点，或者把 live cache 回退到恰好这个前缀（这是没有检查点的
模型——例如原生执行器上的 GLM-5.2 / GLM-5.3（`glm-dsa`）——唯一的公开复用；新请求的预填充本来也会覆盖这个缓存，存在检查点时仍优先使用
检查点）。绝不会采纳、回退进入或移走另一个会话的保留 holder，绝不会越过公开前缀续接它的 live cache，
公开前缀之后的页面属于其作用域（Radix 树把作用域记在节点上）。带作用域的
请求也不会克隆比自己公开前缀更长的检查点。作用域由 chat 层给出：

| 请求 | 作用域 |
|---|---|
| 带 `sessionId` 的 Web UI / TensorAgent | 会话及其新会话纪元（`newChat:true` 开始一个新纪元）；把会话绑定到已保存对话的宿主（`WebUiChatService.BindSessionConversation`，TensorAgent 为它打开的每个会话都会调用）改用该对话，因此重新打开一个聊天会延续它自己的缓存状态 |
| OpenAI Chat / Responses、Ollama chat、不带 `sessionId` 的 Web UI | 请求历史证明自己所延续的会话：它最后一条 assistant 消息是本服务器生成并只发给该会话的回合（见下文）；否则（包括两个会话在相同历史之后收到了相同回合的情况，例如对常见开场白的贪心回复）是一个全新的作用域 |
| Skills / 代码工具循环的各轮 | 启动该循环的客户端回合的作用域 |
| CLI | 每个会话一个作用域；`/new` 与 `/reset` 开始新的作用域，每个 JSONL 会话也各有自己的作用域 |
| 不设置作用域的引擎调用方（基准测试） | 每个请求一个全新作用域，因此只共享声明的公开前缀 |

chat 层的原始 token 拼接遵循同样的身份。每个生成的回合都以其之前的客户端可见历史的内容哈希链
（角色、内容、工具调用、按内容计的媒体与附件文件）为键记录下来，同时记录原始输出 token 以及当时发给客户端
的内容（解析后的正文和工具调用，或原始文本）。之后的 assistant 消息只有在（忽略空白后）等于这份
已发出的内容时才会用记录的 token 渲染；客户端自己编写或修改过的 assistant 消息按其自身文本渲染。
在此之前，无状态 API 共享同一份跟踪历史，会把另一个客户端生成的回合拼接到本客户端自己的消息上。
并发的会话也不再相互覆盖记录。

对无状态请求而言这是"以内容为证"，存在一个残余风险：一个请求只要重现了某会话的**任意**一个较早的
生成回合（不只是最新一个），就会延续该会话的作用域，包括其后续回合留下的状态；而确定性（贪心）
回复可以在本服务器之外复现。这样的请求只会复用它自己发来的 token，但 `cached_tokens` 会反映其提示
与该会话后续回合匹配到多远：页面家族上是整页，Gemma 4 上是 holder 末尾的少数 token，
在状态按位置回退的模型（DeepSeek V4.1）上更远。无状态 API 目前还没有按请求的缓存键：连这一点也不应知道的客户端
应在 `lineage` 下使用 Web UI / TensorAgent 的 `sessionId`，或使用以 `--prefix-cache-isolation strict` 启动的服务端，
它会给每个无状态请求一个单独的作用域。

**媒体身份。** 每张图片、视频帧（对）和音频片段都以其字节的 SHA-256 标识。Base64 附件（OpenAI
`image_url`、Responses `input_image`、Ollama `images`、音频）以 `<sha256>.<ext>` 存储且只写一次，
因此客户端每轮重发同一张图片只保留一个文件。视觉与音频嵌入缓存以该内容 id 为键，受
`TS_MM_EMBEDDING_CACHE_MB` 约束并按最近最少使用淘汰，已准备好的提示仍引用的条目不会被淘汰。
请求以位置区间的形式携带其媒体（`SequenceState.MediaSpans`）；当缓存前缀内的每个区间都是同一
位置上的相同内容时，该前缀可以复用，复用长度会被截到它将切断的任何区间的起点。因此第一张图片
之前的文本总是可以复用：radix 键在每个区间的位置上记录其内容 id，因此只差一张图片的两个提示会共享
图片之前的全部内容。

无法精确越过媒体续接缓存的模型声明 `SupportsReuseAcrossMediaSpan = false`，此时复用止于第一个媒体区间。
Radix 树从各家族的前缀缓存能力中读取这条规则，只有 Gemma 4、Qwen 3.5/3.6/3.8 家族、Qwen 3.8 Flash Next、GPT OSS 与 DeepSeek V4.1 能越过媒体区间续接（见
[Radix 前缀缓存](#radix-前缀缓存)）。Gemma 4 使用绝对位置。Qwen 3.5/3.6 的 M-RoPE 提示位置在图片
之后被压缩，位置表之外的每个 token（decode、投机 verify、文本续接）都按其 KV 下标加上该序列的
M-RoPE 偏移（delta）旋转，而每个 holder、检查点和检查点文件（格式版本 2）都保存这个 delta；因此后续
回合越过图片续接缓存，并与重新 prefill 一致（仅差后端 decode 与 prefill 内核之间的数值差异；见 [Qwen 3.5 模型卡](models/qwen35_zh-cn.md)：在 Metal
上，图片之后的 Web UI 回合复用 98% 的提示，首 token 用时 0.13 s，而不是约 1.1 s）。在此修复之前
Qwen 3.5/3.6 声明为 `false`，因为 decode 使用绝对下标。

在复用前缀*之后*预填充图片是另一回事。无法精确做到这一点的模型让
`IModelArchitecture.CanPrefillMediaAfterReusedPrefix` 返回 false，这样的回合便不复用公共前缀之后的内容。
公共前缀本身仍从共享前缀检查点克隆：启用检查点时每次 prefill 都会在该边界切分，所以无论是否复用，媒体
都在它之后预填充；没有公共前缀的回合从零 prefill。目前发布的模型都不返回 false。Gemma 4 过去在超出
滑动窗口时返回 false，直到它的融合 prefill 能在任意起始位置应用图片的双向掩码、逐算子路径能把掩码
映射到已回绕的窗口上；现在图片回合会复用会话的文本，并在融合图上预填充图片（E4B/Metal：一个复用
179 token 的 457 token 图片回合首 token 用时 0.57 s，逐算子路径为 1.25 s，冷启动为 0.64 s；一个超出窗口的
889 token 回合复用 611 token，首 token 0.62 s，不复用时为 0.85 到 0.90 s）。详见
[Gemma 4 模型卡](models/gemma4_zh-cn.md#10-连续批处理前缀缓存与检查点)。

在 Gemma 4 上，不超过 `MaxReusablePrefixTokens`（滑动窗口）个 token 的回合也会续接 live cache。
已回绕环上的回退依旧被拒绝。

准入日志会写明服务该请求的来源——`radix pages`、`radix end state`、`radix batched end state` 或
`radix primary cache`——并带上 token 数；请求什么都没有复用时，写出某个来源拒绝的第一个具体原因。

#### 会话之间共用

`--prefix-cache-isolation`（`TS_PREFIX_CACHE_ISOLATION`）决定一个会话在公开前缀之后算过的内容可以给谁用：

| 模式 | 给谁用 |
|---|---|
| `shared`（默认） | 提示以相同 token 开头的所有请求 |
| `lineage` | 这个会话自己后面的请求 |
| `strict` | 命名聊天会话自己的下一轮；在无状态 API 上不给任何请求用 |

回答里不会出现其他会话的文本：一个状态只在请求自己也发来了相同 token 的范围内供它使用。但回答开始得有多快，以及
`cached_tokens`，会透露问题前面的文本以前是否发给过这个服务端；在 `shared` 下，任何能向它发请求的人都能这样了解其他人
发过什么。**如果服务端的用户之间不应知道这一点，请选择 `lineage`。** 服务端和 TensorAgent 默认共用；嵌入其他程序的引擎
（`ExecutionOptions.PrefixCacheIsolation`）在该程序作出选择之前让会话互相隔离。

每个会话算过的内容仍归它自己所有：其他会话从中开始时总是复制，从不移走；已结束会话的状态离开缓存的顺序与以前相同。
复制的只是两个会话共有的那些 token 的状态，不论原来的会话有多长。
使用 LoRA 适配器的请求既不读取也不留下状态。带显式缓存断点的请求最多读取到最后一个断点，并且只在断点处留下状态，其他请求可以
像读取别的状态一样读取它们。

**文本分叉的地方必须有一个状态。** 能回退的模型（只有注意力的模型；滑动窗口则在环的空余行数之内）从提示末尾的状态退回
去，页面则在每个块上都可用。递归状态只能从保存过的位置继续（Qwen 3.5 / 3.6 / 3.8、Qwen4、Qwen 3.8 Flash Next、
Nemotron-H、Mistral 5）。所以在会话共用、而最后的状态退不回那么远时，提示还会在问题开始的地方留下一个状态，前提是它前面至少有
2,048 个没有其他状态覆盖的 token。这个位置在消息所附的最后一个文件之后；没有标记文件时（文本直接粘贴在消息里），
取提示末尾之前 256 个 token。这需要单独的一步，以及多一份状态的副本。

在所有模式下，如果一个提示在它复用的部分之后至少 1,024 个 token 处，才与它可以读取的较早提示分叉，它就在分叉处留下一个
状态。于是反复修改的消息从第三次起只从修改处开始计算；对共用文档提出的长问题，文档总共只算两次，而不是每次都算。同时
到达的请求对共有的部分也只算一次：其他请求等第一个请求的状态，与等待公开前缀时一样（`HoldBackSharedPrefixes`）。

被其他会话用过的状态比会话自己较早的状态保留得更久。它们与所有状态一样计入 `TS_RETAINED_FUSED_CACHE_MAX`，但为其他会话保存的、
或被其他会话读取过的状态中，最近用过的几个不占名额，最多为该值的四分之一（服务端默认的 16 对应 4 个）。所以即使前几分钟内服务过的会话
已经占满名额，新文档后面的状态也能留下。如果该值不超过 3，就不为其他会话保存状态，因为一个会话自己就会留下这么多。

Qwen4-35B-A3B 在 M5 Pro 上，提示由文档和问题组成，共 8,237 个 token，新会话的首 token 时间：再次发送相同的提示 0.01–0.02 秒，
对同一文档换个问题 0.13–0.14 秒；会话互相隔离时为 2.4 秒。第一个请求与隔离时一样快（2.5 秒）。

## 测试覆盖

| 范围 | 测试 |
|---|---|
| 调度器 / 块池 | `ContinuousBatchSchedulerTests`、`PagedKvCacheTests`、`PagedKvCacheCodecTests` |
| Radix 前缀缓存 | `InferenceWeb.Tests/PrefixCache/`：`PrefixTree*Tests`、`RadixKeyTests`、`ResumabilityRulesTests`、`PrefixCacheContractConformanceTests` 与 `PrefixCacheFamilyCoverageTests`（按家族的契约）、`RadixPagedEngineTests` / `RadixHolderEngineTests`（引擎集成）、`TreeTraceHarnessTests`（`Category=PrefixCacheProperty`）；`PrefixCacheStartupTests`；受模型门控的 `Qwen35MtpPrefixCacheTests`（复用前缀之后的 NextN 投机） |
| 批处理执行原语 | `BatchedExecutorTests`，覆盖托管分页注意力正确性与多序列 logits 路由；`InjectShortfallAccountingTests`（页面注入提前停止即视为未命中，绝不留下部分状态） |
| 跨请求隔离与媒体身份 | `ModelServiceRawTokenHistoryTests` 与 `ToolTranscriptSpliceTests`（按内容校验的原始 token 拼接）、`ContentAddressedMediaTests`；`Gemma4MediaAfterReusedPrefixExactnessTests`（受模型门控：复用前缀之后的图片或音频回合对比冷启动 prefill）与 `Gemma4SoftTokenMaskTests` |
| 越过媒体复用（Qwen 3.5 M-RoPE） | `Qwen35MRopeReferencePositionTests`（与 SGLang `get_rope_index` 夹具比较位置），需显式启用的 `Qwen35ImageFollowUpExactnessTests`（真实权重下图片之后复用与冷启动对比，单请求与并发，检查点文件往返） |
| 按模型正确性 | `Qwen35BatchedCorrectnessTests`、`Mistral3BatchedForwardTests`、`Gemma4BatchedForwardTests`、`NemotronBatchedCorrectnessTests`、`NemotronRuntimeTests`、`GptOssRuntimeTests` |
| 后端融合下的批处理 MoE 内核 | 原生 CTest `moe-fused-bias-alias-cpu` / `moe-fused-bias-alias-cuda` / `moe-fused-bias-alias-metal`（`GgmlOpsMoeFusedBiasAliasTest`）：带每专家 bias 的独立 MoE FFN 内核与精确主机计算结果对比，1、4、7 个 token，重复执行 |
| 投机解码 | `SpeculativeExecutionTests`（起草 / 验证 / 回滚核心）、`SpeculatorRegistryTests`、`NGramSpeculatorTests`、`SpeculationCostGovernorTests`、`NemotronRuntimeTests` 与 `GptOssRuntimeTests`（`SpeculativeDecodingMatchesPlainGreedy`）、可选端到端 `Qwen36SpeculativeTests`（`TS_TEST_QWEN36_SPEC=1`）与 `Gemma4SpeculativeTests`（`TS_GMTP_E2E=1`），需真实 GGUF |
| 按模型性能探针 | `Gemma4BatchedPerfBench`、`Qwen35BatchedPerfBench`、`NemotronBatchedPerfBench` |
| DiffusionGemma 路径 | `DiffusionGemmaTests` 覆盖去噪、prompt-KV 缓存与批处理生成探针 |
| 端到端引擎行为 | 通过 `TS_TEST_MODEL_DIR` 指向真实 GGUF 后运行的 `EngineParallelInferenceTests` |
| 服务端参数翻译 | `ServerOptionsBuilderTests` 覆盖 `--continuous-batching`、`--no-continuous-batching` 与 `--no-prefix-cache`（以及 `--spec` 保持 Radix 开启） |

## 配置

| 变量 | 默认 | 作用 |
|---|---|---|
| `TS_SCHED_DISABLE_BATCHED` | `0` | 设为 `1` 后，即使模型实现了 `IBatchedPagedModel` 也强制按序列 KV-swap 回退。 |
| `TS_SCHED_MAX_BATCHED_TOKENS` | `4096` | 每步 token 预算。模型一起读取的多模态行分组（见[带多模态输入的 prompt](#带多模态输入的-prompt分步不落在模型一起读取的行之间)）即使大于该值也在一步内完成。 |
| `TS_SCHED_MAX_RUNNING_SEQS` | `16` | 最大同时执行序列数。 |
| `TS_SCHED_PREFILL_CHUNK` | 未设置 | 同时运行回复的一步中，每个请求的 prompt token 数。未设置时，prompt 与回复轮流执行，不超过 256 个 token 的 prompt 与回复一起计算（见[一步计算哪些 prompt](#一步计算哪些-prompt)）。没有回复的步骤始终使用完整 token 预算。一步不会在模型一起读取的多模态行分组内部结束：它会取下整个分组，可以超过该上限。服务端参数：`--prefill-chunk-size N`。 |
| `TS_SCHED_SOLO_PREFILL_CHUNK` | `8192` | solo（无争用）请求的每步 prefill 上限——以大分块把 prompt 送入融合整图 prefill 路径。受 `TS_SCHED_MAX_BATCHED_TOKENS` 约束。有自己单请求步长的模型（`ISoloPrefillBudgetModel`）——启用流水化 prefill 的 Muse Spark，以及在 `ggml_cuda`、`ggml_vulkan` 和 `cuda` 上以本机 `--layer-split` 分段运行的共享解码运行时（直到有 prompt 被草稿器跟随为止）：8192 token，不超过 2048 的余量并入前一步——在未设置该变量时自行决定步长，且步长可超过 `TS_SCHED_MAX_BATCHED_TOKENS`；设置了该变量则按此处所述生效，并关闭模型自己的步长。只设置 `TS_SCHED_MAX_BATCHED_TOKENS` 不会关闭它。在 M5 级 Mac 上，Qwen4 沿用这里的步长，只是先计算其中一小部分（通常是八分之一），同时从文件读取其余 token 的 n-gram 行；设置该变量则不再有这一步。引擎日志会说明当前生效的是哪条规则。 |
| `TS_SCHED_NUM_BLOCKS` | `256` | 引擎块池物理块数。 |
| `TS_SCHED_BLOCK_SIZE` | 只靠页面复用的家族（Hunyuan Dense、Mistral 3）为 `16`，其余为 `256` | 每块 token 数。只靠整页做跨请求复用的家族按这个粒度复用：块大小为 256 时，短于一块的一轮什么都复用不了。 |
| `TS_SCHED_PREFIX_CACHE` | `1` | 设为 `0` 关闭准入时的全部提示复用：Radix 的页面、终态与检查点。`--no-prefix-cache`（CLI 与服务端）会设置它。 |
| `TS_SCHED_STOP_REPETITION` | `1` | 设为 `0` 时，陷入重复循环的生成会继续跑到 token 上限，而不是以 `repetition` 结束原因停止；重复模板行的思考也不再被闭合。 |
| `TS_SCHED_DECODE_QUANTUM` | `256` | 在偏回退路径中，允许切换序列前的 decode token 数。 |
| `TS_PER_SEQ_FUSED` | `1` | fused 能力模型上的并发（N≥2）序列走 per-request 融合 Forward，每个序列有自己的设备端 K/V holder；设为 `0` 改走逐算子批处理分页路径，其 K/V 位于共享的主机块池（设备内存更少、decode 速率更低、没有保留的 holder）。 |
| `TS_BATCHED_FUSED_DECODE` | `1` | `0` 在 per-seq fused 路径内关闭真正的 token 批量融合 decode（一张图同时 decode 全部 N 个序列）。 |
| `TS_RETAINED_FUSED_CACHE_MAX` | 运行中请求上限，至少 `4` | 对声明支持保留 holder 的模型，为下一轮保留多少个已结束会话的终态：Gemma 4 K/V、Qwen 3.5/3.6/3.8 的 attention K/V 与 GDN 递归状态、Qwen 3.8 Flash Next 的按序列 holder、DeepSeek V4.1 的运行时 slot，以及 GLM-5.2 / GLM-5.3（`glm-dsa`）交出的原生 slot。每个都会占用模型完整的 per-request 续接状态。未设置时跟随 `TS_SCHED_MAX_RUNNING_SEQS`，使每个并行运行的请求都保有自己的终态；`0` 关闭保留。此外最多另留其四分之一数量的、供其他会话开始使用的状态（文档后面的状态）。 |
| `TS_PREFIX_CHECKPOINTS_MAX` | `4` | Radix 树在共享提示前缀结束处（由 chat 层在请求上标记的边界）保留多少个模型完整状态的检查点；每个新会话从其中一个的副本开始。适用于能复制自身状态的模型（GGML 后端上的 Gemma 4；共享解码运行时上的 Qwen 3.5/3.6/3.8 与 Qwen 3.8 Flash Next，只要其 slot 的递归状态可复制，多节点流水线除外）。一个提示在每个声明的边界（系统指令末尾与整个共享前缀末尾）各发布一个检查点，在该前缀与最近某个请求的前缀分叉处再发布一个，因此 4 可覆盖同时预热两种思考模式的主机；`0` 关闭检查点。 |
| `TS_MM_EMBEDDING_CACHE_MB` | 主机内存的 1/64，512-4096 MB | 视觉/音频嵌入缓存的字节预算，缓存以媒体内容（SHA-256）为键；超出后淘汰没有被已准备提示引用的最近最少使用条目。 |
| `TS_KV_INITIAL_TOKENS` | `0` | 缓存创建时、任何请求声明预算之前分配的 K/V token 数；`0` 沿用引擎策略（显式 `MAX_CONTEXT` 时为整个窗口）。在 `--backend cuda`、`ggml_cuda` 与 `ggml_vulkan` 上，共享解码运行时让每个请求都在自己的 slot 里运行，因此取 `0` 时它的主缓存无论 `MAX_CONTEXT` 是多少都从一个新 slot 的大小（`cuda` 上 1,024 个单元，另两个后端 512 个）起步，`MAX_CONTEXT` 只限定窗口上限。缓存仍按需增长。 |
| `TS_KV_GENERATION_RESERVE_MAX` | `0` | 请求预先保留的 K/V（prompt + max_new_tokens）中生成部分的上限；`0` = 不限制。超过上限后缓存按需增长。没有输出上限的请求（请求与 `--max-tokens` 都未设置）无论此值如何，都只预留提示词加 4,096 个生成 token（若此值更小则用此值），并随生成逐步扩大（每次翻倍，至多增加 32,768）；设备放不下这份扩容时，它只扩到本步所需；连这也放不下时，它保留槽位等待；所有运行中的请求都在等待时，最年轻的请求被抢占，重新接纳后重新计算其提示词与已生成的输出。只有提示词加输出在设备上单独运行也放不下的请求才会失败，并给出具体数字。 |
| `TS_KV_HOLDER_POOL_MAX` | `64` | 模型最多可停放多少个已释放的 per-request holder 以待复用；停放期间每个都占用其完整 K/V 分配。 |
| `TS_SPEC` | `0` | `1` 为单序列启用投机解码（`--spec`）。 |
| `TS_SPEC_TYPE` | `auto` | 投机算法：`auto`、`draft-head`、`block` 或 `ngram`（`--spec-type`）。 |
| `TS_SPEC_DRAFT` | `8` | 每个投机步最多起草的 token 数，1-64（`--spec-draft`）；模型偏好的窗口会取代默认值（通常更窄；`ggml_metal` 上以 IQ4_XS 为主的稠密 Qwen 3.5 家族主干在 n-gram 下为 12）。 |
| `TS_SPEC_PMIN` | 按算法 | 草稿置信度门限（`--spec-pmin`）：逐 token 草稿头为 `0.15`，块级草稿器为 `0.35`，n-gram 为 `0`；`0` 表示从不设阈。 |
| `TS_SPEC_DRAFT_MODEL` | 无 | 以独立 GGUF 发布的草稿器路径（`--draft-model`）：Gemma 4 的 `gemma4-assistant`、Qwen 3.8 Flash Next 的共享 MTP 头、DSpark 或 DFlash 草稿器。架构从文件中读取。 |
| `DIFFUSION_STEPS` | `48` | Web UI DiffusionGemma 每个 block 的去噪步数；与自回归调度器的 step 预算无关。 |
| `DIFFUSION_MAX_BATCH` | `2` | diffusion scheduler 中同时活跃的 DiffusionGemma Web UI 请求数上限。 |

宿主可以给引擎挂上一个 `IPrefixCheckpointStore`（`InferenceEngine.PrefixCheckpointStore`，
或 TensorSharp.Chat 中的 `InferenceEngineHost.PrefixCheckpointStore`），让共享前缀检查点
在进程之外保留：执行器在接纳一个共享前缀尚无内存中检查点的请求时读取已保存的检查点，并在
没有请求运行时写出新取得的检查点（逐个缓存地写，期间到达的请求最多等待几毫秒；在此之前就被
前缀缓存淘汰的检查点，只有被其他请求使用过才会写文件）；字节格式由模型家族自己负责（`IBatchedPagedModel.TryExportRetainedCache`
/ `TryImportRetainedCache`，Qwen 3.5/3.6 与 Gemma 4 已实现）并在读入时校验。`PrefixCheckpointFileStore`
（`TensorSharp.Runtime.Scheduling`）是基于文件的实现，每个模型最多保留四个文件；像 Sophon-Realtime v2 这样能进行
[语音通话](voice_calls_zh-cn.md)的模型再多三个：每次通话开头相同的内容（到日期为止）在模型加载后读入，并在那时保存。它让启动后的
第一条消息和第二条一样快。服务端为启动模型挂上它，文件放在二进制旁的 `prefix-cache/<模型文件名>-<哈希>/` 下（可用
`TENSORSHARP_PREFIX_CACHE_DIR` 移走，用 `--no-prefix-cache` 关闭），并在开始接受请求之前预热共享提示；
TensorAgent 为每个模型在应用缓存目录下挂一个。CLI 只在内存中保留检查点。


服务端 CLI 别名：

```bash
--continuous-batching      # 默认，设置 TS_SCHED_DISABLE_BATCHED=0
--no-continuous-batching   # 设置 TS_SCHED_DISABLE_BATCHED=1
--prefill-chunk-size N     # 设置 TS_SCHED_PREFILL_CHUNK
```

请求 KV 状态由 `InferenceEngine` 持有。KV cache 可以用
`--kv-cache-dtype <f32|f16|q8_0|q4_0>`（或 `KV_CACHE_DTYPE` 环境变量）以更低精度存储，
CLI 与服务端均支持。默认按模型自动选择（模型权重低于 F32 时为 `f16`，否则为 `f32`）；
块量化档位（`q8_0`、`q4_0`）在 GGML 后端走其
flash-attention 路径，`q8_0` 在 `--backend cuda` 上也可用，共享解码运行时上的每个模型族（Qwen 3.5/3.6/3.8、
Mistral 3、Hunyuan Dense）都由执行器的 flash 内核直接读取（每步读取的字节约为 `f16` 的一半，槽位、拷贝与扩容也减半），而 `q4_0` 在那里会让模型不走整图前向。
`q4_0`（约为 f32 的 1/7）面向 KV cache 主导内存占用的 128K–256K 超长上下文。

`--backend cuda` 上的默认值仍是 `f16`。`q8_0` 在同样的显存里能容纳约两倍的上下文，但在 RTX PRO 4500
Blackwell（sm_120）上它的内核受计算量而非显存带宽限制：对 Qwen3.8-27B NVFP4，验证步耗时与 `f16`
相同（6.6K-69K token），全新预填充慢 1-5%，提示越长差距越大（6.6K-130K token；issue #376 的复现脚本）。它的困惑度在
Qwen3.5-0.8B 与 Ministral 3 3B 上与 `f16` 相差不超过 0.16%（8K-96K token），在 Q6_K 权重的 Qwen3.8-27B 上不超过
0.3%（8K-16K）。Qwen3.8-27B NVFP4 的提示行用 4 位激活计算，会放大注意力算术的任何改动：在它上面 `q8_0` 让少数长代码
窗口的困惑度大幅变化，有升有降（8 位提示注意力也是如此），并在 18 个检索提示（8K-128K）中有 1 个记错了文档顺序，而
`f16` 全部答对。当长上下文在 `f16` 下放不下时，在 `--backend cuda` 上选用 `q8_0`。

## 后续工作

- 为整批注意力构建一个原生 GGML 图，而不是每个序列一个小图。这会降低大量短序列场景下的 launch / compile 开销。
- 把分页 K/V 池移到设备上：一步的 K/V 用 `ggml_set_rows` 写入，每个序列的历史在注意力图内
  用 `ggml_get_rows` 聚合，取代主机聚合。在那之前，批处理路径仍然保持主机驻留的 cache 与实测上限。
  这是通用 `BatchedPaged` 路径（没有 token 批量融合 decode 的模型）在并发下提升合计吞吐的前提。
- 补齐 Gemma 4 对 MoE 变体、多模态待注入 embedding、块量化 KV cache 的批处理覆盖。
- 根据实际运维需要，决定是否把 DiffusionGemma scheduler 指标接入
  `/api/queue/status` 或单独的 diffusion 端点。
- 将准备好的多模态 embedding 列表从模型级可变状态迁移到 `SequenceState`，使多模态 prompt 准备也能完全并行，而不是提交前串行化。
