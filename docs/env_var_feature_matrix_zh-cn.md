# 环境变量 x 功能矩阵

[English](env_var_feature_matrix.md) | [中文](env_var_feature_matrix_zh-cn.md)

本文是 [`TensorSharp.TestMatrix`](../TensorSharp.TestMatrix/README_zh-cn.md)
使用的运行时开关参考。它只覆盖会真实影响推理正确性、吞吐、内存占用或模型路由
的高影响环境变量。

代码侧的事实来源是
[`TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs`](../TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs)。
默认 sweep 列表配置在
[`TensorSharp.TestMatrix/Defaults/matrix-config.json`](../TensorSharp.TestMatrix/Defaults/matrix-config.json)。

## TestMatrix 如何使用本文

- 每个适用的 `(model, backend, feature)` cell 都会先运行一个**baseline**：
  不强制设置任何 sweep 变量。
- 对每个被选中的环境变量，运行器会为每个列出的值创建一个 case，并只把该变量
  传给 `TensorSharp.Cli` 子进程。
- 每个子进程启动前，会清理继承来的 `TS_*`、`GDN_*`、`QWEN35_*`、
  `FUSED_*`、`KV_CACHE_DTYPE`、`MAX_CONTEXT`、`MAX_TOKENS`、
  `VIDEO_MAX_FRAMES`、`VIDEO_SAMPLE_FPS`，确保矩阵值是权威输入。
- `--env-vars none` 会关闭 sweep case。如果配置文件中的 `default_env_vars`
  为空，且 CLI 没有覆盖它，运行器会使用全部已注册的 `EnvVarMatrix.All` 项——每项仍只作用于它适用的组合。

下表中的“运行时 baseline”表示变量未设置时的行为。“默认 sweep”表示当前默认
配置是否会扫描该变量，而不是所有已注册变量。

DiffusionGemma 当前不属于已注册的 TestMatrix 功能目录：还没有 diffusion prompt
类型，没有 diffusion 专属 env sweep，运行器也不会清理继承来的 `DIFFUSION_*`
变量。要把 diffusion 结果纳入标准矩阵，请先显式配置模型，并新增对应 feature
与 env-var 注册。

## 连续批处理 / 批处理前向

旧的 Nemotron-H 模型（`NemotronModel`）已于 2026-11 删除（Nemotron-H 在所有后端上都运行在共享解码运行时上）；它的开关
`TS_NEMOTRON_MAMBA2_BATCHED_NATIVE`、`TS_NEMOTRON_MAMBA2_NATIVE_PREFILL_MIN_TOKENS`、`TS_MAMBA2_PREFILL_CACHE_MB`、
`TS_NEMOTRON_ATTN_SCORE_BUDGET_MB`、`TS_NEMOTRON_MOE_PREFILL_BATCHED_MIN_TOKENS`、`TS_NEMOTRON_MULTIMODAL_WARMUP`、
`TS_NEMOTRON_MULTIMODAL_WARMUP_TILES` 与 `TS_TP_SNAPSHOT_TRACE` 现在会让服务器或 CLI 在启动时停止，并给出说明变更的消息。
`TS_NEMOTRON_IMAGE_MAX_TILES` 与 `TS_NEMOTRON_AUDIO_MMPROJ` 仍然有效。

旧的 GPT-OSS 模型（`GptOssModel`）已于 2026-11 删除（GPT-OSS 在所有后端上都运行在共享解码运行时上）；它的开关
`TS_GPTOSS_FUSED_DECODE_MAX_CTX`、`TS_GPTOSS_FUSED_ATTN_MAX_SEQ`、`TS_GPTOSS_PREFILL_F16` 与 `TS_GPTOSS_PREFILL_CHUNK`
现在会让服务器或 CLI 在启动时停止，并给出说明变更的消息。GPT-OSS 的提示步遵循 `TS_PREFILL_CHUNK`，其滑动窗口环把一步
限制在 512 行以内。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TS_PER_SEQ_FUSED` | 走按序列执行器的 fused 能力模型（原生执行器上的 GLM-5.2 / GLM-5.3，即 `glm-dsa`）。共享解码运行时上的模型（DeepSeek V4.1、GLM-5.3-Flash、Qwen 3.5 / 3.6 / 3.8、Qwen 3.8 Flash Next、Gemma 4、GPT-OSS、Nemotron-H、Mistral 3、Hunyuan Dense、LFM3、Qwen3-VL、Muse-Glimmer 等）始终在按请求 slot 上运行统一步骤，不读取它 | 并发（N>=2）序列走 per-request 融合 Forward，每个序列有自己的设备端 K/V holder；`0` 改走逐算子批处理分页路径，其 K/V 位于共享的主机块池（设备内存更少、decode 速率更低、没有保留的 holder） | 启用 | 未注册 | 否 |
| `TS_BATCHED_FUSED_DECODE` | 按序列执行器上具备 token 批量融合 decode 的模型（原生执行器上的 GLM-5.2 / GLM-5.3，即 `glm-dsa`）；共享解码运行时的统一步骤始终批量处理各 slot，不读取它 | per-seq fused 路径内的真正 token 批量融合 decode（一张图跑全部 N 个序列）。在 GLM-5.2 上 4 个并发请求可得合计 1.81× decode（已移除的 DeepSeek V4.1 原生引擎在 Q4_K_M 上测得 2.0×；V4.1 现在运行在共享运行时上，不读取它）。批处理会改变 GEMM 形状，2 bit MoE 可能把这点差别放大成不同的专家选择；设为 `0` 可做串行路径 A/B。 | 开启 | 未注册 | 否 |
| `TS_RETAINED_FUSED_CACHE_MAX` | 具有可保留 request-owned fused holder 的模型（Gemma 4；Qwen 3.5/3.6/3.8；Qwen 3.8 Flash Next；DeepSeek V4.1；原生执行器上的 GLM-5.2 / GLM-5.3（`glm-dsa`），每个会话交出一个原生 slot） | 为下一轮的精确前缀续接保留多少个已结束会话的终态（holder、原生 slot）；Qwen holder 同时包含 attention K/V 与匹配的 GatedDeltaNet 递归状态。未设置时跟随 `TS_SCHED_MAX_RUNNING_SEQS`（至少 4），使每个可以并行运行的请求都保有自己的终态；字节数由显存而不是这个数量约束。`0` 关闭保留 | 运行中请求上限（16），至少 `4` | 不适用 | 否 |
| `TS_PREFIX_CHECKPOINTS_MAX` | GGML 后端上的 Gemma 4；共享解码运行时上的 Qwen 3.5/3.6/3.8 与 Qwen 3.8 Flash Next，只要其按请求 slot 在运行且递归状态可复制（多节点流水线除外）。需要开启 `TS_PER_SEQ_FUSED` | 在每个会话共享的提示前缀（系统提示、工具、技能）结束处对模型完整状态做检查点，新会话从其副本继续，只需重新预填自己的消息。取值是同时保留多少个不同共享前缀的检查点（每个占用一份前缀的 K/V，Qwen 还包含递归状态）；`0` 关闭检查点。它是 Radix 前缀缓存保留的公共检查点预算；一个提示在每个边界（系统指令、完整共享前缀）各发布一个检查点，因此 4 可覆盖同时预热两种思考模式的主机 | `4` | 不适用 | 否 |
| `TS_KV_INITIAL_TOKENS` | 通过 `ModelBase.ResolveInitialCacheAllocationLength` 确定缓存大小的模型家族（Qwen 3.5/3.6、Gemma 4、GPT-OSS 等 ModelBase 家族；含 DeepSeek V4.1 与 GLM-5.3-Flash；不含自行确定大小的 GLM-5.2 / GLM-5.3（`glm-dsa`）） | 缓存创建时（加载时的主缓存、每个 per-request holder）在任何请求声明预算之前分配的 K/V token 数；`0` 沿用引擎策略（显式 `MAX_CONTEXT` 时为整个窗口，否则为后端默认值）。在共享解码运行时上（Qwen 3.5/3.6/3.8、Qwen 3.8 Flash Next、Mistral 3、Hunyuan Dense、GPT-OSS）它只决定主缓存的大小：请求自己的 slot 按其预留量创建（提示、生成预算与验证窗口，取 256 单元的整数倍，至少 512 个单元，`--backend cuda` 上至少 1,024 个；在单 GPU 的 `--backend cuda` 上，设备有空间时取预留量所在的容量档，否则取放得下的最大 slot，并一次扩容一个缓存张量），超出后按需增长；在单个 `ggml_metal` 或 `ggml_cuda` 设备上，或在单 GPU 的 `--backend cuda` 上，设备放不下新 slot 时新的并发请求会等待（在 `--backend cuda` 上，独自运行而 slot 放不下的请求会在提示运行前被拒绝）。在 `--backend cuda` 上取 `0` 时，主缓存无论 `MAX_CONTEXT` 是多少都从一个新 slot 的大小（1,024 个单元）起步：每个请求都在自己的 slot 里运行，所以那里的 `MAX_CONTEXT` 只限定窗口上限。缓存仍按需增长。内存受限设备把它设小，因为每个保留的 holder 都按此大小付费，主机副本与设备镜像各一份 | `0` | 不适用 | 否 |
| `TS_KV_GENERATION_RESERVE_MAX` | 全部 | 请求预先保留的 K/V 中生成部分的上限（prompt + max_new_tokens）；回复上限不小于窗口时否则每个请求都会保留整个窗口。超过上限后缓存按需增长。`0` = 不限制。没有输出上限的请求（请求与 `--max-tokens` 都未设置）无论此值如何，都只预留提示词加 4,096 个生成 token（若此值更小则用此值），并随生成逐步扩大（每次翻倍，至多增加 32,768）；设备放不下这份扩容时，它只扩到本步所需；连这也放不下时，它保留槽位等待；所有运行中的请求都在等待时，最年轻的请求被抢占，重新接纳后重新计算其提示词与已生成的输出。只有提示词加输出在设备上单独运行也放不下的请求才会失败，并给出具体数字。 | `0` | 不适用 | 否 |
| `TS_KV_HOLDER_POOL_MAX` | 具有 per-request fused holder 的模型（共享运行时上的 Qwen 3.5/3.6/3.8、Qwen 3.8 Flash Next 与 GPT-OSS，以及 Gemma 4） | 已释放的 holder 最多可停放多少个以待复用而不是释放；每个停放的 holder 都占用其完整 K/V 分配。共享运行时无论取值如何最多停放 4 个 slot；`0` 不停放 | `64` | 不适用 | 否 |
| `TS_SCHED_DISABLE_BATCHED` | 走按序列执行器的模型（共享解码运行时除外：其请求始终在各自的 slot 上运行统一步骤） | `1` 强制走按序列 KV-swap 路径，投机解码也一样（`--no-continuous-batching`） | 关闭 | `0`, `1` | 是 |
| `TS_SCHED_PREFIX_CACHE` | 全部自回归模型 | `0` 关闭准入时的全部提示复用（Radix 前缀缓存：页面、保留的终态与公共检查点在同一个索引里）。`--no-prefix-cache`（CLI 与服务端）会设置它，并同时跳过共享提示的启动预热，以及服务端的检查点文件 | 启用（`1`） | 未注册 | 否 |
| `TS_SCHED_MAX_BATCHED_TOKENS` / `TS_SCHED_MAX_RUNNING_SEQS` / `TS_SCHED_PREFILL_CHUNK` / `TS_SCHED_SOLO_PREFILL_CHUNK` / `TS_SCHED_NUM_BLOCKS` / `TS_SCHED_BLOCK_SIZE` / `TS_SCHED_DECODE_QUANTUM` | 全部 | 调度器预算：每步 token 数、同时运行的序列数、有 decode 在跑时的 prefill 分块（服务端 `--prefill-chunk-size`）、solo prefill 分块、块池块数、每块 token 数（只靠页面做跨请求复用的家族为 16，其余为 256）、decode 时间片。有自己单请求步长的模型——启用流水化 prefill 的 Muse Spark、共享解码运行时流水化的 `--layer-split` 分段：8192——在未设置 `TS_SCHED_SOLO_PREFILL_CHUNK` 时自行决定步长；设置了该变量则按文档生效并关闭模型自己的步长，只设置 `TS_SCHED_MAX_BATCHED_TOKENS` 不会关闭它。见[配置表](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md#配置) | `4096` / `16` / `256` / `8192` / `256` / `16` 或 `256` / `256` | 未注册 | 否 |
| `TS_SCHED_STOP_REPETITION` | 全部 | `0` 时陷入循环的生成会一直跑到 token 上限，而不是以 `repetition` 结束原因停止；重复模板行的思考也不再被闭合 | 启用（`1`） | 未注册 | 否 |

本节的 executor 级开关（`TS_SCHED_DISABLE_BATCHED`、`TS_PER_SEQ_FUSED`、
`TS_BATCHED_FUSED_DECODE`，以及保留 holder、检查点与 `TS_KV_*` 预算）通过 `ExecutionOptions.FromEnvironment()` 统一读取，由 `ExecutionPlanner` 消费
（见 `docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md` 的"执行规划"一节）；
`TS_SCHED_*` 由 `SchedulerConfig.FromEnvironment()` 读取；
MoE 开关由模型或其原生内核读取。

TensorAgent 在每次加载模型之前写入自己的取值（`EngineMemoryPolicy`）：
`TS_KV_INITIAL_TOKENS=2048`、`TS_KV_GENERATION_RESERVE_MAX=1024`、
`TS_KV_HOLDER_POOL_MAX=0`、`TS_RETAINED_FUSED_CACHE_MAX=1`，以及来自目录条目或用户
设置的 `MAX_CONTEXT` / `KV_CACHE_DTYPE`。iOS 应用（`TensorAgent.Maui`）在未设置时还会
默认 `TS_SCHED_SOLO_PREFILL_CHUNK=1024`、`TS_PREFIX_CHECKPOINTS_MAX=1` 与
`GGML_METAL_NO_RESIDENCY=1`。

## KV Cache / 上下文

Qwen 3.5 / 3.6 / 3.8 家族与 Qwen 3.8 Flash Next 的直连 CUDA 引擎以及 NInfer 支持已于 2026-11 移除；`--backend cuda`
现在在共享解码运行时上运行这些模型族。它们的变量随之移除，现在设置会让服务端或 CLI 在启动时报错退出：引擎自己的
变量（运行时仍读取的 `TS_Q4E_HC_Q8` 与 `TS_Q4E_MTP_EXPERTS` 除外）、`TS_MOE_TIER_ADAPT_SWAPS`、
`TS_MOE_TIER_ADAPT_EVERY`、`TS_MOE_TIER_ADAPT_ASYNC`、`TS_MOE_TIER_ADAPT_PROMPT_SWAPS` 与 `TS_NINFER_GGUF_DIR`。完整列表见
`TensorSharp.Runtime/RemovedCliFlags.cs` 中的 `RemovedEnvironmentVariables`。`TS_PLE_EXPLICIT_READ` 也不再被读取：运行时
对文件映射表中 1024 行及以上的 PLE 行 gather 总是显式读取（在原生 I/O 线程组上每行一次 `pread`，线程数由 `TS_PLE_IO_THREADS` 决定）。它不在该列表中，设置它不起任何作用。

旧 Gemma 4 模型已于 2026-11 移除（Gemma 4 在所有后端上运行于共享解码器运行时）；它的开关 `TS_GGML_FUSED_PLE`、
`TS_GEMMA4_TP_FUSED_MOE`、`TS_BATCHED_FUSED_MOE`、`TS_GMTP_PROFILE` 与 `TS_MLX_LOCAL_KV_MATERIALIZE_INTERVAL` 现在会在启动时
让服务端或 CLI 报错退出。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `KV_CACHE_DTYPE` | 除 DeepSeek V4.1 之外的全部：它的缓存在每个后端上都是 F16，`q8_0` / `q4_0` 会在**加载时被拒绝**并给出写明 DeepSeek V4.1 的提示，`f32` 按 F16 运行并打印提示 | KV cache 元素类型 | 自动（随模型对齐：模型权重低于 F32 时为 `f16`，否则为 `f32`） | `f32`, `f16`, `q8_0`（运行时还接受 `q4_0`，不参与 sweep） | 是 |
| `TS_N_CPU_MOE` | MoE 模型 | 前 N 层的路由专家留在系统内存：decode 时在主机上做乘法，prefill 时流式送到加速器上跑一整张图。在 `ggml_metal` 上未设置时，若专家放不下，Qwen 3.8 Flash Next（`qwen4exp`）会按 Metal 工作集与内存自行规划：每层都在主机接缝处调度，并保留按路由画像排序的加速器专家层与显式读取的窗口槽位（见 `TS_MOE_HOT_TIER`） | 关闭（`0`） | `0`, `16`, `all` | 否（已为 GGML GPU 后端与 MoE 家族注册，但不在默认配置的列表中） |
| `TS_CPU_MOE` | MoE 模型 | 卸载所有层的路由专家（等价于 `TS_N_CPU_MOE=all`） | 关闭 | 未注册 | 否 |
| `TS_CPU_MOE_THREADS` | MoE 模型 | 主机端专家 matmul 的工作线程数。可用 CPU（硬件线程数按亲和性掩码与 cgroup CPU 配额收敛后）超过 8 个时，默认取其一半，上限 64：decode 侧的 matmul 只有一个 token 宽，超过几十个线程后每多一个线程只是多一个屏障参与者（在双路 Xeon 上实测 192 线程比 32 线程慢 7 倍）。较小的主机几乎用满全部 CPU。 | 可用数 ≤2 时为 1，≤8 时为可用数−1，否则 min(可用数/2, 64) | - | 否 |
| `TS_HOST_MOE_DEVICE_MIN_BATCH` | 启用卸载的 MoE 模型 | 达到或超过该 batch 大小时，被卸载的层改为在加速器上计算、专家权重流式送入，而不是在主机上算。`0` 恢复纯主机卸载 | `128` | 未注册 | 否 |
| `TS_HOST_MOE_PIN` | 启用卸载的 MoE 模型 | 把被卸载的专家区间页锁定（`cudaHostRegister`），使流式 prefill 走 DMA 而不是经驱动中转（PCIe 5.0 上 9.3 → 55.6 GB/s）。`0` 对所有架构关闭 | 启用 | 未注册 | 否 |
| `TS_HOST_MOE_PIN_MAX_MB` | 启用卸载的 MoE 模型 | 页锁定专家区间的预算 | cgroup / 主机内存上限的 60% | - | 否 |
| `TS_HOST_MOE_DECODE` | 启用卸载的 MoE 模型 | `0` 让单 token 的被卸载层改走 ggml CPU 计算图，而不是 TensorSharp 的 decode 内核（仍用 ggml 自己的 CPU 点积，但线程组每层只唤醒一次；在 M5 Pro 上跑 Qwen3.8-Flash-Next 时每层 0.6 → 0.32 ms）。用于 A/B 对比 | 启用 | 未注册 | 否 |
| `TS_HOST_MOE_SPIN_US` | 启用卸载的 MoE 模型 | 单 token decode 内核的线程组在休眠前自旋等待下一个主机层的时长（微秒）；`0` 表示立即休眠。线程组若在两个主机层之间的 GPU 段期间休眠，下一层的耗时约为两倍（RTX A5000 + Xeon Gold 6342 上的 Qwen4-35B-A3B：连续调用每层 346 us，休眠 500 us 后为 634 us）。Apple 上保持 0：那里 CPU 核与 GPU 共享封装功耗，自旋的线程组会拖慢 GPU 段 | 2000（Apple 上为 0） | 未注册 | 否 |
| `TS_HOST_MOE_TIMING` | 启用卸载的 MoE 模型 | 诊断：`1` 主机侧每次调用的准备与 matmul 时间，以及流式 prefill 的字节数、传输速率与 GPU 时间；`2` 每个权重的拷贝速率，以及流式 prompt 段各部分的时间（两者都会同步，改变所测的东西）；`3` 每个 decode pass（按同一宽度的 32 次统计）及每个 prompt pass 的加速器分段、主机专家与上传时间；`4` 单 token 内核的各阶段与工作线程的唤醒 | 关闭 | 未注册 | 否 |
| `TS_HOST_MOE_EXPERT_FILTER` | 启用卸载的 MoE 模型 | 只流式传输该 batch 实际路由到的专家，并合并成连续区间 | 启用 | 未注册 | 否 |
| `TS_MOE_HOT_TIER` | 专家放不下时在 `ggml_metal` 或单卡 `ggml_cuda` 上运行的 Qwen 3.8 Flash Next（`qwen4exp`） | `0` 保留旧方案（整层把末尾若干层的专家常驻 GPU）。默认：每层的路由专家都在主机接缝处调度，每层保留一块紧凑的加速器专家层：按路由画像排序的高频专家占固定槽位；在统一内存上另有一块按需显式读取填充的窗口槽位，由加速器计算路由，主机只负责 id 重映射和读取未命中的专家（独立显存上，固定槽位以外的路由在主机 decode 内核上计算）。若尚无覆盖该模型的画像：Metal 上本次加载只用窗口槽位（与有画像时相差 3-5%）并记录画像；CUDA 或独立显卡 Vulkan 上本次保留层计划，并记录所有层（包括常驻层）的路由，之后的加载即可分层：条件是画像中路由最多的层达到 20,000 次路由，其余每层平均每个路由专家至少 8 次（至多 20,000 次）；因此计算行数较少的层（如 DeepSeek V4.1 只预填充每次提示最后 140 个位置的 YOCO 层）不按满额门槛要求。在 `ggml_metal` 上，若在与分层相同的内存上限下整层方案仍能让至少 85% 的层常驻（主机接缝更少），则改用整层方案；`1` 仍使用分层 | 启用 | 未注册 | 否 |
| `TS_Q4E_MTP_EXPERTS` | 挂载共享 MTP 头（`--draft-model`）的 Qwen 3.8 Flash Next，GGML 后端和 `--backend cuda` | `q2_0`（在 GGML 后端上也可用 `q4_0`）在加载时用 ggml 的量化器重新量化该头的 512 个路由专家，与 Strata 发布其草稿层的方式相同。共享头的 Q8_0 专家从 2,550 MiB 降到 675 MiB，腾出的空间留给目标模型的专家分层或显存槽位；在 5090 上（已移除的直连 CUDA 引擎），常驻显存的路由从 95.0% 升到 96.8%。只影响草稿：每个 token 都由验证决定，长生成的接受率保持在 85-87%。`q8_0` 或 `file`（默认）保留文件中的专家。 |
| `TS_Q2_0_EXPERTS_INT8` | `--backend cuda` 上的 Q2_0 路由专家（ISTA 的 Qwen 3.8 Flash Next 包），超过 16 行的 prompt ubatch，sm_80 及更新 | `0` 保持 F16 tensor core 内核（权重展开为 F16，F32 累加）。默认：移植自 Strata 的 int8 内核。code 作为 int8 `mma.m16n8k32` 操作数，与每 32 个值舍入为 int8 的激活（F32 scale）相乘；SwiGLU 与 down 乘积的 int8 输入保留在寄存器中；通过驻留表就地读取 GGUF 块。激活的舍入方式与 decode 内核的 q8_1 行（ggml-cuda 的 MMQ）相同：相对以双精度计算的专家块，误差为 9.8e-3，q8_1 内核为 9.7e-3，F16 为 1.9e-4。RTX 5090、已移除的 Qwen 3.8 Flash Next 直连 CUDA 引擎上：1,024 行的 512 专家层 1.64 -> 0.85 ms；4K TTFT 0.70 -> 0.55 s，16K 3.03 -> 2.47 s。为 compute_75 构建的模块（提交的基线）没有 int8 实现，此时运行 F16 内核 | 开启 | - | 否 |
| `TS_DENSE_FAST` | 直连 CUDA 内核（CUDA 图执行器的 decode 乘积）中 Q8_0、Q2_0、Q3_K、Q4_K、Q5_K、Q6_K、IQ4_XS 或 IQ4_NL 格式的 decode 大小稠密投影（1-16 行：decode 步、验证窗口、批量步） | `0` 让它们回到逐行内核（Q3_K/Q6_K/Q8_0 回到共享的 q8_1 内核）。默认：每个权重单元只解码一次（IQ4 查表在寄存器中用 `__byte_perm` 完成），与每个激活行做点积；按形状每个输出行用 1、2 或 4 个 warp；一行的和只取决于形状，所以验证窗口中的一行与它自己的 decode 步逐位一致。不超过 8 行的窗口运行与其宽度相同的内核（自 2026-11-09 起 1-8 每个宽度都有；此前 3 行运行 4 行内核，5-7 行运行 8 行内核：Flash Next 上 5 行的验证窗口 12.4 -> 11.3 ms，`--spec-draft 4` 的长生成 221-231 -> 234-236 tok/s）。RTX 5090，4 行，冷权重：Flash Next 的 2560 -> 10240 IQ4_XS 投影 33.4 -> 11.1 us，Q3_K 32.8 -> 15.4 us，2560 -> 151643 的 Q5_K LM head 298 -> 208 us。自 2026-11-09 起，4 行及以上的窗口把各行的 warp 部分和合并为一次 reduce-scatter，使用同一个 xor butterfly（结果逐位相同）：Flash Next 的 4 行验证窗口 10.02-10.03 -> 9.89-9.94 ms。Flash Next 的数字都是在其已移除的直连 CUDA 引擎上测得 | 开启 | - | 否 |
| `TS_MOE_GATEUP_HALF` | 直接 CUDA 引擎中 decode 大小的专家 gate/up 投影 | `0` 保持每个 gate/up 行一个 warp。默认：每行 16 个 lane、每个 warp 两行（Q2_0 行按 32 值单元）。Qwen3.8 Flash Next 一个 decode 步的十个 Q2_0 专家（在其已移除的直连 CUDA 引擎上）：RTX 5090 上 22.7 -> 4.4 us；4 行窗口的 40 个 slot 44 -> 23 us | 开启 | - | 否 |
| `TS_MOE_ROUTE_TAIL_SKIP` | 带主机专家的 MoE 层：共享运行时上各模型的加速器专家分层（`ggml_metal`、`ggml_cuda`、`cuda`）；解码步与验证窗口（最多 8 行） | Strata 的 route-tail skip（`STRATA_ROUTE_TAIL_SKIP=7`，其默认值）：在 decode 步或验证窗口中，窗口每一行都以该 0 起始排名或更低排名（7：Flash Next 10 个中的第 8 到第 10 个）路由到的缺失专家（没有显存槽位）既不由 CPU 计算也不等待；它的路由不贡献任何值，权重不重新归一化，因此回答成为近似结果。所有专家都驻留、至少 `TS_MOE_TAIL_SKIP_MAX_CACHED` 百分比的专家有槽位、处理 prompt 时（张量执行器的专家主机也一样：只在最多 8 行的步上启用），或对 Nemotron-H 的单投影 ReLU^2 专家（GGML 不为它们保留分层）不启用（在张量执行器上它曾让 Super VL 每个 token 的 22 条路由中有 15 条被略去：NLL 2.210，精确计算为 2.116）。`0` 计算每条路由。在已移除的 Qwen 3.8 Flash Next 直连 CUDA 引擎上（2026-11 之前的 `--backend cuda`），RTX 5090、ISTA `Q2_0`、MTP，开启对比 `0`（同一构建、同一客户端）：长生成 153-188 对 140-175 tok/s，4K 128-176 对 119-144，16K 163-183 对 150-170；4K prompt 之后每个验证窗口交给 CPU 的专家 128-140 个对 185-242 个。 在 GGML 分层上，被跳过的专家也不读入窗口槽位：Flash Next、ISTA `Q2_0`、M5 Pro、DFlash2，交替的关/开测量：每次解码的窗口读取 88-114 -> 33，短对话 22.4-24.6 -> 23.5-25.9 tok/s，长生成均值 42.1 -> 43.4 tok/s。依用户 2026-11-08 的决定默认开启。 | `7` | 未注册 | 否 |
| `TS_MOE_TAIL_SKIP_MAX_CACHED` | 同上 | 至少这个百分比的路由专家拥有显存或分层槽位时关闭 route-tail skip（Strata 的规则：缓存缺失多时跳过才划算）。32 GB RTX 5090 上的 Flash Next ISTA `Q2_0` 驻留 69% | `90` | 未注册 | 否 |
| `TS_Q4E_HC_Q8` | GGML 后端和 `--backend cuda` 上的 Qwen 3.8 Flash Next | `1` 把超连接混合器的 BF16 down/up 矩阵按 Q8_0 读取，加载时转换一次（Strata 的默认读取方式，`STRATA_HC_Q8`）：每个 token 从 1.26 GB 降到 0.67 GB。会改变数值（Strata：相对 BF16 的平均 KL 为 0.0007）。M5 Pro、ISTA Q2_0、普通 decode：22.8/16.3/23.1 提升到 24.1/16.8/24.5 tok/s（code/prose/list），4 个 prompt 中 3 个文本完全相同；Metal 的专家规划会计入这些 Q8_0 副本，因为它们与文件页面同时驻留。RTX 5090、`--backend cuda`（已移除的直连 CUDA 引擎）：94.6/65.6/97.3 提升到 106.0/70.4/109.1 tok/s。已把这些矩阵存为 Q8_0 的文件（Unsloth 的 UD 包）不受影响 | 关闭 | - | 否 |
| `TS_Q4E_CUDA_PACKED_HC_DECODE` | `ggml_cuda` 单 GPU 上的 Qwen4 / Qwen 3.8（`qwen4exp`） | 默认开启；`0` 关闭。加载时把相邻的 Q8_0 超连接 down 与 inject 权重保留在同一个绑定中，解码行用一次矩阵乘读取（沿用原始量化字节；其他步骤形状读取同一绑定的两个切片）。Unsloth 的 UD GGUF 把每对权重存放在一起（UD-Q4_K_M：80 对）；在这些文件上，它是三个默认布局中唯一生效的一个。UD-Q4_K_M、全部专家常驻：RTX 4090（SM89）解码从 134.2-134.8 提升到 138.5-138.6 tok/s，RTX A5000（SM86）从 97.1-98.3 到 98.7；prefill、14.5K prompt、4 个并发请求与 greedy 文本均不变。`0`/`1` 以外的值会警告一次并保持默认 | 开启 | - | 否 |
| `TS_Q4E_CUDA_PACKED_GDN_DECODE` | `ggml_cuda` 单 GPU 上的 Qwen4 / Qwen 3.8（`qwen4exp`） | 默认开启；`0` 关闭。Gated DeltaNet 层相邻的 Q5_K QKV/gate 权重与 Q8_0 beta/alpha 权重各合并为一个绑定（每个解码行两次矩阵乘而非四次）。只有文件按此顺序相邻存放每对权重时才生效：UD GGUF 按字母顺序排列张量，一对也不绑定 | 开启 | - | 否 |
| `TS_Q4E_CUDA_GDN_Q5_MATVEC` | SM120 上 `TS_Q4E_CUDA_PACKED_GDN_DECODE` 的权重对 | 默认开启；`0` 关闭。解码行的两次打包矩阵乘在专用 Q5_K matvec 中共用一次 Q8_1 激活量化（隐含 `TS_Q4E_CUDA_SHARE_GDN_ACTIVATION`）。该内核只服务计算能力 12.0；其他架构上两次矩阵乘照旧执行 | 开启 | - | 否 |
| `TS_Q4E_CUDA_GDN_C1_BATCH` | `ggml_cuda` 单 GPU、专家常驻的 Qwen4 / Qwen 3.8（`qwen4exp`） | 默认关闭；`1` 开启。单个请求的 Gated DeltaNet 解码卷积与扫描各用一次调度完成，与多请求的解码步骤相同（`TS_GDN_DECODE_BATCH`）。UD-Q4_K_M、全部专家常驻：RTX 4090 上解码 +5%（134.2-134.8 到 140.9-142.1 tok/s），与超连接打包同时开启时 RTX A5000 从 97.1-98.3 到 104.7-105.1；但在 4090 上，开启它的 6 次启动中各有 5 次出现 14.5K prompt 的 prefill 慢 13%、4 个并发请求旁的步骤被拒绝分配计算内存（关闭时 6 次中 0 次）（24 GB 显卡，加载权重后约剩 0.75 GB），因此保持手动开启。设置 `TS_GGML_ROW_INVARIANT_DECODE=1` 时，解码行改用 verify 窗口的内核，该选项不起作用 | 关闭 | - | 否 |
| `TS_METAL_MOE` | `ggml_metal` 上的 Qwen 3.8 Flash Next，专家分层（1-8 行的 decode 步或验证窗口） | 默认开启；`0` 让一层加速器分层持有的路由仍用 ggml-metal 的 MUL_MAT_ID。开启时每个 MoE seam 用 TensorSharp 的分组专家内核（移植自 Strata 的 MIT Metal 内核，`TensorSharp.GGML.Native/tsm/`）计算这些路由：每个不同槽位的 gate/up/down 行对窗口里路由到它的所有行只读一次，在 ggml-metal 自己的命令队列上编码。与 MUL_MAT_ID 相差 1e-6（相对），与双精度参考相差 2e-7。M5 Pro、ISTA `Q2_0`：4 行验证窗口 69.9 -> 59.8 ms，文本不变 | 开启 | - | 否 |
| `TS_METAL_MOE_TIMING` | `TS_METAL_MOE` | `1` 每 96 层打印一次分组专家内核每层的 GPU 时间（诊断用） | 关闭 | - | 否 |
| `TS_METAL_SEAM_EVENTS` | `TS_METAL_MOE`（分层的 decode 步或验证窗口） | 默认开启；`0` 让每个分层 seam 提交并等待。开启时一次前向的各段提前排入 ggml-metal 的队列，每个 seam 通过共享事件交接（主机读取路由、计算没有槽位的路由、写入计划并放行 GPU）；logits 逐位一致。M5 Pro、ISTA `Q2_0`，配合 `TS_METAL_KEEPALIVE`：1 行前向 38 -> 33 ms | 开启 | - | 否 |
| `TS_METAL_MOE_GROUPED` | `ggml_metal` 上常驻的 Q5_K 与 Q6_K 路由专家，1-16 行的步（decode 步、验证窗口、批量步、prompt 尾部） | 在配备 M5 级 GPU 的 Mac 上默认开启；`0` 保留 ggml-metal 的 MUL_MAT_ID，`1` 在任何 GPU 上开启。TensorSharp 的内核（`TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal`）用上 ggml-metal 在不超过 512 列的 Q5_K 行上闲置的 lane，并为选中同一专家的两行只解码一次；每个数值与 ggml-metal 逐位相同。只接管实测更快的形状：不超过 512 列的 Q5_K 行总是接管，更宽的从 5 行起，不超过 512 列的 Q6_K 行从 3 行起。M5 Pro、Qwen4-35B-A3B UD-Q4_K_XL：8 行验证步 36.9 -> 33.7 ms，5 行 28.7 -> 26.8 ms，2 行 20.9 -> 20.4 ms，贪心文本不变 | 开启（M5 级） | - | 否 |
| `TS_METAL_MOE_GROUPED_STATS` | `TS_METAL_MOE_GROUPED` | `1` 每 512 个由这些内核接管的专家乘积打印一次按步行数累计的（行，路由）对数与不同专家数，并说明一次某个乘积未被接管的原因（诊断用：每个乘积都会等待设备） | 关闭 | - | 否 |
| `TS_METAL_KEEPALIVE` | `TS_METAL_SEAM_EVENTS` | 默认开启；`0` 关闭。分层前向运行期间，第二个 Metal 队列上的短自旋内核让 GPU 保持清醒，seam 握手约 83 us 而不是约 190 us（M5 Pro） | 开启 | - | 否 |
| `TS_METAL_SEAM_PROFILE` | `TS_METAL_SEAM_EVENTS` | `1` 每 32 次前向按 GPU 时钟打印 ggml 各段与 seam（其内核与等待主机）的时间（诊断用） | 关闭 | - | 否 |
| `TS_MOE_HOT_TIER_GB` | 同上 | 固定（按画像排序）槽位的字节预算，单位 GB | 旧方案会常驻的字节数（48 GiB Mac 上为 14.4 GB） | - | 否 |
| `TS_MOE_WINDOW_SHARE` | 同上，用于 `ggml_metal`，以及为固定槽位以外的专家保留页锁定主机副本的 `ggml_cuda`（Linux 上放不下的专家留在模型文件中；其他系统上每个专家都需要副本） | 分层预算中分给窗口槽位（最近最少使用，随文本路由填充）而不是按 profile 排名的固定槽位的比例，0 到 0.9；在 `ggml_cuda` 上每层至少为两行的路由数，`0` 关闭窗口与页锁定副本。显式设置 `TS_MOE_HOT_TIER_GB` 时保留其自己的划分。ISTA `Q2_0`、48 GB M5 Pro：窗口 0.3 -> 3.1 GB 让 4 行验证一次从 52.8-59.0 降到 49.4-51.0 ms（窗口读取 14-19 次而不是 26-47 次，没有主机路由） | 0.12 | - | 否 |
| `TS_HOST_MOE_IO_CACHE_GB` | 启用卸载的 MoE 模型，Apple；`ggml_cuda` 上带窗口的专家分层 | `ggml_cuda`：固定槽位以外专家的页锁定副本所用内存，由层切分的各 stage 分享（默认：主机或 cgroup 可用内存减去其十二分之一，4 到 8 GiB）。Apple：显式读取专家（并行 `pread`，`F_NOCACHE`）所用的内存：有专家层时 7/8 作为窗口槽位（加速器自行读取并计算所有提示跨度时，除 256 MB 外全部给窗口，见 `TS_METAL_MOE_MM`），其余作为溢出路由的主机缓存；否则作为主机计算层读取的主机缓存。同时让 prefill 用 `pread` 直接读入加速器的暂存内存。模型放得进内存时默认关闭（页缓存即可）；`0` 改回读映射 | 扣除主机保留与所有常驻内容后剩余内存的 3/4 | - | 否 |
| `TS_HOST_MOE_STAGE_PREFETCH` | `ggml_metal` 上启用卸载的 MoE 模型，提示规模的批次 | 默认开启；`0` 在每个卸载层的 MoE 运行时才暂存其专家。开启时，加速器计算当前层期间，在线程上把下一个卸载层的专家整体暂存（分层复制与显式读取）到一个缓冲区，其 MoE 直接绑定；logits 逐位一致。Qwen 3.8 Flash Next、ISTA `Q2_0`、M5 Pro：关键路径上的暂存每 30 层约 600 -> 24 ms，每个 4096 token 的块快 0.5-0.7 s | 开启 | - | 否 |
| `TS_HOST_MOE_TIER_MAX_ROWS` | 带加速器专家分层的 MoE 模型（Qwen 3.8 Flash Next） | 分层仍在其槽位（固定槽位，加上把未命中专家读入窗口槽位）与主机之间拆分计算的最宽跨度；更宽的跨度把整层流式送入暂存区。窗口槽位位于主机可写内存（统一内存）时默认 2048。否则（独立显卡的分层没有窗口，宽跨度的未命中路由在主机上算）为 seam 开始流式传输的宽度减一（默认 127，即 `TS_HOST_MOE_DEVICE_MIN_BATCH` - 1），且不小于 64：既不拆分也不流式的跨度曾把每条路由都放在主机上算（RTX 5090 上 ggml_cuda 的 Flash Next：拆分止于 64 时，76 token 的提示首 token 需 1.1-1.4 s，120 token 需 2.2 s；拆分到 127 时为 0.55-0.77 s；四个并发的 77 token 请求从 5.2-6.1 s 降到约 1-1.7 s）。ISTA `Q2_0`、M5 Pro，冷启动 TTFT：88-473 token 的提示从流式 1.35-1.4 s 降到拆分 0.33-0.76 s；900 / 1770 / 3500 token 从 1.76-2.0 / 2.7 / 5.2 s 降到 1.33-1.55 / 2.55 / 5.1-5.3 s | 2048 / 127 | 未注册 | 否 |
| `TS_HOST_MOE_PROMPT_COLD` | 在独立 `ggml_cuda` 或 `ggml_vulkan` 设备上带加速器专家分层的 MoE 模型（分层方案：路由画像覆盖模型后，之后的加载采用） | 分层层的提示跨度（从 `TS_HOST_MOE_DEVICE_MIN_BATCH` 行起，默认 128）如何处理分层未持有的路由。未设置（默认）：在 `ggml_cuda` 上按层、按提示步在整层流式（该层专家堆叠作为一个图，被路由的专家从页锁定的主机内存经 DMA 拷贝，与未分层主机层的提示流式相同）和提示传送带（每个冷专家用 `pread` 读一次到固定暂存区再拷贝）之间选择。只有当流式的显存规划此刻能与分层并存（跨度因此不会退到主机或更小的批次）、其堆叠能页锁定（`TS_HOST_MOE_PIN`），且其估计（拷贝字节数乘流式的实测速率）低于传送带的估计（冷专家字节数乘传送带的实测速率）时才选流式。速率在 seam 处实测（每条路径的第一次调用不计）；两者都有速率之前，最初的跨度先走传送带，再走流式。stderr 上有一行给出首次按实测速率做出的选择及两个估计。`ggml_vulkan` 保持传送带（它不页锁定主机内存）。`device` 强制传送带；`split` 按实测代价在传送带和主机之间拆分冷专家（只有 `device` 的文本可复现）；`host` 全部在主机上算；`0` / `off` 让跨度离开分层：不建分层部分，整层被路由的专家在放得下时流式（否则其行在主机上算，更宽的跨度分成更小的批次）。启用选择时，加载会在模型开始服务之前页锁定分层层的专家堆叠，只锁定流式在服务分配之后仍放得下的层（加载时的空闲显存减去为步骤图和 KV 缓存增长预留的 3 GiB，即放置规划自身的预留），并以主机锁页预算（`TS_HOST_MOE_PIN_MAX_MB`）为上限；其余层的跨度走传送带，除非某个跨度运行时有空间流式。驱动若需复制只读文件映射中被锁定的页，这会增加加载时间（约 0.5 s/GiB）。Qwen4-35B-A3B UD-Q4_K_M 在模拟 16 GB 的 RTX A5000 上用分层方案、1,885 token 提示，main 281aa0ed2 对比启用选择：prefill 478-534 对 1,238-1,328 tok/s，第一个请求首 token 4.8-5.4 对 2.0-2.1 s，就绪 11-13 对 19-20 s（7.5-8.5 s 内锁定 18.8 GiB）；UD-Q4_K_XL 在 A40 上用 24 GB 分层方案：8.8-9.0 s 锁定 19.9 GiB，就绪由 12-13 s 变为 22-23 s。同一台 A40 上的 DeepSeek V4.1 IQ2_XXS（分层）：19-20 s 锁定 9 层共 27.1 GiB，上限为主机锁页预算（内存上限的 60%），就绪由 42-46 s 变为 52 s；在服务所需分配之外放不下其流式计算的层不会被锁定。`device` 同时关闭锁定 | 未设置（逐跨度选择） | 未注册 | 否 |
| `TS_GGML_CUDA_ROUTED_FFN` | 在 `ggml_cuda` 上带页锁定专家窗口、且专家为 IQ1_M、IQ2_XXS 或 IQ2_XS 的 MoE 模型（sm_80 及更新） | 提示跨度的专家由 TensorSharp 自有的 int8 张量核心内核计算，路由按专家排序，代替 ggml 的 `MUL_MAT_ID`（后者把 IQ1_M 专家逐个反量化）。IQ2_XXS 与 IQ2_XS 对 token 的 int8 舍入与 ggml-cuda 相同；IQ1_M 把 token 拆成两个 int8 部分，比 ggml 更接近精确乘积。`0`：使用 ggml 的乘积 | 开 | 未注册 | 否 |
| `TS_GGML_CUDA_MLA_PREFILL_MMA` | `ggml_cuda` 上的 DeepSeek V4.1（sm_80 及更新） | 提示的稀疏 MLA 注意力（超过 8 行、2,048 个键起）在张量核心上相乘：每个 F32 查询值与 softmax 权重拆成两个半精度数，以 F32 累加。`0`：使用 F32 内核；两者与双精度参考的误差都在 3e-6 以内。每个进程只读取一次 | 开 | 未注册 | 否 |
| `TS_MOE_TIER_PREFETCH` | 带窗口的加速器专家分层的 MoE 模型（`ggml_metal`、`ggml_cuda`） | Strata 的预读：在每个解码/验证接缝处，用下一层的路由器作用于本层的 FFN 输入，预测下一层可能缺失的专家；每行前 N 个在 GPU 计算时于后台读入下一层分层的窗口槽，下一个接缝只等待它路由到的那些。结果精确（槽中是专家的原始字节）。在 `ggml_metal` 上以 256 KiB 的小块读取，排在本步未命中的专家之后，猜错的专家中还没读的部分直接丢弃。在 `ggml_cuda` 上，这些专家经第二条流从页锁定副本复制；只在模型文件中的专家则在后台读入副本，排在步骤正在等待的读取之后；在那里，提示块的下一层也会预读，文件中的专家按热度从高到低读取。M5 Pro、DeepSeek V4.1 Flash 1214 `IQ2_XXS`（48 GB，多数专家在文件中），每次 256 token：取 6 时解码快 13-16%（每组一次，当时尚未改为小块读取），取 16 时比不预读还慢；改为小块后，5、8、9 都不比 6 好。M5 Pro、ISTA `Q2_0`：1-5 行时同步窗口读取减少 45-70%，每次前向的主机时间减少 40-60%；该处前向受 GPU 限制，吞吐量不变。`0` 关闭 | `6` | 未注册 | 否 |
| `TS_METAL_SEAM_N_CB` | `ggml_metal` 上带加速器专家分层的 MoE 模型（Qwen 3.8 Flash Next 的解码/验证前向） | ggml-metal 编码接缝前向每个分段时额外使用的 command buffer 数。分段已提前两段入队，第二个编码线程起不到隐藏作用；而 ggml-metal 在约 120 个节点的分段第 64 个节点处的切分恰好落在 GDN 层的 delta net 与其状态写回之间，GDN cache 融合无法跨越该切分。其他图保持 ggml-metal 自身设置（1）。M5 Pro、ISTA `Q2_0`：单行前向减少 1.9 ms；验证宽度与 4K prompt 不变 | `0` | 未注册 | 否 |
| `TS_METAL_MOE_MM` | `ggml_metal` 上带 Q2_0、IQ2_XXS、IQ2_XS 或 IQ1_M 专家、支持 Metal 4 tensor API 的 MoE 模型（M5 上 Qwen 3.8 Flash Next 与 DeepSeek V4.1 Flash 1214 GSQ-RCO 的 prompt） | prompt 分块的路由专家（流式层）改用 Strata 的分组专家 GEMM，替代三个 `MUL_MAT_ID`：按专家把 (token, 专家) 条目排序成 16 行的 tile，gate + up + SwiGLU 在矩阵单元上一次完成，再做 down，最后按路由顺序对每个 token 加权求和。激活与 SwiGLU 乘积按矩阵单元的输入取 fp16（相对 double 参考 2-3e-4），贪心文本在近似平局处可能不同。其临时缓冲（4096 行分块约 0.8 GB）在每个 prompt pass 结束后释放。M5 Pro、ISTA `Q2_0`：4K 分块的专家耗时 1.66-1.70 -> 1.28-1.30 s；long_prompt_4k TTFT 5.74/5.58 -> 5.18/5.01 s，long_prompt_16k 22.9/22.7 -> 20.9/20.9 s；解码不变。在分层的层上，i-quant 格式从 9 行起、Q2_0 从 128 行起使用它：槽位中没有的专家读入环形槽位（最多 3.3 GB），本层计算时就读取下一层可能用到的专家。`0` 保留 `MUL_MAT_ID` | 开启 | 未注册 | 否 |
| `TS_METAL_MOE_MM_SEAM` | `ggml_metal` 上带 Q2_0 专家、支持 Metal 4 tensor API、提示规模的卸载层走 `TS_METAL_MOE_MM` 的 MoE 模型（M5 上 Qwen 3.8 Flash Next 的 prompt） | 默认开启；`0` 保留往返路径。开启时，专家栈已由暂存预取备好的层在 seam 处直接计算专家：从 span 图中读取路由的 id 与权重和 FFN 输入，并就地写入 MoE 输出。原路径先下载输入，再上传到它自己的流式图，下载输出后再作为 MoE 输出上传：每层激活四次拷贝，4096 行时约 4 ms。同样的内核、同样的字节：结果逐位相同。M5 Pro、ISTA `Q2_0` + DFlash2：一个 4K pass 4.28-4.42 -> 3.79-4.10 s；long_prompt_4k TTFT 5.14/4.86 -> 4.45/4.33 s，long_prompt_16k 19.7/19.6 -> 18.4/17.9 s | 开启 | 未注册 | 否 |
| `TS_DFLASH_METAL_FUSE` | `ggml_metal` 上的 DFlash2 草稿模型 | 草稿模型的分组动态卷积在每个 kernel 中处理所有 tap（一次收集移位行、一次构建卷积核、一次乘积、对各 tap 用 ADD 链求和），不再每个 tap 一条链：乘积与求和顺序相同，草稿结果逐位一致。3 个 tap 时每次草稿少约 44 个 kernel；M5 Pro 上的 Qwen3.8 Flash Next DFlash2：草稿 6.62 -> 6.47 ms。`0` 保留逐 tap 的链 | 开启 | 未注册 | 否 |
| `TS_DFLASH_DRAFT_VOCAB` | 融合的 DFlash / DFlash2 草稿模型（不含 DSpine） | 一个 token id 文件（小端 int32，升序；即 Strata 的 `data/draft_vocab*.bin` 格式），草稿只对其中的 token 打分，而不是整个词表。加载时把目标模型的 LM head 行和 selector 表按子集顺序收集一次，草稿输出的 id 再映射回原 token。目标模型验证每个 token，所以输出仍然精确；但子集之外的 token 永远不会被起草。在 Flash Next（ISTA Q2_0 + DFlash2，48 GiB Mac）上，Strata 默认的 106K 子集把 8 行草稿从 5.0-5.4 ms 降到 3.8 ms。decode 变化：英文长生成 +4.5%，4K 提示 +0.9%，中文长生成 -6.1%（接受率 51% -> 46-49%），代码 -1.9%。Strata 的 40K 英文子集表现不稳定 | 未设置（完整词表） | 未注册 | 否 |
| `TS_DFLASH_RING_BLOCK` | 融合的 DFlash / DFlash2 草稿模型（所有后端） | 把草稿块的 key 和 value 写入草稿模型环形缓存中该块自己的槽位（`position % ring_rows`），注意力只读环形缓存，不再在每一层把整个环形缓存与草稿块拼接。环形缓存在滑动窗口之外留有一个块加一个锚点的余量，块槽位原先只存放任何查询都看不到的位置；已提交位置的注入会覆盖这些行。草稿结果与拼接方式在浮点舍入范围内一致（选出的 token 相同，活跃的环形缓存行逐位一致；`GgmlOpsDFlashRingBlockTest`）。M5 Pro 上的 Qwen3.8 Flash Next DFlash2：草稿 6.47-6.53 -> 5.39-5.43 ms，long_generation 47.5-47.6 -> 48.1-48.3 tok/s。`0` 保留拼接方式 | 开启 | 未注册 | 否 |
| `TS_METAL_DF_TAIL` | `ggml_metal` 上目标模型输出头为 q5_K、选择器码本为 q4_K（rank 256）且 top-16 的 DFlash2 草稿模型（Qwen3.8 Flash Next） | 默认开启；`0` 保留 ggml 的算子。开启时草稿计算图止于最终行与选择器的隐藏投影，其余部分由 TensorSharp 的 kernel（`tsm/kernels/tsm_df_tail.metal`）在一个命令缓冲区内完成：在矩阵单元上对候选行计算输出头（直接读取 ggml 的 q5_K 块，激活为 fp16）、分两遍求每行的 top-16（参照 Strata 的 `df2_topk_part` / `df2_topk_merge`）、并用一个 kernel 计算选择器的整个转移网格。候选与网格与 ggml 路径一致，仅差输出头激活的 fp16 舍入（`TsmDfTailTests`：与基于 ggml 反量化的双精度参考相差 1e-7 以内）。M5 Pro，Flash Next ISTA Q2_0 + DFlash2：输出头 2.47 -> 1.96 ms，top-k 约 0.4 -> 0.14 ms；草稿 5.37-5.42 -> 4.95-4.99 ms，long_generation 48.1-48.3 -> 48.7-49.1 tok/s，输出与接受率一致 | 开启 | 未注册 | 否 |
| `TS_METAL_DF_TAIL_PROF` | `TS_METAL_DF_TAIL` | `1` 每 64 次草稿打印一次草稿尾部的加速器时间；`2` 把各阶段分别放进独立的命令缓冲区运行并分别打印（xprep、输出头、top-k、网格）（诊断用） | 关闭 | - | 否 |
| `TS_PLE_IO_THREADS` | Qwen 3.8 Flash Next，从文件映射表显式读取的 PLE n-gram 行（1024 行及以上的 gather） | PLE 行读取同时进行的读请求数，使用独立线程组（接缝线程组仍按 `TS_HOST_MOE_IO_THREADS`：每次调用都会唤醒整个线程组）。每次读取在 SSD 上约等待 90 us，吞吐由并发读数决定：M5 Pro 上 4K prompt 的 65K 行在 12 个时 506 ms，32 个时 272 ms（64 个时 250 ms）；4K TTFT 减少 0.23 s，16K TTFT 24.2 -> 22.5 s | `32` | - | 否 |
| `TS_METAL_GDN_PROMPT` | `ggml_metal` 上的 Qwen 3.8 Flash Next，提示规模的 span（`TS_METAL_PROMPT_OPS_MIN_ROWS`） | 默认开启；`0` 保留 ggml 的算子。开启时，GDN 层的递推（卷积 + SiLU、q/k L2 归一化、门控、状态扫描、带门控的归一化）在两个图分段之间由移植自 Strata `gdn_prompt.metal` 的 TensorSharp 内核运行，替代 ggml 的转置、拼接、卷积、q/k/v 复制、头重复、gated delta net 和归一化；状态保持 ggml 的布局。仅舍入差异（测试夹具上 6.4e-5）。M5 Pro、ISTA `Q2_0`：一个 4096 token 块的计算 7.6 -> 6.3 s | 开启 | - | 否 |
| `TS_METAL_HC_PROMPT` | `ggml_metal` 上的 Qwen 3.8 Flash Next，提示规模的 span | 默认开启；`0` 保留 ggml 的算子。开启时，每个半层的超连接混合（sigmoid 门、乘积、流均值）和散射（`res + b * 2 sigmoid(inject / hc)`）各由 TensorSharp 内核一遍完成，替代 ggml 在 `[hc * n, T]` 上的算子链。仅舍入差异（测试夹具上 5.3e-5）。M5 Pro：配合 GDN 内核，一个 4096 token 块的计算 6.3 -> 5.2 s | 开启 | - | 否 |
| `TS_METAL_HC_READ` | `ggml_metal` 上支持 Metal 4 tensor API（M5）的 Qwen 3.8 Flash Next，提示规模的 span（`TS_METAL_HC_PROMPT` 开启时） | 默认开启；`0` 保留 ggml 的 norm 与矩阵乘及单独的混合遍。开启时，每个半层的超连接读取由 TensorSharp 内核一遍完成（参照 Strata 的 `gr_norm_h` / `gemm_f16` / `gemm_hc_up`）：各流的 norm 只以 fp16 写一次，down 投影与 inject 权重合成一个 fp16 GEMM，up 投影的收尾直接完成流混合，因此既不写 F32 的 norm 输出，也不写 up 投影的输出。权重（F32、F16、BF16 或 Q8_0）每个分块反量化为 fp16。fp16 操作数：相对 double 参考 3.1e-4 以内；贪心文本在近似平局处可能不同。M5 Pro、ISTA `Q2_0` + DFlash2：4K 分块的稠密部分 3.09-3.40 -> 2.72-3.02 s；long_prompt_4k TTFT 5.42/5.39 -> 4.71/4.71 s，long_prompt_16k 21.4/20.9 -> 19.4/19.4 s；解码不变 | 开启 | - | 否 |
| `TS_METAL_QSA_SELECT` | `ggml_metal` 上的 Qwen 3.8 Flash Next，窗口宽于 QSA 层 top-k 的提示规模 span | 默认开启；`0` 保留 ggml 的算子。开启时，QSA 层的 cell 选择（各头 relu 分数之和加每块的 bias，然后每个 token 选出允许的最佳 `top_k + ratio - 1` 个 cell）由 TensorSharp 内核以逐 token 基数选择完成并直接写出注意力掩码，替代 ggml 把每个 cell 的分数收集到 `[cells, T]`、两次转置、掩码的转换与相加以及对每一行的 top-k。所选 cell 相同，只有截断处并列的 cell 按最小下标优先选取（ggml 的 top-k 按原子操作的顺序选取） | 开启 | - | 否 |
| `TS_METAL_QSA_ATTN` | `ggml_metal` 上的 Qwen 3.8 Flash Next，使用 QSA 选择内核、F16 KV 缓存、窗口达到 `TS_METAL_QSA_ATTN_MIN_CELLS` 的提示规模 span | 默认开启；`0` 保留 ggml 对所选掩码的 flash attention。开启时，QSA 层的注意力只读取每个 token 所选的 cell（选择内核把它们写成升序列表）：每个（token，kv 头）一个线程组，该 kv 头的各查询头作为矩阵乘的行，cell 每次收集 32 个。其开销与窗口宽度无关，ggml 的开销随窗口增长。与 ggml 在相同 cell 上相比仅有舍入差异（测试夹具上 4.7e-5） | 开启 | - | 否 |
| `TS_METAL_QSA_ATTN_MIN_CELLS` | `ggml_metal` 上的 Qwen 3.8 Flash Next | 只读所选 cell 的注意力从多宽的窗口（cell 数）起运行：tensor API 内核默认 8192，simdgroup 内核默认 12288。M5 Pro，一个 4096 token 块的 12 个 QSA 层，相对 ggml 的 flash attention：tensor API 在 4K 窗口 +0.18 s，8K -0.20 s，12K -0.57 s，16K -0.97 s；simdgroup +0.40 / +0.20 / -0.23 / -0.62 s | 8192 / 12288 | - | 否 |
| `TS_METAL_QSA_ATTN_MM` | `ggml_metal` 上的 Qwen 3.8 Flash Next，具备 tensor API 的 Metal 4 设备（M5、M6、A19、A20；`TS_METAL_TENSOR_ENABLE=1` 可在其他 Metal 4 设备上尝试） | 默认开启；`0` 让只读所选 cell 的注意力运行在 simdgroup 内核上。开启时它运行在 Metal 4 tensor API 上（MetalPerformancePrimitives 的 `matmul2d`，采用 ggml tensor flash attention 的结构，所选 cell 的 key 与 value 收集到线程组内存），并编译为独立的库，使没有该 API 的设备或 SDK 不影响其他内核：16K 窗口下 4096 token 块的一层 79 -> 42 ms（M5 Pro） | 开启 | - | 否 |
| `TS_METAL_TENSOR_ENABLE` | TensorSharp 的 Metal tensor API 内核 | `1` 在早于 M5 的 Metal 4 设备上尝试 tensor API 内核（ggml 的规则：从 M5 起才划算） | - | - | 否 |
| `TS_MUSE_GLIMMER_SUFFIX_DRAFT` | Muse-Glimmer 已加载 DFlash，单张 `ggml_cuda` 或 `cuda` 设备上只有一个纯文本请求 | 默认开启。若当前上下文中更早出现过末尾 16 个 token，且当时的后续内容足够填满草稿块，则跳过本步草稿模型计算，交由主模型验证这段内容。兼容贪心与采样，设为 `0` 可关闭。 | - | - | 否 |
| `TS_GROUPED_INT4` | `ggml_metal`（M5、M6、A19、A20）与 `ggml_cuda` 上以 256 为组量化、以 Q4_K 存储的 INT4 权重（Muse-Glimmer 1.5 的 INT4 发布版） | 默认开启：这类权重会为 TensorSharp 自有的乘法重新打包，并把激活取整到 INT8（每个 token 每 256 个值各用自身峰值）。`0` 保留 ggml 的 Q4_K 乘法（用于测量） | - | - | 否 |
| `TS_METAL_STREAM` | 含 TensorSharp 自有节点（INT4 乘法、宽行 top-k、`QuantRound`、`PoolMax1d`）的 `ggml_metal` 图 | 默认开启：ggml 的节点与 TensorSharp 的内核共用命令缓冲。`0` 逐段单独提交（用于测量） | - | - | 否 |
| `TS_METAL_STREAM_STATS` | `TS_METAL_STREAM` | `1` 对每种形状的图每 16 次打印一次主机侧（编码、等待、CPU 时间）与设备侧（忙、闲）的份额；`2` 让每段与每个内核各占一个命令缓冲，并给出每类的设备时间（诊断用：`2` 会改变它测量的时间） | 关闭 | - | 否 |
| `TS_GDN_DECODE_BATCH` | `ggml_cuda` 与 `ggml_metal` 上多个请求同步 decode 的门控 delta-net 层（Qwen 3.5、Qwen4 / Qwen 3.8） | 默认开启：一层的卷积合为一个内核、扫描合为另一个内核，每个请求的窗口与状态就地更新。`0` 逐请求运行 ggml 的算子（用于测量） | 开启 | - | 否 |
| `TS_GGML_METAL_BATCHED_DENSE_DECODE_ATTENTION` | `ggml_metal` 上多个请求的 decode 步（F16 缓存，K 与 V 头宽相同） | 默认开启：每个请求在各自缓存窗口上的注意力每层只用两个内核，逐请求调用 ggml-metal 自己的内核源码，数值逐位不变。`0` 每个请求各跑一次 flash attention（用于测量）。M5 Pro，连同下面两行：16 个请求时 Gemma 4 E4B 每步 38.5 -> 29.3 ms，Qwen4-35B-A3B UD-Q4_K_XL 83.3 -> 60.6 ms（含 `TS_GDN_DECODE_BATCH` 与 `TS_METAL_MOE_GROUPED`）；8 个请求时 Muse Glimmer 1.5 30B 64.4 -> 61.0 ms | 开启 | - | 否 |
| `TS_GGML_METAL_BATCHED_DECODE_KV_STORES` | `ggml_metal` 上多个请求的 decode 步 | 默认开启：每个请求的 K、V 行，以及 Qwen4 / Qwen 3.8 的池化索引键，由一个内核写入各自的缓存。`0` 逐请求写入（用于测量） | 开启 | - | 否 |
| `TS_GGML_METAL_GREEDY_IDS` | `ggml_metal`（macOS）上的贪心请求，全部专家在 GPU 上时 | 默认开启：图以每行的最高候选结束，主机每行只读 68 字节，而不是整个词表的 logits（Qwen4 每行 1 MB）。`0` 读回 logits（用于测量） | 开启 | - | 否 |
| `TS_METAL_GQA_ATTENTION` | `ggml_metal`（M5、M6、A19、A20）上头宽 128、F16 缓存的分组查询注意力：从 4 个 token、1,024 个缓存位置起 | 默认开启：共用一个 K/V 头的查询头由 TensorSharp 的内核一起读取一遍缓存。`0` 保留 ggml-metal 的注意力（用于测量） | - | - | 否 |
| `TS_METAL_PROMPT_OPS_MIN_ROWS` | `ggml_metal` 上的 Qwen 3.8 Flash Next | span 从多少行起运行上述提示内核（默认 64）。更少的行以及验证宽度的 span 使用 ggml 的算子 | 64 | - | 否 |
| `TS_HOST_MOE_STREAM_PREAD` | 启用卸载的 MoE 模型，Apple | `0` 让 prefill 流式传输专家时改回缺页读入映射再拷贝，而不是直接读入 CPU 可见的加速器内存 | 启用 | 未注册 | 否 |
| `TS_HOST_MOE_IO_THREADS` | 同上 | 显式 I/O 线程组的读取线程数（调用之间休眠）。`ggml_metal` 专家分层的窗口槽位由另一组 16 个读取线程读取 | `12` | - | 否 |
| `TS_HOST_MOE_IO_WIRE` | 同上 | `0` 让显式读取的专家缓存保持可换页。macOS 上默认（iOS 不变）：缓存槽位被锁定在内存中（`mlock`），与 Strata 锁定其 arena 的做法相同。专家权重几乎无法压缩（1.2:1），macOS 压缩一个槽位只能腾出很少内存，之后每次命中都要先解压；锁定后 macOS 改为从文件缓存和其他程序可压缩的内存中腾出空间。已移除原生引擎主机通道上的 DeepSeek V4.1 UD-IQ2_XXS、48 GiB Mac 且开着其他应用：不锁定时 21 GB 缓存中有 15-17 GB 在压缩器里，decode 每 token 1,000-1,300 ms；锁定后仅 0.15 GB，453 ms | 启用 | 未注册 | 否 |
| `TENSORSHARP_MOE_PROFILE_DIR` / `TENSORSHARP_MOE_PROFILE` | 专家会到达主机接缝的 MoE 模型 | 路由画像（每层专家被选中的次数，跨运行累加）的存放位置：按模型分文件的目录，或一个显式文件（可来自同一模型的其他量化版本） | `$XDG_CACHE_HOME/tensorsharp/moe-routing` 或 `~/.cache/tensorsharp/moe-routing` | - | 否 |
| `TS_MOE_TIER_STATS` | 同上 | 诊断：`1` 在模型卸载时打印专家槽位的命中、窗口读取（及其中由批量 verify 在后台完成的次数）与溢出次数、主机缓存的计数以及自适应槽位的替换次数 | 关闭 | 未注册 | 否 |
| `TS_MOE_TIER_ADAPT` | 共享运行时上独立显存的专家分层（`ggml_cuda` 与 `cuda` 上的 Qwen 3.8 Flash Next） | 默认开启；`0` 让每层的固定槽位保持路由 profile 决定的位置。开启时每层的固定槽位跟随当前对话（Strata 的自适应专家缓存）：seam 为每个专家维护衰减的路由计数，每 32 次调用把最多两个明显更热的主机端专家换入最冷的槽位，在段与段之间从已预热的映射复制；只换入源页面全部驻留内存的专家（页缓存已丢弃的页面会在 seam 的关键路径上从磁盘读取），在独立显卡的 `ggml_vulkan` 上，交换的复制经锁页内存由设备的复制引擎完成（ggml-vulkan 自身对 ReBAR 映射显存的写入在 A40 虚拟机上每个 9.1 MB 的 DeepSeek V4.1 专家需 25-40 ms，排队复制 1.5 ms：decode 4.35 -> 5.75 tok/s，与关闭自适应相同）。已移除的 Qwen 3.8 Flash Next 直连 CUDA 引擎有自己的交换轮次（由随之移除的 `TS_MOE_TIER_ADAPT_EVERY`、`_SWAPS`、`_ASYNC` 与 `_PROMPT_SWAPS` 调节）；在它上面，RTX 5090、UD-Q2_K_XL、固定 profile：普通 decode 56-62 对 47-53 tok/s；ISTA `Q2_0` 加 MTP：每个 4 行验证窗口交给 CPU 的专家从 229 降到 123，长生成从 115-125 升到 132-167 tok/s。路由的数值取决于它的位置，因此贪心文本取决于之前生成的内容；需要可复现输出时设为 `0`。统一内存上的分层本来就按需填充窗口槽位 | 开启 | 未注册 | 否 |
| `TS_HOST_MOE_OVERLAP` | 带分层主机 seam 的 MoE 模型 | `0` 在主机算完冷路由之后才运行 seam 中加速器分层的路由。默认：先异步启动热路由的图片段，主机同时计算冷路由；结果逐位一致（RTX 5090：52 对 50 tok/s） | 启用 | 未注册 | 否 |
| `TS_HOST_WARM_WAIT` | Qwen 3.8 Flash Next 加载 | `1` 在首个请求之前等待后台对 PLE 表和主机端专家（按路由频率从高到低，限于 RAM 余量）的预热完成，而不是边读边服务 | 关闭 | 未注册 | 否 |
| `MAX_CONTEXT` | 长文本 / 上传文本 | 硬上下文上限。设置了就是硬性要求：缓存放得下就照办，放不下就带着数字拒绝。不设置时，GGUF 宣称的长度只是上限，加载器会按设备真正装得下的量来定——GLM-5.2 宣称 1M token，那是约 93 GiB 的 KV。命令行写法是 `--max-context N`（CLI 与服务端），同时给出时以参数为准 | 模型默认值（是上限而非承诺） | `4096`, `8192`, `16384` | 是 |

## Prefill / Decode 调优

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TS_PREFILL_CHUNK` | 在 GPT OSS、Qwen 3.5 / 3.6 family 长上下文功能上 sweep；运行时 Gemma 4、Nemotron-H 以及所有共享解码运行时家族（Mistral 3、Hunyuan Dense、GPT OSS，其滑动窗口环把一步限制在 512 行以内）也会读取 | 分块 prefill 大小 | 架构默认值 | `256`, `512`, `1024` | 是 |
| `TS_PIPELINED_PROMPT` | 在 `ggml_cuda`、`ggml_vulkan` 和 `cuda` 上以本机 `--layer-split` 分段运行的共享解码运行时家族（无 `--tp`、无主机专家、无 LoRA、无跟随 prompt 的草稿层或 DFlash 环、无多媒体） | `0` 让长 prompt 的各分块逐段依次运行。默认：分块流水化，第 s 段处理第 k - s 块的同时第 s + 1 段处理第 k - s - 1 块，适用于引擎的单请求 prompt 步和 refill；结果与同样的分块依次运行逐位一致 | 启用 | 未注册 | 否 |
| `TS_PIPELINED_CHUNK` | 同上 | 流水化 prompt 每个分块的行数；一步至少有两个分块才会流水化，单请求 prompt 能流水化的模型会请求 8,192 token 的步长（除非设置了 `TS_SCHED_SOLO_PREFILL_CHUNK`）。在 `ggml_cuda` 上，两块 RTX 2000 Ada 测过的每个模型中 256 都是 128-1,024 里最快的；直接 CUDA 在未设置时以它自己的单请求 prompt 步（最多 2,048 行）为分块，因为它对几百行的乘法与 2,048 行的耗时相近 | `256`；直接 CUDA：其 prompt 步 | 未注册 | 否 |
| `TS_GGML_ASYNC_COMPUTE` | GGML 后端 | 异步 compute 提交 | `ggml_metal` 上启用（`0` 关闭），其他 GGML 后端关闭 | `0`, `1` | 是 |

## 多模态

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `VIDEO_SAMPLE_FPS` | 视频功能 | 按时间抽帧的每秒帧数 | `1` | `1`, `2` | 是 |
| `VIDEO_MAX_FRAMES` | 视频功能 | 抽取视频帧上限 | 不限制 | `8`, `16` | 是 |
| `TS_NEMOTRON_IMAGE_MAX_TILES` | Nemotron-H 图像功能 | 最大图像 tile 数 | 架构默认值 | `4`, `8`, `12` | 是 |

## MLX 专属

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TS_MLX_HALF_MATMUL_MIN_ROWS` | MLX affine 量化 matmul | scales 为 F16 的 matmul 从多少行起使用 F16 激活；`0` 使所有 matmul 保持 F32 | `1`（全部） | `0`, `1`, `32` | 否 |
| `TS_MLX_Q6K_MATVEC_MAX_ROWS` | MLX 上的精确 Q6_K matmul | 行数不超过该值时，Q6_K 以矩阵-向量乘运行（移植自 ggml-metal 的 `kernel_mul_mv_q6_K_f32`）；更多行且不超过 `TS_MLX_IQ_FEWROW_MAX_ROWS` 时走少行核函数，再多则把 Q6_K 反量化为 F16（每片不超过 256 MB）并用 MLX 的 GEMM 相乘 | `4` | 整数 >= 0 | 否 |
| `TS_MLX_IQ4XS_MATVEC_MAX_ROWS` | MLX 上的 IQ4_XS matmul | 行数不超过该值时，IQ4_XS 以矩阵-向量乘运行（移植自 ggml-metal 的 `kernel_mul_mv_iq4_xs_f32`）；更多行且不超过 `TS_MLX_IQ_FEWROW_MAX_ROWS` 时走少行核函数，再多则把 IQ4_XS 反量化为 F16（每片不超过 256 MB）并用 MLX 的 GEMM 相乘 | `4` | 整数 >= 0 | 否 |
| `TS_MLX_IQ_FEWROW_MAX_ROWS` | MLX 上原始 i-quant / K-quant 的 matmul（IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ1_S、IQ1_M、IQ4_XS、Q2_K、Q3_K、Q6_K） | 少行核函数接受的最大行数（从 2 行起），用于推测解码的验证窗口和较短的提示词或提示词分块。8 行以内（以及没有张量 API 时的所有行数）：ggml-metal 的少行 MMA 布局，threadgroup 内各 simdgroup 切分 K，每个 lane 把自己的权重只解码一次、直接放进 simdgroup 矩阵寄存器（F32）；Qwen3.8-27B-UD-IQ3_XXS 在 M5 Pro 上 8 行前向 128 -> 79 ms（ggml_metal 87）。9 行起（`TS_MLX_FEWROW_TENSOR` 生效时）同样切分 K，乘法改在张量 API 上做（F16 操作数，F32 求和）：16 行 151 -> 82 ms（ggml_metal 153），32 行 599 -> 104（291），512 行 1377 -> 1205（1289）。`0` 让这些行数改走旧的 simdgroup 与逐输出核函数 | 有张量 API 时 `1024`，否则 `31` | 整数 >= 0 | 否 |
| `TS_MLX_FEWROW_TENSOR` | 上面的少行 matmul 在 9 行起、支持 Metal 4 张量 API 的 Apple GPU 上（M5 及以后；MLX 0.32+） | 改在 GPU 核心的矩阵单元上运行：8 行以上 F32 simdgroup 乘法与反量化 GEMM 每次调用都要复制一份 F16 权重，这两者都用不到矩阵单元。每个 simdgroup 把 32 个权重行的一个 64 值块解码进自己的 tile，再与 16、32 或 64 行输入相乘。启动后构建并运行一次核函数来判定；没有该 API 的设备或 SDK 继续使用 simdgroup 核函数（以及 31/32 行的默认值）。`0` 在所有设备上都不用它 | 启用（`1`） | `0`、`1` | 否 |
| `TS_MLX_GDN_ROWS_FUSED` | MLX 上 Qwen 3.5-3.8 的 GatedDeltaNet，在前向需要每一行的递归状态时（推测验证窗口） | 用一个 kernel 跑完整个窗口的递归，并边算边写出每一行的状态，而不是每行调用一次递归；部分接受的验证会回滚到这些逐行状态。`0` 恢复为每行一次调用 | 启用（`1`） | `0`、`1` | 否 |
| `TS_MLX_IQ_DEQUANT_GEMM_MIN_ROWS` | 同上原始类型（Q6_K 与 IQ4_XS 用各自的开关） | 从该行数起把权重反量化为 F16（分片）并用 MLX 的 GEMM 相乘，而非少行核函数：Qwen3.8-27B-UD-IQ3_XXS 2.3K token 预填充 74 s -> 6 s；2048 行时比张量 API 少行核函数快 5%，1024 行时持平。`0` 保留 simdgroup 核函数 | `TS_MLX_IQ_FEWROW_MAX_ROWS` 加一（有张量 API 时 `1025`，否则 `32`） | 整数 >= 0 | 否 |
| `TS_MLX_AFFINE_FEWROW_MAX_ROWS` | MLX 仿射权重（Q4_K、Q8_0、Q4_0/Q4_1 以及 MLX 原生 4 位和 8 位文件，F16 缩放） | 这类 matmul 走上面少行核函数的最大行数（从 2 行起）：按所在组的缩放与偏置解码打包的值，而不是用 MLX 的 `quantized_matmul`（在 M5 Pro 上行数很少时它只有约 120 GB/s）。Qwen3.8-27B 的 DFlash2 草稿器（Q4_K）：每次起草 17.6 -> 13.4 ms，长生成 27-28 -> 29-32 tok/s；Gemma 4 E2B Q8_0：8 行 28 -> 22 ms，128 行 87 -> 68（256 行起 MLX 更快）。`0` 让所有行数都交给 MLX | 有张量 API 时 `128`，否则 `8` | 整数 >= 0 | 否 |

## 矩阵外的纯 C# CPU 后端变量

这些用于调节 `--backend cpu` 背后的常驻工作线程池、量化权重处理与托管 SIMD 内核。它们是真实的
运行时开关，但没有注册进 `EnvVarMatrix.All`，默认的 TestMatrix 配置也不会扫它们。取 `0` 的开关会在
同一个二进制里恢复旧的代码路径，用于 A/B；正确输出不依赖其中任何一个。下文引用的实测数据如无特别说明，
均来自一台 i7-11800H（8 核 16 线程、AVX-512、32 GB）。

**运行哪套指令集。** 这个后端的所有手写内核都从同一个判定（`TensorSharp.Cpu.CpuIsa`）取得指令集，
因此同一台主机不会出现某类内核用 AVX-512、另一类用 AVX2 的情况：CPU 具备 AVX-512 F/BW/DQ 且运行时对
`Vector512` 做了硬件加速时用 AVX-512（在某些 512 位向量更慢的处理器上，以及 `DOTNET_EnableAVX512=0` 时，
JIT 不启用它），否则用 AVX2+FMA；没有 AVX2 时用可移植的 Vector128 / 标量代码（包括 ARM64，量化 matmul
在那里仍走逐行路径）。

**测试 AVX2 路径。** `TS_CPU_DISABLE_AVX512=1` 让手写的 AVX-512 内核在 AVX-512 主机上以其 AVX2 形式运行。
它不会收窄 .NET 运行时本身（`TensorPrimitives`、普通拷贝、`Vector512.IsHardwareAccelerated`）。要模拟只有
AVX2 的主机，请用 `DOTNET_EnableAVX512=0` 启动进程；.NET 10 会忽略旧的 `DOTNET_EnableAVX512F=0`。
`DOTNET_EnableAVX2=0`（或 `DOTNET_EnableHWIntrinsic=0`）只留下可移植档；在那里，比较 GEMM 内核的单元测试
会报告为跳过，而不是在没有可比对象的情况下算作通过。AVX2 内核只在 AVX-512 机器上以这种方式跑过，
没有在只有 AVX2 的硬件上跑过。

**仍然是原生的部分。** 使用 `--backend cpu` 时，模型计算不加载任何原生库（没有 GgmlOps，也没有 CUDA）。
模型计算之外：桌面平台上图像文件的读写经由 Magick.NET（一个原生 ImageMagick 构建）；服务端启动时会探测
GGML 与 CUDA 后端，以列出这台机器能运行什么，与 `--backend` 无关。这两点都早于这些内核。

| 环境变量 | 适用范围 | 功能影响 | 运行时默认 | 扫描取值 | 默认是否扫描 |
|---|---|---|---|---|---|
| `TS_CPU_THREADS` | `cpu` 后端（100% 纯 C#） | 常驻工作线程池的宽度。这个池运行托管 matmul；Core 的 CPU 内核（`CpuStorage` 张量上的 F32 SGEMM、逐元素、norm、softmax、RoPE，经由 `TensorSharp.Models` 在模块加载时装上的 `CpuParallel` 钩子）；DiffusionGemma 与 Qwen-Image-2.1 的 Transformer 内核；以及 Qwen-Image 的文本编码器与视觉塔。Qwen-Image 的 VAE 另有一个更宽的专用池（`TS_CPU_GEMM_THREADS`）。8 个以上 CPU 时默认取可用数的**一半**，刻意不是全部。这个宽度是在线程池只运行量化 matmul、CPU 路径其余部分仍使用 ThreadPool 时调出来的：池内线程在两次任务之间自旋，占满每个核心会把那部分工作饿死。在 122 个 CPU 的配额上实测，每格为两次交替运行（prefill / decode tok/s）：关闭池 21.7,21.0 / 2.0,2.4；32 线程 24.9,24.1 / 4.9,5.0；48 线程 25.6,28.5 / 5.4,6.0；61 线程 24.2,24.9 / 6.3,5.9；122 线程 13.5 / 4.8。122 线程时只有 prefill 回退，解码仍优于关闭池的基线。在所有工作都上池之后重新测量，8 核 16 线程的 i7-11800H 上 16 线程对比默认的 8 线程，各跑两次：Qwen-Image-2.1 256x256、2 步 15.7 / 16.5 s 对 16.9 / 17.1 s（Transformer 步更快，9.2-9.9 s 对 11.0-11.1 s；文本与视觉编码阶段（含加载文本编码器）更慢，3.4-3.6 s 对 3.1 s；单看文本编码器前向（`QwenImageStagesBench`，37 token 的提示），首次调用 1.65-2.26 s 对 1.24-1.26 s，之后 0.72-1.42 s 对 0.68-0.72 s，输出完全相同）；DiffusionGemma 对新提示的 Jev 读取平均 1.80 s 对 1.54-1.62 s；对已缓存提示的读取 209-223 ms 对 218-231 ms。没有明显收益，因此默认值不变 | 8 核及以下取全部核心，否则 max(8, 可用数/2) | 未注册 | 否 |
| `TS_CPU_DECODE_THREADS` | `cpu` 后端 | 同一个线程池在解码规模步上的宽度（权重乘积最多读 4 行激活的步：一条序列的一个 token，或一步里几条序列的 token）；托管图执行器在每一步的第一个权重乘积处选定它。超出这个宽度的工作线程挂起，直到较宽的步到来，这样进程里的其他线程（服务器的请求、流式输出与调度线程）能找到空闲核心，而不必在任务进行中抢走某个池内线程的核心：一个解码步是几百个几十微秒的任务，每个任务都要等它的最后一个块。结果与宽度无关：多数内核仍按线程池的完整大小切分任务，而列块随宽度变化的 ARM64 矩阵乘在任何列块里都以同样的方式计算每一列。M5 Pro（6 + 12 核）上 LFM3-1.7B Q4_K_M，该轮最终构建、随附的宿主配置，交替实测（3 轮；18 线程为 2 轮，其第三轮与其他负载同时运行）：引擎解码 18 线程 129.1 tok/s 对 16 线程 142.1；单路服务 103.9 对 124.9 tok/s。大于线程池宽度的值按线程池宽度处理；`TS_CPU_POOL=0`（没有线程池）时不起作用 | 有性能核与能效核的 Mac（`hw.perflevel0` / `hw.perflevel1`）上取全部核心减二，且不少于性能核数；其他平台、以及只设置 `TS_CPU_THREADS` 时取线程池宽度 | 未注册 | 否 |
| `TS_CPU_POOL` | `cpu` 后端 | `0` 回退到 ThreadPool 的 `Parallel.For`，用于负担不起专用自旋线程的主机，也便于在同一个二进制里做 A/B。它覆盖所有经 `CpuWorkers`、量化 matmul 的 `RunParallelBlocks` 或 Core 的 `CpuParallel` 钩子（跳过其绑定）分派并行任务的托管内核：量化 GEMM 与浮点面板 GEMM、Core 的 CPU 内核、DiffusionGemma 与 Qwen-Image-2.1 的 Transformer 内核，以及 Qwen-Image 的 VAE、文本编码器与视觉塔背后的 packed GEMM（VAE 的宽线程池变为宽度上限为 `TS_CPU_GEMM_THREADS` 的 `Parallel.For`）。这些内核的结果与任务切分无关，因此两种方式输出相同。仍在线程池上的：Direct 视频网络的行循环（`DirectOps`、MiniMax-H3 自己的循环） | 启用 | 未注册 | 否 |
| `TS_CPU_SPIN` | `cpu` 后端 | 池内线程挂起前的自旋次数。在这个宽度下挂起才是最贵的部分（唤醒 N 个线程的开销超过它们要分到的那约 60 微秒工作量），因此默认自旋次数足够多，使稳态下根本不会挂起：同一个模型在 256 时实测 0.1 tok/s，在 4096 时是 7.0 | `4096` | 未注册 | 否 |
| `TS_CPU_TASK_BYTES` / `TS_CPU_TASKS_PER_WORKER` | `cpu` 后端 | 单次托管 matmul 的切分方式：每个工作项对应多少字节权重，以及每个线程最多分到几个工作项。是按**工作量**而不是线程数来定的——旧的按线程数缩放的规则在 122 线程时会为一次 matmul 造出 1024 个极小任务，并且超过 8 线程后就不再有加速 | `131072` / `4` | 未注册 | 否 |
| `TS_CPU_QGEMM_MIN_ROWS` | `cpu` 上的量化 matmul（诊断） | 行数更少的调用与批任务改走逐行路径。不设置时任何行数都走 GEMM，这使某一行的结果与同一次调用里有多少行无关（decode、投机验证、连续批处理与 MoE 批得到相同的比特）；大于 1 的值会放弃这一点 | 未设置（1） | 未注册 | 否 |
| `TS_CPU_QGEMM_TASK_MACS` / `TS_CPU_QGEMM_L2_BYTES` | `cpu` 上的量化 matmul（调优） | 每个并行任务的最少乘加次数（单核约 50 微秒），以及一个行块最多容纳的激活字节数；每解码一对列就要重读一次这个行块，所以它必须留在 L2 里 | `1048576` / `524288` | 未注册 | 否 |
| `TS_CPU_QGEMM_VERIFY` | `cpu` 上的量化 matmul（诊断） | `1` 让每次 GEMM 再经逐行路径算一遍，并把迄今最大的相对差打印到 stderr，用真实模型的权重与激活检查内核。很慢 | 关闭 | 未注册 | 否 |
| `TS_CPU_SGEMM_KERNEL` | `cpu` 上的 F32 matmul（`Ops.Addmm` / `AddmmBatch`、Direct 视频网络的 GEMM） | 固定微内核：`avx512`、`avx2wide`（利用 32 个 EVEX 寄存器的 8x24，仅限 AVX-512 硬件）、`avx2` 或 `portable`。不受支持的选择回落到默认值 | 支持的最宽内核 | 未注册 | 否 |
| `TS_CPU_SGEMM_KC` / `TS_CPU_SGEMM_MC` / `TS_CPU_SGEMM_NC` | `cpu` 上的 F32 matmul（调优） | 缓存分块覆盖；MC 与 NC 向上取整到寄存器分块 | 256 / 144 / 1024（AVX-512、AVX2） | 未注册 | 否 |
| `TS_CPU_SGEMM_DOT_MAXN` | `cpu` 上的 F32 matmul | 走窄 dot 路径的最大 N（N 很小，且 A 的行与 B 的列沿 K 连续）；`0` 关闭该路径 | 64（AVX-512、AVX2），40（`avx2wide`） | 未注册 | 否 |
| `TS_CPU_DISABLE_AVX512` | 纯 C# CPU 路径里所有手写的 AVX-512 内核（量化 GEMM 及其量化器、逐行 Q4_0 / Q8_0 点积、SGEMM、逐元素、DiffusionGemma 注意力、Qwen-Image DiT / VAE / 文本编码器 / 视觉内核） | `1` 让它们以 AVX2 形式运行，从而能在 AVX-512 主机上测试 AVX2 路径（见上文"运行哪套指令集"与"测试 AVX2 路径"）。它们都经由同一个判定读取这个开关，不会有的保留 AVX-512 而有的放弃 | 关闭 | 未注册 | 否 |

## 矩阵外的 DiffusionGemma 变量

这些变量是真实运行时开关，但目前未注册到 `EnvVarMatrix.All`，也不在默认
TestMatrix 配置中 sweep。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `DIFFUSION_STEPS` | DiffusionGemma Web UI | 服务端路径每个 block 的去噪步数 | `48` | 未注册 | 否 |
| `DIFFUSION_MAX_BATCH` | DiffusionGemma Web UI | `DiffusionBatchScheduler` 的最大活跃请求数 | `2` | 未注册 | 否 |

## 矩阵外的 Qwen-Image-2.1 开关

这些变量调节 CLI 与服务端上的 Qwen-Image-2.1 生成与编辑。矩阵功能目录没有图像生成功能，因此它们都没有
注册进 `EnvVarMatrix.All`。在纯 C# 的 `cpu` 后端上，未指定尺寸的请求使用 1 百万像素的自动面积（1024x1024，
编辑时沿用第一张参考图的宽高比），而不是原生的 2048x2048；`ggml_cpu` 与 GPU 后端保持 2048x2048。实测数据与其余诊断开关见 [Qwen-Image-2.1 卡片](models/qwenimage21_zh-cn.md)。

Qwen-Image-2.1 已于 2026-11 迁移到共享的扩散运行时，它所取代的两个 Transformer（原生整图前向与纯 C#
Transformer）的开关随之移除。设置其中任何一个，服务端或 CLI 都会在启动时报错退出，并提示
`<NAME> was removed: <advice> Unset it.`（见 `TensorSharp.Runtime/RemovedCliFlags.cs` 中的
`RemovedEnvironmentVariables`）：

- `TS_QWEN21_FLASH`、`TS_QWEN21_PAD_MASK`、`TS_QWEN21_CUDNN_ATTENTION`、`TS_QWEN21_CUBLAS_MATMUL`、
  `TS_QWEN21_CUBLAS_MIN_ROWS`、`TS_QWEN21_GRAPH_REUSE`、`TS_QWEN21_GRAPH_TRACE`：Transformer 以运行时的计算图
  程序运行，这些程序按后端选择内核（在 `ggml_cuda` 上与已移除的原生计算图相同：256 行起走 cuBLAS，注意力走
  cuDNN），并保留编译好的执行计划。
- `TS_QWEN21_PREFIX_CACHE`：前缀 KV 缓存始终开启；超过设备空闲内存一半的缓存会被自动拒绝，该请求每一步都
  重新计算前缀。
- `TS_QWEN21_PREFIX_CACHE_TYPE`：缓存保存注意力实际读取的类型（Metal 与 CUDA 上为 F16，其他为 F32），因此
  缓存步与不缓存时相同；8 位存储（`q8_0`、`q8_0_v`）已移除。
- `TS_QWEN21_PREFIX_CACHE_MAX_MIB`：没有替代（"最多使用空闲内存一半"的规则仍然有效）。
- `TS_QWEN21_CPU_MATMUL`、`TS_QWEN21_CPU_GATHER_V`、`TS_QWEN21_CPU_DEPTH`、`TS_QWEN21_CPU_MLP_ROWS`、
  `TS_QWEN21_CPU_ROUND_ACTIVATIONS`、`TS_QWEN21_CPU_GELU_FP16`、`TS_QWEN21_CPU_PROFILE`：`cpu` 后端在托管张量
  执行器上运行 Transformer 的计算图程序；这些开关调节的纯 C# Transformer 已移除。
- `TS_QWEN21_MEMORY`：运行会记录每个阶段的秒数与驻留计划（`[diffusion]` 日志行）；按阶段的进程内存报告没有
  替代。

为 Qwen-Image-2.1 的伴随组件（VAE、Qwen3-VL-8B 文本编码器及其视觉编码器）选择执行路径、或对它们做跟踪与计时的
开关也已移除。每个组件保留原来的默认路径；设置其中任何一个，服务端或 CLI 同样会在启动时报错退出：

- `TS_QWEN_VAE_GPU`、`TS_QWEN_VAE_FUSED`、`TS_QWEN21_VAE_FUSED`、`TS_QWEN21_VAE_ATTN`：VAE 在 `ggml_cuda` 与
  `ggml_metal` 上运行整 VAE 计算图，在 `ggml_cpu` 与 `ggml_vulkan` 上在设备上逐卷积运行（Vulkan 从不使用整图），
  在 `cpu` 上以托管代码（packed GEMM）运行。在 GGML 后端上，它的注意力总是走设备内核；只有设备调用失败时才
  改用托管实现。
- `TS_QWEN_VAE_CONV_TILE_BYTES`：设备卷积的 im2col 估计超过固定的 1 GiB 时，按水平条带拆分。
- `TS_QWEN_VAE_FUSED_IM2COL_BUDGET`：整 VAE 计算图在临时缓冲不超过固定的 2 GiB 时把卷积展开为 im2col，超过时
  改用直接卷积。
- `TS_QWEN_TE_FUSED`：文本编码器在所有 GGML 后端上把整个主干作为一张计算图运行（只有这张图无法构建时才逐算子
  运行），在 `cpu` 上逐算子运行。
- `TS_QWEN_TE_CPU_MATMUL`：在 `cpu` 上，文本编码器的投影把激活量化到 8 位，并在多行整数 GEMM 上计算（i7-11800H
  上 37 token 的默认提示用时 0.76-0.88 s，`f32` 选择的 packed F32 GEMM 为 1.8-1.9 s，`ggml_cpu` 约 1.4 s）；
  F32 GEMM 已移除。
- `TS_QWEN21_TE_PRESCALE`：文本编码器的融合主干直接相乘，不再预先缩放激活；旧的缩放方式已移除。
- `TS_QWEN21_VISION_FUSED`：Qwen-Image 模式下的视觉编码器在每个后端上都是 Qwen-VL 视觉塔的图程序（见
  [Qwen 3.5 § 4.5](models/qwen35_zh-cn.md#45-视觉编码器qwenvlvisiontower)）。
- `TS_QWEN21_VAE_TRACE`、`TS_QWEN_VAE_PROFILE`、`TS_QWEN_VAE_POOL_TRACE`、`TS_QWEN_TE_TRACE_DIR`、
  `TS_QWEN_TE_TRACE_LAYER`、`TS_QWEN_TE_PROFILE`：没有替代；运行的 `[diffusion]` 日志行仍报告每个阶段的秒数。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TS_QWEN21_EDIT_NOISE` | Qwen-Image-2.1 编辑 | `references`（或不设置）：编辑的初始噪声取自由参考图（8 位像素的 SHA-256）决定的 Philox 流，因此在相同种子与尺寸下也不会从画出源图的那份噪声重新开始。`seed`：编辑改用该种子的文生图噪声（与 stable-diffusion.cpp 相同），用于噪声对齐的对比，每次这样的编辑都会打印一行。其他取值会使请求失败。文生图噪声在两种设置下相同 | `references` | 未注册 | 否 |
| `TS_QWEN_IMAGE_CPU_MEMORY_CHECK` | `cpu` 上的 Qwen-Image-2.1 | 在开始任何工作之前，估计峰值（VAE 解码：每个输出像素 2304 字节再加约 1.8 GiB；去噪：每个 token 128 KiB 再加 2.5 GiB 与映射的 Transformer）超过机器内存的尺寸会被拒绝，并给出能放下的最大方形尺寸；只超过当前空闲内存的尺寸会得到一条警告。`0` 跳过拒绝 | 启用 | 未注册 | 否 |
| `TS_CPU_GEMM_THREADS` | `cpu` 上的 Qwen-Image-2.1 VAE | 托管 VAE 专用线程池的宽度。默认每个逻辑 CPU 一个线程：卷积受 FMA 限制，每核两个 SMT 线程能让唯一的 512 位 FMA 端口更忙（512x512 解码 7.9 -> 7.0 s）。文本编码器与视觉塔仍在共享池上，那里多出的自旋线程得不偿失。`TS_CPU_POOL=0` 时 VAE 改用宽度上限为此值的 `Parallel.For`，不再使用专用池 | 逻辑 CPU 数，最多 64（限制在 1-512） | 未注册 | 否 |
| `TS_CPU_GEMM_KC` / `TS_CPU_GEMM_NT` | `cpu` 上的 Qwen-Image packed GEMM（VAE、视觉塔） | packed GEMM 的 K 分块与 N 分块，仅用于调优；结果与它们无关 | `256` / `256`（限制在 16-4096 / 32-2048） | 未注册 | 否 |

在 `cpu` 上，前缀 KV 缓存是位于主机内存中的托管缓存，它最多可占一半的"空闲内存"指未被使用的物理内存。

## 矩阵外的 MiniMax-H3-Image 开关

MiniMax-H3-Image 运行在共享扩散运行时上，其驻留计划、VAE 程序和拒绝逻辑都不需要变量。下面是它会读取的
变量，以及两个已移除的变量；均未注册到 `EnvVarMatrix.All`。实测数据见[模型指南](models/minimax-h3-image_zh-cn.md)。

| 环境变量 | 适用范围 | 功能影响 | 运行时基线 | 扫描值 | 默认扫描 |
|---|---|---|---|---|---|
| `TS_VIDEO_TEXT_ENCODER` / `TS_VIDEO_VAE` / `TS_VIDEO_TOKENIZER` | MiniMax-H3-Image（以及 MiniMax-H3） | 文本编码器 GGUF、图像 VAE，以及存放 `vocab.json`、`merges.txt` 和 `tokenizer_config.json` 的文件夹，与 `--video-text-encoder`、`--video-vae` 的设置相同；TensorAgent 根据其目录条目发布这些变量 | 按文件名在去噪器旁（及其上一级文件夹）查找 | 未注册 | 否 |
| `TS_DIFFUSION_PRODUCTS` | `ggml_cuda` 上走 cuBLAS 的扩散模型宽矩阵乘：MiniMax-H3-Image 与 MiniMax-H3 的 DiT（BF16 权重，以及走同一路径的 Q4_K 投影）、VAE 解码器的 F16 投影、Qwen-Image 2.1 的 Q4_K 乘法；`ggml_metal` 上同样这些 DiT 中 Q4_K、Q5_K、Q6_K、Q8_0 与 BF16 权重的乘法（M5 级 GPU） | 由 `--diffusion-products`（配置键 `diffusion-products`）设置、原生乘法读取。`int8` 把 DiT 的每个权重行和每个 token 舍入为 int8，并在 int8 张量核上相乘：H100 上 16 MP 快 17%（bf16），A40 上 Q4_K_M 每步少 13-16%，与 bf16 图片相差 17.5-19.8 dB；M5 Pro 上以 Metal 4 张量 API 做同样的算术（59-61 TOPS，ggml-metal 为 20-24 TFLOP/s），MiniMax-H3-Image 2048x2048 每步少 45%，pDMD 编辑每步少 31-34%，Qwen-Image 2.1 Turbo 每步少 21%（docs/models/minimax-h3-image_zh-cn.md）；`int8-all` 对 VAE 解码器的 F16 投影也这样做（仅 `ggml_cuda`）。未知取值在加载模型前即报配置错误。它取代 **`TS_H3_INT8_MATMUL`**，后者已移除（阶段 S10，决策 D4）：设置了它两个主机都会拒绝启动并给出该选项（`1` 即 `int8`，`all` 即 `int8-all`；单独的 `vae` 没有替代） | `bf16`（未设置：使用权重自身的乘法） | 未注册 | 否 |
| `TS_H3_TE_GROUP` | MiniMax-H3 文本编码器主干（两个模型） | `N` 每次运行 N 层主干，并丢弃每组的设备副本（条件结果逐位一致）。MiniMax-H3-Image 在 20 GB 显卡上已不再需要它：流水线会在去噪前释放整个编码器 | 关闭（一次调用） | 未注册 | 否 |
| `TS_H3_IMAGE_VAE_BATCH` | 已移除（阶段 S10） | 早先原生 MiniMax-H3-Image 解码器每次调用的图块数；解码器与该变量已随旧模型一起删除（运行时的 VAE 程序自行确定图的大小，每次一行、最多 64 个图块）。设置了它两个主机都会拒绝启动（`RemovedCliFlags`） | - | 未注册 | 否 |

## 矩阵外的投机解码变量

这些变量控制 `TensorSharp.Cli` 与 `TensorSharp.Server` 中可选的投机解码路径
（Qwen 3.6、Qwen 3.8 27B、GLM 5.2 与 GLM-5.3（含 Flash）内嵌的 NextN 块；Gemma 4 独立的 `gemma4-assistant`
草稿 GGUF；Qwen 3.8 Flash Next 的共享 MTP 头 GGUF；用于 Muse-Glimmer 与
Qwen 3.5 家族的 DFlash / DFlash2 块级草稿器；gpt-oss-20b DFlash 草稿器；DeepSeek V4.1 的 DSpark 草稿器；
以及无需权重的 n-gram 投机器）。投机仅对单序列（无并发）请求生效，且只在模型声明有收益时启用，这由各
模型自己决定：Qwen 3.5/3.6/3.8 与 GLM 5.2 / GLM-5.3 在所有后端上，GLM-5.3-Flash 在所有后端上（NextN 头与
n-gram），Gemma 4 在 ggml 后端与 `cuda` 上，Qwen 3.8 Flash Next 在其可加载的所有后端上，Muse-Glimmer 在所有后端上，DeepSeek V4.1 在所有后端上（n-gram 与 DSpark），Nemotron-H
在所有后端上（n-gram 与 Nemotron 3.5 MTP 头），GPT OSS 在所有后端上（n-gram 与 gpt-oss-20b DFlash 草稿器）。Mistral 3 与 Hunyuan Dense 没有投机主干，连 n-gram 也不会运行。
它们未注册在 `EnvVarMatrix.All` 中，也不在默认 TestMatrix 配置里扫描——矩阵特性目录目前
没有投机解码特性，请用显式运行来验证这些变量。

每个开关只有一个 `TS_SPEC_*` 名字，glm-dsa 的**原生**加载器也读取它们：在模型加载过程中
从 C++ 侧读取 `TS_SPEC_DRAFT`（据此确定图缓存大小），并在托管侧读取 `TS_SPEC`，决定要不要把
多出来的一整层 256 专家 decoder 调进显存。所有这些也都可以通过两个宿主上的 `--spec*` 参数与
`--draft-model` 设置。旧的 `--mtp-*` 参数（以及 `--spec-draft-model`、`--spec-draft-n-max`、
`--spec-draft-conf-min`）和旧的 `TS_MTP_*` 环境变量都已被移除，现在会在启动时报错并给出替代名字。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TS_SPEC` | Qwen 3.5/3.6/3.8、GLM 5.2、GLM-5.3、GLM-5.3-Flash（NextN 头与 n-gram）、Gemma 4、Qwen 3.8 Flash Next、DeepSeek V4.1、Muse-Glimmer、Muse Spark（仅 n-gram，其原生 `--tp` 下不启用）、MiniMax-M3.1（DSpark 或 n-gram，仅按层切分）（CLI + 服务端） | 为单序列启用投机解码 | 关闭（`0`） | 未注册 | 否 |
| `TS_SPEC_TYPE` | 同上全部 | 投机算法：`auto` \| `draft-head` \| `block` \| `ngram` | `auto` | 未注册 | 否 |
| `TS_SPEC_DRAFT` | 同上全部 | 每个投机步最多起草的 token 数（1-64） | `8` | 未注册 | 否 |
| `TS_SPEC_PMIN` | 同上全部 | 草稿置信度门限；含义随算法而定 | 按算法（`0.15` / `0.35` / `0`） | 未注册 | 否 |
| `TS_SPEC_DRAFT_MODEL` | 草稿器以独立 GGUF 发布的模型（CLI + 服务端） | 独立草稿器的路径，按文件的架构识别：Gemma 4 的 `gemma4-assistant`、Qwen 3.8 Flash Next 的共享 MTP 头、DeepSeek V4.1 DSpark 草稿器（`deepseek41-dspark` 或 1017 的 `dflash` 导出），DFlash / DFlash2 草稿器（Muse-Glimmer、Qwen 3.5 家族、GPT-OSS），或 MiniMax-M3.1 的 DSpark `dflash` 草稿器（只由其原生执行器在按层切分时加载）。由 `--draft-model` 设置，且除非给出 `--no-spec`，它本身就会启用投机 | 无 | 未注册 | 否 |

这些开关背后的设计——把模型架构、投机算法与投机器权重拆成三层——记录在
[Speculative Decoding in TensorSharp](speculative_decoding.md)（英文）。

## 矩阵外的 Muse-Glimmer 与 DFlash 开关

下面是共享 DFlash 块级草稿模型读取的开关，都没有注册进 `EnvVarMatrix.All`。旧 Muse-Glimmer 模型的开关
（`TS_MUSE_GLIMMER_PREFILL_CHUNK`、`_SWA_RING`、`_SWA_ROWS`、逐层与视觉追踪开关、`TS_MUSE_GLIMMER_MLX_STAGE_PROFILE`、
`TS_MLX_KV_MATERIALIZE_INTERVAL`）已于 2026-11 随旧模型一并移除：设置其中任何一个，服务器或 CLI 都会在启动时报错并给出
替代方式（见 `TensorSharp.Runtime/RemovedCliFlags.cs` 中的 `RemovedEnvironmentVariables`）；另见
[Muse-Glimmer 卡片](models/muse-glimmer_zh-cn.md#7-环境变量)。
`TS_DFLASH_BATCHED_INJECT` 已于 2026-11 移除，现在设置会让服务端或 CLI 在启动时报错退出：只有一个从未被启动的
ggml_cuda 延迟注入读取它。批处理投机步在草稿模型以图程序运行的地方，用一个程序为所有请求起草块，并用一个程序写入
所有请求的环形缓存追赶行。

| 环境变量 | 适用范围 | 功能影响 | 运行时基线 | 扫描取值 | 默认是否扫描 |
|---|---|---|---|---|---|
| `TS_DFLASH_PREFILL_CHUNK` | 任意 DFlash 草稿器 | 每次投机 prefill 前向的 token 数（驱动的是**主干**，不只是草稿器） | `1024`，并受草稿器环形缓冲与主干自身窗口的限制 | 未注册 | 否 |
| `TS_DFLASH_SELECTOR` | DFlash2 草稿器 | `0` 改为按逐位置 argmax 起草，而不走候选格（仅用于归因分析——权重本来就是带着它训练的） | 开 | 未注册 | 否 |
| `TS_DFLASH_CONV` | DFlash2 草稿器 | `0` 去掉分组动态卷积（同上，仅用于归因分析） | 开 | 未注册 | 否 |
| `TS_DFLASH_SELECTOR_DEBUG` | DFlash2 草稿器（逐算子路径） | `1` 打印前几个 block 的候选格归因：一元项分布、转移项分布，以及这次游走是否离开了一元 argmax | 关 | 未注册 | 否 |
| `TS_DSPINE_DUMP` | DSpine 草稿器 | 一个目录：把前四次草稿的输入（环里保存的每个上下文特征行及其位置、block）和输出（候选、候选格、链）写成 `draftN.bin`，供 `eng/dspine-reference.py real` 用检查点重新计算（诊断用） | 未设置 | 未注册 | 否 |
| `TS_DSPINE_BF16_POINTS` | DSpine 草稿器 | `1` 在参考实现舍入的位置把代码桥的激活舍入为 BF16（raw、归一化行、读投影、码、打包投影、消息、写入增量、写入后的行、下一层归一化），而不是保持 F32——用来衡量 TensorSharp 的 F32 激活带来的差别（诊断用） | 关 | 未注册 | 否 |
| `TS_PREFIX_RELEASE_DEBUG` | Qwen 3.5 / 3.8 前缀缓存 | `1` 记录保留/规划/整理决策、降级（`[prefix-demote]`）及其主机同步（`[prefix-sync]`），以及在 `--backend cuda` 上与请求共享行的提示末尾检查点、下一轮接管的槽位和复制（`[prefix-share]`） | 关 | 未注册 | 否 |
| `TS_GGML_HOST_POOL_MB` | GGML CUDA 主机内存分配 | 保留任意大小已释放主机块以供复用的字节预算（新映射首次访问会产生缺页）；`0` 仅保留按数量限制的小块池 | `min(8 GiB, 内存/16)` | 未注册 | 否 |
| `TS_BATCHED_SPEC_LOG` | 批量推测解码 | `1` 打印每个批量步骤保留的 token 数以及草稿 / 验证 / 提交 / 草稿模型提交的毫秒数（`[batched-spec]`） | 关 | 未注册 | 否 |
| `TS_SCHED_STEP_LOG` | 连续批处理执行器 | `1` 每步打印一行：距上一步的空闲间隔、服务路径耗时毫秒数，以及每个序列的预填充/解码 token 数（`[step]`） | 关 | 未注册 | 否 |
| `TS_SCHED_PARALLEL_SAMPLE` | 连续批处理执行器 | `0` 让批量解码步骤逐行依次采样。开启时，四行及以上的步骤并行采样各行，每个序列用自己的采样器（自己的随机数生成器和缓冲区），因此抽样结果不变；在 Qwen 248K 词表上做一次全词表 top-k，每行在主机上约 0.3 ms | 开 | 未注册 | 否 |
| `TS_SCHED_PIPELINE_DECODE` | 已移除 | 原为 `0` 表示把层切分模型的两个在途解码组作为一个批次解码（`IPipelinedBatchedDecode`；自 Qwen 3.8 Flash Next 直连 CUDA 引擎移除后没有模型实现它）。现在设置它会使主机带着建议停止启动 | — | 未注册 | 否 |
| `TS_GPU_LOCK_YIELD_MS` | 连续批处理执行器 | 当请求线程已在等待模型 GPU 锁（提示的媒体准备）时，执行步骤在自己获取该锁之前最多等待的毫秒数；`0` 表示步骤优先获取 | `100` | 未注册 | 否 |
| `TS_PREFIX_ASYNC_SAVE` | 前缀检查点持久化 | `0` 在引擎工作线程上写共享前缀检查点文件（导出、写入并 fsync），而不是在后台写；后台保存需要 32 GB 主机内存 | 开 | 未注册 | 否 |
| `TS_SCHED_PREFILL_FCFS` | 连续批处理调度器 | `1` 在没有解码进行时按先到先得把步骤预算分给提示，而不是平均分配 | 关 | 未注册 | 否 |
| `TS_SCHED_MIXED_PREFILL_TOKENS` / `TS_SCHED_MIXED_PREFILL_FCFS` | 连续批处理调度器 | 同时有解码的步骤里所有预填充序列合计可携带的提示 token 数（`0`：只受每序列分块上限约束）；FCFS 把这份预算留给最早的提示。 | 无 / 关 | 未注册 | 否 |
| `TS_SCHED_MIXED_STEP` | 已移除 | 原为 `0` 表示不把一步的提示分块并入批量投机验证（`IMixedStepPrefillTarget`；自 Qwen 3.5 / 3.8 直连 CUDA 引擎移除后没有模型实现它）。现在设置它会使主机带着建议停止启动；`TS_SCHED_MIXED_PREFILL_TOKENS` 仍然限制混合步骤的提示 token 数 | — | 未注册 | 否 |
| `TS_QWEN_VISION_DUMP` | Qwen-VL 视觉塔（Qwen 3.5 / 3.8、Qwen3-VL、MiniMax-H3） | 将每张图像（每个视频帧对）的投影行（int32 个数 + float32 值）写入该目录，供 `eng/validation/compare-vision-embeddings.py` 比较 | 未设置 | 未注册 | 否 |
| `TS_QWEN_VISION_WARMUP` | Qwen-VL 视觉塔 | `0` 跳过 GPU 后端加载投影器时的空白帧编码（约 0.4 s；第一张图像或第一段视频随后承担视觉塔一次性的设备初始化） | 开 | 未注册 | 否 |
| `TS_QWEN_VISION_BATCH_PATCHES` | Qwen-VL 视觉塔（视频） | 每个程序堆叠的视频帧对 patch 数（`0`：每个程序一对） | `8192` | 未注册 | 否 |
| `TS_SPEC_ADAPTIVE` | 投机解码（所有草稿器） | `0` 关闭成本调节器，于是起草不再与普通 baseline 做对比、也永远不会被暂停。用于 A/B 测量：调节器每一轮的 baseline 步骤都是普通 decode，它们并不免费 | 开 | 未注册 | 否 |
| `TS_SPEC_TURNS` | 并发解码、目标模型没有批量验证时的投机解码 | `0` 从不轮流投机，`1` 在目标模型支持时总是轮流。轮流：一个序列在自己的 holder 上做单序列投机步（最多 64 步），其他序列等待，然后由最久未被服务的序列接手，而不是每个序列在批量步中各解一个 token。未设置时：由目标模型决定（`ISpeculativeTarget.SpecTurnsPreferred`；目前没有模型偏好轮流——`ggml_metal` 上的 Qwen 3.8 Flash Next 在其 arena 把注意力半层按槽位批量运行之前偏好轮流：M5 Pro、ISTA `Q2_0`，parallel_2 批量 38.4 tok/s，轮流 37.0-37.9；parallel_4 批量 44.7-44.9，轮流 38.1-39.7） | 关闭（由模型决定） | 未注册 | 否 |
| `TS_GGML_LOG_DEBUG` | GGML 后端 | `1` 把 ggml 的 DEBUG 日志通道透传出来而不是丢弃。它承载 CUDA 后端的 "CUDA graph warmup complete" / "reset" 这两行，而这是唯一能看出一张图是否真的被 CUDA graph 捕获的途径 | 关 | 未注册 | 否 |
| `TS_GGML_ROW_INVARIANT_DECODE` | 推测解码的 verify 窗口与批量 decode，`ggml_cuda` | `1` 让 2 到 64 行的一步（verify 窗口、多个序列的 decode 行）中的每一行都按该位置的单行 decode 步逐位相同地计算，使 greedy 推测解码与批量 greedy 解码的输出与普通 greedy 解码完全一致：量化矩阵的乘积超过其单一布局宽度时用 ggml-cuda 单列 mat-vec 的算术一次读完矩阵，浮点乘积逐行，每个 token 的专家作为单 token 的路由，注意力逐行调用 ggml-cuda 的单行 flash attention，且每行只读其单行步读取的 key（ggml-cuda 按给定的 key 数切分一行的 key，因此窗口中位于最后一个 256-key 桶之下、或越过滑动窗口所在桶的行，会对每个可能的视图各算一次并保留自己的那一个），QSA indexer 的分数逐 token 计算，norm 与权重之后的 add / rope 以及路由专家的加权求和都不融合；drafter 的步保留 ggml 的 kernel。只有解码器的 decode 步与 verify 窗口会改变：prompt 分块、扩散与视觉网络以及语音头保留 ggml 的 kernel 与融合。每个 prompt 都单独计算，按 2,048 token 分块、各占自己的步（单独运行的请求也一样）：多个 prompt 一起 prefill、或与其他请求的 decode 行同步计算时，舍入与单独运行不同，并发的 greedy 请求会与各自的单独运行分叉（四个 Qwen4-35B-A3B 请求：4 个中 3 或 4 个；Gemma 4 E4B：4 个中 1 个）；单独计算后 4 个中 4 个都与单独运行相同，代价是四个短 prompt 中最后一个的首 token 为 228 到 276 ms（原为 137 到 249 ms），四个请求的总时间增加 1% 到 5%。ggml-cuda 按分配器的内存布局决定是否把一个 token 的路由专家加权求和融合为一个 kernel，这些步中从不融合（此前在 A40 上合成 Qwen3.5 MoE 的四请求 decode 有一个请求与单独运行分叉，GGML_CUDA_DISABLE_FUSION=1 可避免；Qwen4-35B-A3B 没有）。本模式的单行步不融合 norm 的权重乘法，因此其 greedy 文本可能与默认单行步的不同。不开启时 verify 行与 decode 行的舍入不同，greedy 推测文本可能在近似平局处与普通 greedy 文本分叉。A40、ggml v1.3.0：Qwen4-35B-A3B UD-Q4_K_XL 与 Gemma 4 E4B Q8_0 上 2 / 4 / 8 / 16 行的 verify 行逐位相同（关闭时 96 行中没有一行相同；Qwen4 的 top-1 有 5 到 8 行改变）；160 token 的 greedy 文本在 Qwen4 的 DFlash2（关闭时 4 个 prompt 中 3 个分叉）与 Gemma 4 的 n-gram（关闭时 4 个中 2 个分叉）下每个 prompt 都与普通 greedy 相同，四个请求一起 decode 时与各自单独运行相同（关闭时 4 个中 2 到 4 个分叉）；Qwen4 的 MTP head 与 3 个 draft 的 DFlash2 在交还的 verify 缓冲区会丢弃基于它们追踪的计划之后（#507）也在每个 prompt 上相同（强制与 governor 两种）；此前 3 个 MTP prompt 中有 1 个在两种模式下都分叉，其窗口运行在已释放的设备副本上。代价：单行 decode Qwen4 两种模式都是 10.5 ms，Gemma 4 11.3 对 11.5 ms；2 / 4 / 8 / 16 行的 verify 窗口 Qwen4 关闭时 12.7 / 16.1 / 22.0 / 28.2 ms、开启时 13.7 / 18.2 / 33.1 / 62.2 ms，Gemma 4 11.9 / 12.8 / 14.7 / 18.7 对 12.6 / 14.3 / 29.2 / 62.2 ms（ggml 在这些宽度用 tensor core，本模式用 mat-vec 算术）；推测解码 tokens/s：Qwen4 DFlash2 4 个 draft -13%、3 个 draft -3% 到 -14%，其 MTP head（3 个 draft）-4% 到 -10%，Gemma 4 n-gram 8 个 draft -9% 到 -19%、3 个 draft -1% 到 -4%。RTX 4090（sm_89）、ggml v1.3.0：七个合成模型族 2 到 16 行的 verify 窗口逐位相同（此前 4090 上对 F16 cache 的单行注意力使用 ggml 的 vector kernel，其 key 切分随 key 数变化，因此窗口中位于最后一个 256-key 桶之下的行从 512 个 key 起就会分叉；约 4K 个 key 起，A40 与 4090 上的每种 head 布局都会分叉；MoE 窗口因融合的专家加权求和而分叉，QSA 窗口因 indexer 的乘积而分叉）。逐行的 key 视图让 verify 窗口多算一些注意力：合成 Qwen3.5（16 层 Q4_K，其中 4 层注意力，RTX 4090）512 个 key 时 2 / 4 / 8 / 16 行为 1.19 / 1.41 / 2.18 / 4.10 ms（之前）对 1.23 / 1.49 / 2.35 / 4.48 ms（之后），3.6K 个 key 时 1.23 / 1.47 / 2.28 / 4.19 对 1.28 / 1.60 / 2.59 / 4.90；单行步两者都是 1.05 到 1.08 ms。Qwen4-35B-A3B UD-Q4_K_M（RTX 4090，512 个 key）：单行步两者都是 6.97 到 7.15 ms，2 / 4 / 8 行的 verify 之前为 8.64 / 10.28 到 10.90 / 16.24 到 16.31 ms，之后为 8.75 / 10.47 / 16.70 ms；其 16 行窗口之前在 24 GB 显卡上只剩 129 MiB（每次运行要保留 128 MiB），之后需要的略多，在该卡上会被拒绝 | 关 | 未注册 | 否 |

## 矩阵外的 Muse Spark 开关

Muse Spark 原生整模型执行器的选择与容量规划由以下开关控制，均未在 `EnvVarMatrix.All`
中注册。完整列表（包括逐算子路径的可选优化）见 [Muse Spark 卡片](models/muse-spark_zh-cn.md)。

| 环境变量 | 适用范围 | 功能影响 | 运行时基线 | 扫描取值 | 默认是否扫描 |
|---|---|---|---|---|---|
| `TS_MUSE_SPARK_NATIVE` | Muse Spark | `0` 选择逐算子路径；`1` 让 `ggml_cpu` 也运行原生执行器。`ggml_cuda` 上的 `--tp N` 由原生执行器通过 ggml 的 meta 后端在前 N 张 CUDA GPU 上做张量并行（用 `CUDA_VISIBLE_DEVICES` 选择；`TENSORSHARP_TP_DEVICES` 会被拒绝）；`0` 保留逐算子 TP 路径，`ggml_vulkan` 上的 `--tp` 总是走该路径 | `ggml_cuda` / `ggml_vulkan` 上开启 | 未注册 | 否 |
| `TS_MUSE_SPARK_CPU_MOE` | Muse Spark（原生） | `auto` 逐个放置专家栈，尽可能多地留在 GPU 上、让主机上的字节尽可能少；覆盖 `--n-cpu-moe`。原生 `--tp` 下所有专家都留在显存中 | 关闭 | 未注册 | 否 |
| `TS_MUSE_SPARK_PLAN_SLOTS` | Muse Spark（原生） | 放置规划中预留的滑动窗口环数；设为并发数再加一（留给共享前缀检查点） | `1` | 未注册 | 否 |
| `TS_MUSE_SPARK_UBATCH` | Muse Spark（原生） | prefill 微批行数；放不下的计算图会把该次调用拆成减半的微批 | `2048` | 未注册 | 否 |
| `TS_MUSE_SPARK_DEV0_RESERVE_MB` | Muse Spark（原生） | 在 GPU 0 上额外预留的内存，例如给视觉编码器 | `0` | 未注册 | 否 |
| `TS_MUSE_SPARK_HOST_NUMA` | Muse Spark（原生） | `0` 让主机专家保留在 GGUF 映射中，而不是复制到 NUMA 本地并由绑核工作线程计算 | 有两个及以上 NUMA 节点时开启 | 未注册 | 否 |
| `TS_MUSE_SPARK_WARM_POOLS` | Muse Spark（原生，GPU） | `0` 跳过加载时的满尺寸 prefill；该 prefill 让 ggml-cuda 的内核 scratch 池在 slot 占用内存之前先长到峰值；启用流水化 prefill 时，加载还会跑一次短的流水化 prefill（`0` 同样跳过它），建好流水线的调度器并确认它能生效 | 有 GPU 时开启 | 未注册 | 否 |
| `TS_MUSE_SPARK_PIPELINE` | Muse Spark（原生，按层切分） | 流水化 prefill：一次 prompt 调用被切成若干微批，GPU k 处理一个微批时 GPU k+1 处理前一个。未设置 = 自动（两张及以上 GPU、全部为 CUDA 系、没有主机专家、未设置 `TS_MUSE_SPARK_PROFILE`、不是 `--tp` 时开启）；`1` 强制开启（多 GPU 的非 CUDA 后端与 `--tp` 下会拒绝加载）；`0` 关闭；其他取值拒绝加载。加载日志会打印 `pipelined prefill: on (...)` 或 `off (原因)` | 自动 | 未注册 | 否 |
| `TS_MUSE_SPARK_PIPELINE_UBATCH` | Muse Spark（原生，流水化 prefill） | 流水化 prefill 的固定微批行数，取值为 [1, `TS_MUSE_SPARK_UBATCH`] 内的整数，其他值拒绝加载。未设置 = 自适应：约为每次调用的四分之一，介于 512 行与 prefill ubatch 之间；长上下文的掩码超出暂存预算时会更小（最少 128 行） | 自适应 | 未注册 | 否 |

## 矩阵外的 MiniMax-M3.1 开关

MiniMax-M3.1-Flash（`minimax-m3`）只在其原生整模型执行器上运行（`ggml_cuda`；`ggml_cpu` 为正确性路径），
下表列出执行器及其托管胶水代码读取的全部 `TS_MINIMAX_M3_*` 设置，均未在 `EnvVarMatrix.All` 中注册。
托管侧把 `_LAYER_SPLIT`、`_UBATCH`、`_THREADS` 与 `_CPU_MOE` 作为加载参数交给执行器，并转发其余变量，
因此在 .NET 进程内设置的值也能生效。放置参数本身
（`--layer-split N`、`--tp N`、`--n-cpu-moe N`、`--draft-model`）见 [MiniMax-M3.1 卡片](models/minimax-m3_zh-cn.md#运行)。

| 环境变量 | 适用范围 | 功能影响 | 运行时基线 | 扫描取值 | 默认是否扫描 |
|---|---|---|---|---|---|
| `TS_MINIMAX_M3_MSA` | MiniMax-M3.1 | 注意力路径。`auto`：最后一个位置低于 2048 的微批运行稠密 flash attention（在那里与稀疏结果完全一致），其余微批在 CUDA GPU 上用 TensorSharp 的 MSA 内核、在其他设备上用上游 ggml 算子运行稀疏注意力（`--tp` 下始终用 ggml 算子）。`dense`：处处稠密（调试用；从位置 2048 起改变结果）。`ggml`：每个微批都通过上游 ggml 算子运行稀疏注意力。`kernel`：每个微批都用 TensorSharp 的内核（纯 CPU 加载时用其 CPU 参考实现）；无法运行它们的 GPU 上以及 `--tp` 下拒绝。其他取值拒绝加载 | `auto` | 未注册 | 否 |
| `TS_MINIMAX_M3_MSA_CHUNK_MB` | MiniMax-M3.1（ggml 路径上的稀疏提示段） | 稀疏提示段带掩码注意力的单个 token 分块的字节预算；同时计入每张 GPU 的放置预留。必须是正的 MiB 数，否则拒绝加载 | `256` | 未注册 | 否 |
| `TS_MINIMAX_M3_INDEXER_F16` | MiniMax-M3.1 | 为 decode 形状的图（至多 8 行）使用 F32 索引器投影的 F16 副本，使每步 decode 读取的索引器字节减半；提示仍读取 F32 原件。`0` 只保留 F32 | 有 GPU 时开启，纯 CPU 加载时关闭 | 未注册 | 否 |
| `TS_MINIMAX_M3_FUSE_QKV` | MiniMax-M3.1 | 把类型相同的 Q、K、V 投影以及索引器的 q、k 投影各拼成一个矩阵（一次权重读取、一次启动）。`0` 保持分开 | 开启 | 未注册 | 否 |
| `TS_MINIMAX_M3_LAYER_SPLIT` | MiniMax-M3.1（按层切分） | 显式给出每张 GPU 的层数：逗号分隔的非负数，总和为 60，每张 GPU 至多一项；列表更长时会提高 GPU 数。格式错误或放不下时拒绝加载。与 `--tp` 同用会被拒绝 | 自动放置 | 未注册 | 否 |
| `TS_MINIMAX_M3_UBATCH` | MiniMax-M3.1 | prefill 微批行数；也限定一次投机验证（草稿加锚点）的大小 | `2048` | 未注册 | 否 |
| `TS_MINIMAX_M3_THREADS` | MiniMax-M3.1 | 纯 GPU 加载时 CPU 后端的线程数。纯 CPU 加载时使用可用的并行度；GPU 旁有主机专家时使用其一半（其 decode 受内存带宽限制，另一半让服务进程自己的线程不与专家工作线程争用核心）；`--cpu-moe-threads N` / `TS_CPU_MOE_THREADS` 覆盖两者 | 可用并行度（有主机专家时为一半） | 未注册 | 否 |
| `TS_MINIMAX_M3_CPU_MOE` | MiniMax-M3.1（按层切分） | `auto` 只把 GPU 放不下的路由专家栈（gate、up、down 分别放置）留在系统内存，并覆盖 `--n-cpu-moe`。它不会限制上下文（而是把专家移到主机），因此请同时设置 `MAX_CONTEXT`。`--tp` 下所有专家都留在显存 | 关闭 | 未注册 | 否 |
| `TS_MINIMAX_M3_PLAN_CTX_TOKENS` | MiniMax-M3.1 | 放置规划为所有槽位预留的 K/V token 数；应设为上下文乘以（并发请求数加一，留给共享前缀检查点）。不是正的 token 数时会给出提示并改用默认值 | 一个完整上下文 | 未注册 | 否 |
| `TS_MINIMAX_M3_VRAM_RESERVE_MB` | MiniMax-M3.1 | 放置规划在每张 GPU 上为计算缓冲与 ggml-cuda 暂存池保留的内存；稀疏分块预算以及 `--tp` 下的归约缓冲另计 | `2048` + ubatch / 4 | 未注册 | 否 |
| `TS_MINIMAX_M3_DEV0_RESERVE_MB` | MiniMax-M3.1 | 在 GPU 0 上额外保留的内存，例如留给视觉编码器 | `0` | 未注册 | 否 |
| `TS_MINIMAX_M3_KV_PAD` | MiniMax-M3.1 | 构建计算图时注意力窗口的粒度（行）：decode 在这么多个位置内复用同一图形状。会向上取整到 128 行 MSA 块的倍数，并给出警告 | `256` | 未注册 | 否 |
| `TS_MINIMAX_M3_BD_KV_PAD` | MiniMax-M3.1（批量 decode） | 批量 decode 图的窗口粒度：N 个序列跨越窗口边界的频率是单序列的 N 倍；保持为 `TS_MINIMAX_M3_KV_PAD` 的倍数 | 2 × `TS_MINIMAX_M3_KV_PAD` | 未注册 | 否 |
| `TS_MINIMAX_M3_SLOT_INIT_ROWS` | MiniMax-M3.1 | 序列槽位的初始 K/V 行数（按 KV 粒度取整，至多为上下文长度）；按需翻倍 | `4096` | 未注册 | 否 |
| `TS_MINIMAX_M3_SLOT_HEADROOM_MB` | MiniMax-M3.1 | 新槽位或 KV 增长必须在每张 GPU 上留出的空闲内存 | `256` | 未注册 | 否 |
| `TS_MINIMAX_M3_ADMIT_GRAPH_MB` | MiniMax-M3.1 | 新槽位或 KV 增长在余量之外最多为计算图保留的内存，避免一次长 prefill 的图让之后每个槽位都去驱逐保留的前缀状态 | `512` | 未注册 | 否 |
| `TS_MINIMAX_M3_GRAPH_CACHE` | MiniMax-M3.1 | 按形状缓存的 LRU 中保留的已构建图数量。`--tp` 下只保留一张图，大于 1 的取值会拒绝加载 | `12` | 未注册 | 否 |
| `TS_MINIMAX_M3_NODES_PER_LAYER` | MiniMax-M3.1（诊断） | 覆盖执行器根据图中各段推导出的每层图节点预算 | 推导值 | 未注册 | 否 |
| `TS_MINIMAX_M3_PIPELINE` | MiniMax-M3.1（按层切分） | 流水线 prefill：一次提示调用被切成多个微批，GPU k 处理一个时 GPU k+1 处理前一个。未设置 = 自动（两张及以上 GPU、全部为 CUDA 系、没有主机专家、未设置 `TS_MINIMAX_M3_PROFILE`、不是 `--tp` 时开启）；`1` 强制开启（多 GPU 的非 CUDA 后端与 `--tp` 下拒绝）；`0` 关闭；其他取值拒绝加载。加载日志打印 `pipelined prefill: on (...)` 或 `off (原因)` | 自动 | 未注册 | 否 |
| `TS_MINIMAX_M3_PIPELINE_UBATCH` | MiniMax-M3.1（流水线 prefill） | 流水线 prefill 的固定微批行数，为 [1, `TS_MINIMAX_M3_UBATCH`] 内的整数；其他取值拒绝加载。未设置 = 自适应：选取使流水线估计耗时最小的微批数（八张 A40 上 2,048 token 为 2 个、4,096 为 3 个、8,192 为 4 个），大小在 256 行到 prefill ubatch 之间，长上下文的掩码超过 96 MiB 暂存预算时更小（最小 128 行） | 自适应 | 未注册 | 否 |
| `TS_MINIMAX_M3_WARM_POOLS` | MiniMax-M3.1（GPU） | `0` 跳过加载时的满尺寸 prefill；该 prefill 让 ggml-cuda 的内核暂存池在槽位占用内存之前先长到峰值；启用流水线 prefill 时，加载还会运行一次短的流水线 prefill（`0` 同样跳过），建好流水线的调度器并确认它能生效 | 有 GPU 时开启 | 未注册 | 否 |
| `TS_MINIMAX_M3_HOST_NUMA` | MiniMax-M3.1（主机专家，Linux） | 有两个及以上 NUMA 节点时，把每个主机专家栈复制到读取它的绑核工作线程旁边的内存；`0` 从 GGUF 映射提供 | 两个及以上 NUMA 节点时开启 | 未注册 | 否 |
| `TS_MINIMAX_M3_NUMA_BATCH_GB` | MiniMax-M3.1（NUMA 主机专家） | NUMA 复制每批读取的主机专家栈 GiB 数，读完后丢弃该批的文件页 | `16` | 未注册 | 否 |
| `TS_MINIMAX_M3_HOST_MOE_TOKENS` | MiniMax-M3.1（主机专家） | 2 到 N 个 token 的批次通过 TensorSharp 的静态行内核（使用 ggml 的量化与点积）运行主机专家；`0` 保留 ggml 的 `mul_mat_id` | `16` | 未注册 | 否 |
| `TS_MINIMAX_M3_CPU_REPACK` | MiniMax-M3.1（主机专家） | `1` 把主机专家栈重排为 ggml 的 CPU_REPACK 布局，而不是从映射提供；仅在未做 NUMA 放置时生效。`--tp` 下拒绝 | 关闭 | 未注册 | 否 |
| `TS_MINIMAX_M3_OP_OFFLOAD` | MiniMax-M3.1 | 允许 ggml 调度器为大批次把主机权重拷贝到 GPU | 仅在没有主机专家时开启 | 未注册 | 否 |
| `TS_MINIMAX_M3_WARM_HOST` | MiniMax-M3.1（主机专家） | 当主机映射的专家权重加 8 GiB 不超过主机内存额度（cgroup 限制）时，在加载时预取这些页；否则日志说明跳过了预取。`0` 从不预取 | 开启 | 未注册 | 否 |
| `TS_MINIMAX_M3_LOAD_CHUNK_MB` | MiniMax-M3.1 | 权重上传的分块大小 | `64` | 未注册 | 否 |
| `TS_MINIMAX_M3_LOAD_THREADS` | MiniMax-M3.1 | 权重上传的读取线程数（也是主机预取的线程数） | `16` | 未注册 | 否 |
| `TS_MINIMAX_M3_DROP_UPLOAD_CACHE` | MiniMax-M3.1 | 每个分块上传到设备后释放其页缓存（Linux 用 `posix_fadvise`，macOS 用 `F_NOCACHE`；其他平台给出警告且不生效）。`0` 保留页缓存 | 开启 | 未注册 | 否 |
| `TS_MINIMAX_M3_DSPARK_GRAPHS` | MiniMax-M3.1 DSpark 草稿器 | 保留的草稿图数量（每个序列槽位一张，按最近使用淘汰） | `4` | 未注册 | 否 |
| `TS_MINIMAX_M3_EXEC_DEBUG` | MiniMax-M3.1（诊断） | `1` 为每次改变状态的执行器调用打印一行 stderr（调度器请求了什么、活动槽位的头位置与耗时），另含槽位增长、图构建与各阶段主机耗时 | 关闭 | 未注册 | 否 |
| `TS_MINIMAX_M3_PROFILE` | MiniMax-M3.1（诊断） | `N` > 0 时同步计时每个图节点，并每 N 次图计算打印一次按后端、按算子的汇总。会使 CUDA graph 失效、关闭流水线 prefill，`--tp` 下拒绝 | `0` | 未注册 | 否 |

## 矩阵外的 DeepSeek V4.1 开关

自 S11 阶段（2026-12）起，DeepSeek V4.1 在每个后端上都运行于共享解码运行时，读取共享运行时的变量（KV 缓存、
主机专家、投机解码、放置）。它以前运行的引擎——原生整模型 ggml 计算图、直连 CUDA 引擎与纯 C# 执行器——连同其变量
一起移除：设置其中任何一个变量都会让服务端或 CLI 在启动时以 `<NAME> was removed: <advice> Unset it.` 停止
（`TensorSharp.Runtime/RemovedCliFlags.cs` 中的 `RemovedEnvironmentVariables`）；完整列表见
[V4.1 卡片](models/deepseek41_zh-cn.md#环境变量)。三个加载变量已改名：`TS_DSV4_LOAD_THREADS`、
`TS_DSV4_LOAD_CHUNK_MB` 与 `TS_DSV4_LOAD_STATS` 会以 “renamed to” 加下表中的新名称停止主机。它们都没有注册到
`EnvVarMatrix.All`。

| 变量 | 适用范围 | 作用 | 基线 | 是否在矩阵中 |
|---|---|---|---|---|
| `TS_DSV41_YOCO_KEEP` | V4.1 的提示调用，每个后端 | YOCO 有界回放，参照 DeepInfer 的 YOCO prefill 截断。从第一个 ratio-1 层（40 层中的第 20 层）起，提示调用只计算最后 N 个位置，因此预填充是**近似**的；`0` 让每层计算所有位置。带图像的调用、验证窗口与单行步骤始终计算所有行；目标层在回放层或之前的 DSpark 草稿器会关闭它；回退到调用跳过的位置会重新预填充。四张 A40 上的 1017 UD-IQ2_XXS，成对 wikitext-2 NLL：相对精确预填充困惑度 +0.60% | `140`（开启） | 否 |
| `TS_LOAD_THREADS`、`TS_LOAD_CHUNK_MB`、`TS_LOAD_STATS` | 已移除（GLM-5.3-Flash S11 阶段） | 原为 Direct CUDA 引擎权重上传器 `CudaWeightArena` 的读取线程数、读取大小与计时输出（曾取代 `TS_DSV4_LOAD_*`），S11 阶段随其最后的使用者（GLM-5.3-Flash 直连 CUDA 引擎）删除。现在设置它们会使主机带着建议停止：每个模型族都由共享解码运行时的加载器自行决定读取方式 | - | 否 |

## 矩阵外的 GLM 5.x（`glm-dsa`）开关

这些变量配置 GLM-5.2 / GLM-5.3（`glm-dsa`）执行器——`ggml_cuda` / `ggml_vulkan` /
`ggml_cpu` / `ggml_metal` 使用的原生整模型 ggml 路径，以及 `cpu` 与 `cuda` 使用的
托管逐算子路径。它们都未注册在 `EnvVarMatrix.All` 中，默认的 TestMatrix 扫描不会
覆盖；完整清单与背景见 [GLM 卡片](models/glm_zh-cn.md#环境变量)。GLM-5.3-Flash（`glm5next`）只运行在
共享解码运行时上，它不读取任何 `TS_GLM_*` 变量，而使用共享运行时的设置（`TS_SCHED_*`、`cpu` 上的 `TS_CPU_THREADS`、
`--cpu-moe-threads` / `TS_CPU_MOE_THREADS`、`MAX_CONTEXT`、`KV_CACHE_DTYPE`）。S11 阶段（2026-12-17）删除了它的旧引擎，
只有该引擎读取的四个变量随之移除：即下表中标为"已移除"的行，设置其中任何一个都会让服务器或 CLI 在启动时带着建议停止
（`TensorSharp.Runtime/RemovedCliFlags.cs` 中的 `RemovedEnvironmentVariables`）。张量并行相关的两个
开关（`TS_GLM_TP_SHARD`、`TS_GLM_TP_OVERSUBSCRIBE`）列在下面的 TP 表里。

| 变量 | 适用范围 | 作用 | 基线 | 扫描取值 | 在矩阵中 |
|---|---|---|---|---|---|
| `TS_GLM_NATIVE` | GLM 5.x | `0` 在 GGML 后端上改走托管逐算子路径而非原生整模型图——正是用来对照两条路径是否一致的 A/B | `1`（原生） | `0`, `1` | 否 |
| `TS_GLM_UBATCH` | GLM 5.x | Prefill 微批。显存允许时 `2048` 在长提示上更快：3x RTX PRO 6000 上 pp2048 为 1145.8，对比 918.9 t/s | `1024` | `512`, `1024`, `2048` | 否 |
| `TS_GLM_THREADS` | `ggml_cpu` 上的 GLM 5.x | CPU 后端线程数；开启 `--n-cpu-moe` / `--cpu-moe` 或没有 GPU 时改为全部可用 CPU，`--cpu-moe-threads`（其后是继承来的 `TS_CPU_MOE_THREADS`）可覆盖两者 | min(核数, 32) | — | 否 |
| `TS_GLM_OP_OFFLOAD` | GGML 上的 GLM 5.x | 调度器的 op-offload；一旦有任何层的专家驻留主机就会自动关闭 | 自动 | `0`, `1` | 否 |
| `TS_GLM_VRAM_RESERVE_MB` | GGML 上的 GLM 5.x | 按层切分在开始放层之前，为计算缓冲在每张卡上预留的余量 | `3072` | — | 否 |
| `TS_GLM_GRAPH_CACHE` | GGML 上的 GLM 5.x | 缓存多少张已构建且已分配的计算图，使相同形状可以直接重放而不必重建 | `8` | — | 否 |
| `TS_GLM_PLAN_SLOTS` | 未设置 `MAX_CONTEXT` 时 GGML 上的 GLM 5.x | 自动确定上下文长度时为多少个序列 slot 预留空间；每个 slot 都持有完整上下文，所以要以完整上下文同时服务 N 个请求就需要 N | `1` | `1`-`256` | 否 |
| `TS_GLM_SLOT_HEADROOM_MB` | GGML 上的 GLM 5.x | 超出计划数量的序列 slot 除了要为另一张与已缓存最大计算图一样大的图留出空间外，还必须在每张设备上留出的内存；放不下的 slot 会被拒绝，其请求排队等待 | `1024` | — | 否 |
| `TS_GLM_NODES_PER_LAYER` | GGML 上的 GLM 5.x | 每 rank 每层的计算图节点预算 | `256` | — | 否 |
| `TS_GLM_MOE_MMAP` | 带 `--n-cpu-moe` 的 GLM 5.x | `0` 把驻留主机的专家拷进私有缓冲，而不是在 GGUF 映射上就地做乘法 | `1`（映射） | `0`, `1` | 否 |
| `TS_GLM_LOAD_THREADS` / `TS_GLM_LOAD_CHUNK_MB` | GLM 5.x | 权重加载的并行度与分块大小——16 个读线程跨 6 个分片，在页缓存预热的情况下约 37 秒读入 218 GiB（5.9 GiB/s） | `16` / `64` | — | 否 |
| `TS_GLM_TRACE` | GLM 5.x（诊断） | 指定层列表（或 `all`）按 `llama-eval-callback` 的排版打印逐层激活和，用于与 llama.cpp 对拍 | 未设置 | — | 否 |
| `TS_GLM_BD_DEBUG` | GLM 5.x（诊断） | `1` 逐步叙述每次批处理解码：参与的是哪些槽位、计算图是复用还是重建、跑到了哪一步 | `0` | `0`, `1` | 否 |
| `TS_GLM_DEBUG` / `TS_GLM_DEBUG_LAYERS` | 托管逐算子路径上的 GLM 5.x（`cpu` / `cuda` / `TS_GLM_NATIVE=0`，诊断） | 逐层激活追踪：打印每个具名中间张量的形状、求和与前几个值，标签与 `llama-eval-callback` 对齐，便于逐标签对拍。`TS_GLM_DEBUG=1` 只追踪第 0 层，`TS_GLM_DEBUG_LAYERS` 接受层列表。原生执行器请改用 `TS_GLM_TRACE` | 未设置 | — | 否 |
| `TS_GLM_PERF` | 已移除（阶段 S11） | 原为 GLM-5.3-Flash 直连 CUDA 引擎的阶段计时，该引擎已在 S11 删除。现在设置它会使主机带着建议停止启动：`--backend cuda` 用 `TS_CUDA_PROFILE`，GGML 后端用 `TS_GGML_NODE_PROFILE` | — | 已移除（硬错误） | 否 |
| `TS_GLM_GRAPHS` | 已移除（阶段 S11） | 原为该引擎的 decode 步 CUDA 图捕获；共享运行时的执行器自行捕获并缓存计算图。现在设置它会使主机带着建议停止启动 | — | 已移除（硬错误） | 否 |
| `TS_KDA_SCAN_R4` | 已移除（阶段 S11） | 原为 `1` 表示该引擎的 KDA（门控 delta）扫描在所有扫描中每个 warp 处理四行状态；运行时的执行器运行在该设备上实测最快的 KDA 扫描。现在设置它会使主机带着建议停止启动 | — | 已移除（硬错误） | 否 |
| `TS_GLM_TP_GRAPH_OPTIMIZE` | 已移除（阶段 S11） | 原为 `0` 表示跳过原生执行器中 GLM-5.3-Flash 分段张量并行计算图的图优化步骤，这些计算图已在 S11 删除；GLM-5.3-Flash 的 `--tp` 运行在共享运行时上，`glm-dsa` 的 `--tp` 从未使用这些计算图。现在设置它会使主机带着建议停止启动 | — | 已移除（硬错误） | 否 |

## 矩阵外的张量并行 / 分布式推理变量

这些变量配置张量并行（把单个模型切分到多张 GPU）以及基于点对点 TCP 网格的多节点
分布式 TP。它们未注册在 `EnvVarMatrix.All` 中，也不在默认 TestMatrix 配置里扫描
——TP 需要多张 GPU，而标准的单 GPU 测试环境无法覆盖。TP 可运行在直连 `cuda` 后端
以及 GGML CUDA / Vulkan 后端（`ggml_cuda`、`ggml_vulkan`）上。
`TENSORSHARP_TP_DEGREE`、`TENSORSHARP_TP_NODE_ID` 与 `TENSORSHARP_TP_PEERS` 也可
通过 `TensorSharp.Cli` 与 `TensorSharp.Server` 的 `--tp`、`--tp-node-id`、
`--tp-peers` 参数设置。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TENSORSHARP_TP_DEGREE` | 全部自回归模型；`cuda`、`ggml_cuda`、`ggml_vulkan` 后端 | 把模型切分到本机多少张 GPU（Megatron-LM 列/行并行） | `1`（单 GPU） | 未注册 | 否 |
| `TENSORSHARP_LAYER_SPLIT_DEGREE` | 支持按层切分的架构 | 本地整层放置的 GPU 数，等价于 `--layer-split N`；与 TP 参数互斥 | `1` | 未注册 | 否 |
| `TENSORSHARP_LAYER_SPLIT_DEVICES` | Qwen 3.8 Flash Next 的共享 GGML 按层执行器 | 逗号分隔的设备序号，例如 `0,2`；独立于 `TENSORSHARP_TP_DEVICES`；原生 `glm-dsa` 执行器使用 `CUDA_VISIBLE_DEVICES` | `0..N-1` | 未注册 | 否 |
| `TENSORSHARP_TP_DEVICES` | GGML 后端上的本地 TP | 各 rank 使用的 GPU 序号（逗号分隔，例如 `0,2`）。Muse Spark 的原生 `--tp` 使用前 N 张 CUDA GPU，设置了该变量时拒绝加载；那里请用 `CUDA_VISIBLE_DEVICES` | `0..tp-1` | 未注册 | 否 |
| `TENSORSHARP_TP_NODE_ID` | 支持分布式 TP 或层切分的架构和后端 | 本节点的 0 起始编号；必须与 `TENSORSHARP_TP_PEERS` 一起设置 | 未设置（关闭） | 未注册 | 否 |
| `TENSORSHARP_TP_PEERS` | 支持分布式 TP 或层切分的架构和后端 | 所有节点的 `host:port` 列表（逗号分隔）；必须与 `TENSORSHARP_TP_NODE_ID` 一起设置；IPv6 使用 `[address]:port` | 未设置（关闭） | 未注册 | 否 |
| `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS` | 分布式 TP 和层切分 | 连接重试、入站连接与网格握手的总期限 | `120` 秒 | 未注册 | 否 |
| `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS` | 分布式 TP 和层切分 | peer 套接字读写无数据超时；心跳可保持空闲控制等待 | `300` 秒 | 未注册 | 否 |
| `TENSORSHARP_TP_OPERATION_TIMEOUT_SECONDS` | 分布式 TP 和层切分 | 完整数据帧的期限，包含仅收到心跳和分段传输的时间；空闲控制等待和加载屏障除外 | 接收超时 | 未注册 | 否 |
| `TENSORSHARP_TP_SOCKET_BUFFER_BYTES` | 分布式 TP 和层切分 | 可选的套接字收发缓冲区大小，至少 4096 字节；应根据实际网络测量调优 | 操作系统默认值 | 未注册 | 否 |
| `TENSORSHARP_TP_DISABLE_P2P` | 本地 TP，`cuda` 后端 | `1` 表示所有跨 GPU 传输一律经主机中转，不使用 CUDA 点对点 DMA（与 A16 vGPU 等无 P2P 硬件一致） | 关闭（通过 DMA 自检的设备对使用 P2P） | 未注册 | 否 |
| `TENSORSHARP_TP_HOST_ALLREDUCE` | 本地 TP，`cuda` 后端 | `1` 表示本地 AllReduce 走主机内存（设备→主机、求和、主机→设备）而非设备到设备路径——诊断兜底 | 关闭（设备到设备） | 未注册 | 否 |
| `TS_GGML_TP_PARALLEL` | 本地 TP，GGML 后端 | `0` 表示顺序而非并发地驱动各 rank（诊断用） | 开启（并发 rank 工作线程） | 未注册 | 否 |
| `TS_GGML_TP_FUSED_MATMUL` | 已移除 | 原为 `1` 表示由单个线程提交两个 rank 的线性层（从不是默认值；在 Qwen 3.5 35B 上实测慢 2.3×）。现在设置它会使主机带着建议退出 | — | 已移除（硬错误） | 否 |
| `TS_GGML_TP_DEVICE_AR_THRESHOLD` | 本地 TP，GGML 后端 | 超过该元素数量时 AllReduce 走设备集合通信，否则在主机内存中归约 | `262144` | 未注册 | 否 |
| `TS_GGML_F32_RESIDENT` | GGML 后端 | `0` 表示每次调用重新绑定 F32 线性层权重，而不是常驻设备（诊断用） | 开启（常驻设备） | 未注册 | 否 |
| `TS_GLM_TP_SHARD` | GGML 上 TP 下的 GLM 5.x（`glm-dsa`） | 切分哪一半：`1` 注意力头，`2` 路由专家，`3` 两者都切。路由专家是在每个专家内部按行切分，而不是按专家 id 分配，因为 `ggml_mul_mat_id` 要求同一 token 选中的专家 id 互不相同 | `3`（两者） | `1`, `2`, `3` | 否 |
| `TS_GLM_TP_OVERSUBSCRIBE` | GGML 上 TP 下的 GLM 5.x（`glm-dsa`） | `1` 允许多个 rank 共享一张 GPU，用于在单卡机器上验证切分的正确性 | `0`（一 rank 一卡） | `0`, `1` | 否 |
| `TS_Q80_PAIR_SWAP` | 直连 `cuda` 后端的 Q8_0 成对矩阵向量乘（`CudaKernels`），sm_80 及以上 | `0` 不做打包，成对矩阵向量乘保留基于 GGUF 布局的三个核。开启时，成对核处理的每个稠密 Q8_0 权重在加载时得到一份打包副本（再占一份权重大小），调优可以为其选用交换操作数的张量核，结果逐位相同：在 H100 NVL 上 8 行时比其他核快 1.1-2.0 倍。这些数字测于调用该成对核的、已移除的 Qwen 3.8 Flash Next 直连 CUDA 引擎（两块 H100 NVL 中最后一块上约 2.4 GB 打包副本）。 |
| `TS_CUDA_PDL` | sm_90 及以上并加载 sm_90 代码时的直连 CUDA 核（`tensorsharp_kernels`、`dsv4` 模块） | `0` 普通启动所有核。开启时使用可编程依赖启动（每个核在第一条指令处等待前一个网格完成），输出不变。两块 H100 NVL 上 Flash Next 单流快 21%，测于已移除的 Flash Next 直连 CUDA 引擎（其 `q4e` 模块已删除）。 |
| `TS_PROMPT_ATTENTION` | `--backend cuda`（CUDA 执行器）上的 prompt 分块 | `int8`、`f16` 或 `f32acc`：prompt 分块注意力的算术，在模型加载时读取；CLI 与服务端的 `--prompt-attention` 会设置它并优先。未设置时，能运行处（`sm_120a` / `sm_121a` 构建、256 宽的注意力头、F16 缓存）默认为 `int8`，其他情况静默为 `f16`；显式的 `int8` 无法运行时警告一次并改用 `f16`。`f16` 与之前的默认内核逐位一致。`int8` 与 `f32acc` 会改变 issue #376 质量门槛中少数长代码窗口的结果。未知取值在启动时被拒绝。见 `USAGE_zh-cn.md`（`--prompt-attention`）。 |
| `TS_MOE_Q80_LANES` | 直连 CUDA 专家内核的 Q8_0 解码专家（`Dsv4Kernels`；为已移除的 Qwen 3.8 Flash Next 直连 CUDA 引擎编写，下列 H100 NVL 数字测于该引擎） | `0` 让每个权重行在任何 slot 数下都由一个 warp 计算。开启时，一行由八个 lane 计算（一个 warp 四行），每个 lane 把整个 34 字节的块按对齐的 64 位字读取：down 投影在任何 slot 数下都如此，gate/up 从 40 个 slot 起（十个专家的四个解码行），且一个 slot 的 gate 行和 up 行在同一组 lane 中。求和及其顺序与每行一个 warp 的内核相同，因此结果不变。H100 NVL，2560 <-> 640，10 / 40 / 160 个 slot 每层 us：down 20.2 / 46.7 / 188.0 -> 13.4 / 30.4 / 111.6，gate/up 17.4 / 56.1 / 232.7 -> 17.4 / 52.0 / 186.3 | 开 | 未注册 | 否 |
| `TS_MOE_GATEUP_Q80_PAIR` | 直连 CUDA 专家内核的 Q8_0 解码专家（`Dsv4Kernels`；为已移除的 Qwen 3.8 Flash Next 直连 CUDA 引擎编写，下列 H100 NVL 数字测于该引擎） | `0` 让每个 slot 的 gate 行和 up 行在任何 slot 数下都由各自的 warp 计算。开启时，一个 slot 的 gate 行和 up 行一起计算，激活块只加载一次：从 40 个 slot 起每行八个 lane（`TS_MOE_Q80_LANES`），关闭它时从 32 个 slot 起（十个专家的四个解码行）在同一个 warp 中；每行的求和与之前相同，因此结果不变。H100 NVL，2560 -> 640，两行共用一个 warp：160 个 slot 每层 200 对 233 us，40 个 slot 51 对 56 | 开 | 未注册 | 否 |
| `GGML_CUDA_ALLREDUCE` | 本地 TP，`ggml_cuda` | `nccl` / `internal` / `none` —— 直接透传给 ggml 的集合通信选择；显式设置同时会跳过启动前探测 | 自动（构建时能找到 NCCL 且通过探测就用 NCCL） | 未注册 | 否 |
| `TS_GGML_TP_CUDA_GRAPHS` | 本地 TP，`ggml_cuda` | `0` 关闭多 GPU 运行下的 CUDA graph 捕获。TP 下默认**开启**捕获：一个张量并行 token 是几十次按 rank 的小提交，重放的代价远低于重新下发（4×A40：Qwen3.5-9B tp4 88 → 128.5 tok/s，Qwen3.5-35B-A3B tp2 71.3 → 104.1）。历史上曾因捕获污染的隐患而禁用，那个隐患已不再成立——ggml 用 `cudaStreamCaptureModeRelaxed` 捕获。这个 opt-out 会在第一次后端调用之前翻译成原生的 `GGML_CUDA_DISABLE_GRAPHS`，因为 ggml 会在首次使用时锁定该值 | 开启捕获 | 未注册 | 否 |
| `TS_GGML_TP_AR_PROBE` | 本地 TP，`ggml_cuda` | `0` 跳过两项启动前探测；`force` 忽略缓存的判定（`~/.cache/tensorsharp/tp-collective-probe`）重新探测。模型加载前，进程组会检查两件事：所宣称的设备对之间 peer copy 是否真的把数据送到，以及一次小型 NCCL AllReduce 能否端到端完成——一些云主机声称支持 P2P 但数据永远送不到，NCCL 的第一次集合通信随后会让每块 GPU 永远空转。peer 检查失败时会保留 NCCL 但拿掉它的 peer 传输（`NCCL_P2P_DISABLE=1`），这正是超过 2 张 GPU 时仍能保住设备集合通信的原因 | 探测开启，判定按 驱动/NCCL/GPU 组合缓存 | 未注册 | 否 |
| `TS_GGML_TP_AR_PROBE_MS` | 本地 TP，`ggml_cuda` | 每项探测（先 peer copy，后 AllReduce）的完成期限，超时即判定该传输不可用；集合通信随后在 2 张 GPU 时回退到钉页主机内存的 `internal` 管线，更多卡时回退到主机归约。`0` 关闭探测 | `10000` 毫秒 | 未注册 | 否 |
| `TS_GGML_TP_F32_NCCL` | 对精度敏感的本地 TP，`ggml_cuda` | `0` 禁用 TensorSharp 自有的 F32 NCCL 路径，供诊断使用。对精度敏感的通用计划回退到保持 F32 的分块归约或主机归约。默认使用不压缩的 NCCL 操作，并遵守显式的 `GGML_CUDA_ALLREDUCE=internal/none`。不改变普通 TP 计划。 | NCCL 可用时开启 | 未注册 | 否 |
| `GGML_CUDA_AR_BF16_THRESHOLD` | 本地 TP，`ggml_cuda` | ggml 在多大载荷以上把 F32 集合通信转成 BF16；TensorSharp 把 ggml 的默认值提高到 1 MB，使 decode 规模的归约保持精确 | `1 MB`（由 `TSGgml_TensorParallelInit` 设置） | 未注册 | 否 |

## 矩阵外的 Redis 共享状态变量

这个变量配置可选的 Redis 状态，它未注册在 `EnvVarMatrix.All` 中，`--redis-url` 会设置它。Redis 不保存任何 KV 状态。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TS_RESPONSES_STORE_REDIS_URL` | 仅服务端 | Responses API 存储的 Redis 连接串；设置后取代内存存储 | 未设置（关闭） | 未注册 | 否 |

## 矩阵外的遥测（OpenTelemetry）变量

这些变量配置 `TensorSharp.Server.Host` 与 `TensorSharp.Cli` 可选的 OpenTelemetry 导出（trace、指标和
日志）。它们改变的是哪些数据离开进程，而不是模型的计算结果。它们未注册在 `EnvVarMatrix.All` 中，也不参与
sweep。runner 也不会清除它们，所以 runner 自身环境中设置的值会传到每个 `TensorSharp.Cli` 子进程，由子进程
各自导出遥测。两个宿主上的 `--otel-endpoint <url>` 都会设置 `OTEL_EXPORTER_OTLP_ENDPOINT`。开关类变量接受
`1`、`true`、`yes` 或 `on`。完整说明（包括记录哪些 trace、哪些内容会被脱敏）见
[遥测（OpenTelemetry）](../USAGE_zh-cn.md#遥测opentelemetry)。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | 服务端、CLI | 开启遥测，并通过 OTLP 把三种信号发往这个绝对 `http://` / `https://` URL；`http/protobuf` 下 SDK 会追加 `/v1/traces`、`/v1/metrics`、`/v1/logs`。其他形式是配置错误（退出码 1） | 未设置（关闭） | 未注册 | 否 |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT` | 服务端、CLI | 只为该信号走 OTLP，URL 按原样使用；会开启遥测 | 未设置 | 未注册 | 否 |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | 服务端、CLI | `grpc` 或 `http/protobuf`；有信号通过 OTLP 导出时，其他取值是配置错误，否则不读取该变量 | `grpc` | 未注册 | 否 |
| `OTEL_EXPORTER_OTLP_HEADERS` | 服务端、CLI | 每次 OTLP 导出附带的 `key=value,...` 请求头（例如 Aspire 看板的 `x-otlp-api-key=<key>`）；从不写入日志 | 无 | 未注册 | 否 |
| `OTEL_EXPORTER_OTLP_TIMEOUT` | 服务端、CLI | OTLP 导出超时（毫秒），由 SDK 读取 | `10000` | 未注册 | 否 |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_{HEADERS,PROTOCOL,TIMEOUT}` | 服务端、CLI | 按信号覆盖上面三项，只在该信号通过 OTLP 导出时读取；此时协议无效或超时不是正整数毫秒是配置错误 | 沿用通用设置 | 未注册 | 否 |
| `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` | 服务端、CLI | 单种信号除 Application Insights 之外的去处，逗号分隔：`otlp`、`console`、`none`。`otlp` 或 `console` 会开启遥测；`none` 让该信号在所有去处（包括 Application Insights）关闭；无法识别的名称会被忽略并给出警告 | 设置了端点或 `TENSORSHARP_OTEL` 时走 OTLP | 未注册 | 否 |
| `OTEL_SDK_DISABLED` | 服务端、CLI | `true` 时无论其他设置如何都保持关闭 | 未设置 | 未注册 | 否 |
| `OTEL_SERVICE_NAME` | 服务端、CLI | 所有信号上的服务名（在 Application Insights 中为 `cloud_RoleName`） | `tensorsharp-server` / `tensorsharp-cli` | 未注册 | 否 |
| `OTEL_RESOURCE_ATTRIBUTES` | 服务端、CLI | 额外的 resource 属性，优先于 TensorSharp 自带的属性（`service.instance.id` = `<机器名>:<pid>`、`host.name`、`process.pid`、`tensorsharp.tp.*`） | 无 | 未注册 | 否 |
| `OTEL_TRACES_SAMPLER` / `OTEL_TRACES_SAMPLER_ARG` | 服务端、CLI | trace 采样。OTLP 下由 SDK 读取；Application Insights 接收 trace 时映射到它的采样器，由它为所有 trace 导出器做决定（`traceidratio` / `microsoft.fixed_percentage` 取 0-1 的比例，`microsoft.rate_limited` 取每秒 trace 数） | `parentbased_always_on`（保留每条 trace） | 未注册 | 否 |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | 服务端、CLI | 开启遥测，并在进程内把每种已开启的信号发往 Application Insights；从不写入日志 | 未设置 | 未注册 | 否 |
| `TENSORSHARP_AZURE_MONITOR_AAD` | 服务端、CLI（需同时设置连接串） | 用 Entra ID（`DefaultAzureCredential`）代替连接串中的密钥向 Application Insights 认证 | 关闭 | 未注册 | 否 |
| `TENSORSHARP_OTEL` | 服务端、CLI | 开启遥测，OTLP 发往默认端点（`http://localhost:4317`；`http/protobuf` 时为 `http://localhost:4318`） | 关闭 | 未注册 | 否 |
| `TENSORSHARP_OTEL_LOG_LEVEL` | 服务端、CLI | 导出日志的最低级别（`Trace` ... `Critical`、`None`）；控制台和文件日志保持各自的级别。遥测开启时，其他取值是配置错误 | 与控制台 / 文件日志相同 | 未注册 | 否 |
| `Logging__OpenTelemetry__LogLevel__Default` | 仅服务端 | 通过 ASP.NET Core 配置设置同一级别（也可按类别设置）；与 `TENSORSHARP_OTEL_LOG_LEVEL` 二选一 | 与控制台 / 文件日志相同 | 未注册 | 否 |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | 服务端、CLI | `true` 时导出内容：不脱敏的日志、聊天 span 上的提示与输出消息、视频提示词、工具参数与结果、命令、上传路径 | 关闭（内容脱敏） | 未注册 | 否 |
| `TENSORSHARP_OTEL_TRACE_STEPS` | 服务端、CLI | 每个引擎步骤一个 `inference.step` span，并链接到它运行的请求；用于剖析单次运行 | 关闭 | 未注册 | 否 |

## 矩阵外的 GGML CPU 后端开关

这些用于调节 `--backend ggml_cpu`（TensorSharp 图运行时下的 ggml-cpu，`TensorSharp.GGML.Native/ggml_ops_cpu_graph.cpp`）。
它们没有注册进 `EnvVarMatrix.All`，默认的 TestMatrix 配置也不会扫它们。实测数据来自一台 Apple M5 Pro（6 个性能核 +
12 个能效核、48 GB），模型为 LFM3-1.7B，各组在空闲机器上交替运行。

ggml-cpu 在 ARM64 上的两处空缺由 TensorSharp 自己的乘法补上，没有开关。BF16 权重（ggml-cpu 的 BF16 点积在那里没有
NEON 实现，走标量循环）被精确展宽为 F32，与原样的 F32 激活相乘（解码 54 vs 12 tok/s）；在 Apple 上，提示宽度的 BF16
乘法（从 64 行激活起）先把权重展宽，再交给一次 Accelerate `sgemm`，与 llama.cpp 的 BLAS 后端做法相同；两者读取的激活
都不经舍入（ggml 会把激活舍入为 BF16）。2 行激活及以上的 NVFP4 乘法（为点积指令编译的 ARM64 构建：Apple silicon Mac、iOS 模拟器，以及经
`GGML_CPU_ARM_ARCH` 编译的 iOS 真机切片；默认的 ARM64 Linux 或 Windows 构建仍用 ggml 自己的乘法）走 TensorSharp 的 GEMM，
算术与 ggml 自己的 NVFP4 乘法相同：激活是 ggml-cpu 的 Q8_0 行，每个输出都与 ggml 单行乘法给出的位完全一致，而每个
权重块每四行只解码一次，而不是每行一次（M5 Pro 上的 LFM3-1.7B NVFP4：128 token 提示 382 -> 972 tok/s，512 token 提示
612 -> 1,038 tok/s；此前从 256 行起使用对反量化权重的 Accelerate `sgemm`）。图运行时之外的逐算子 ggml 计算（逐算子路径的
线性层与融合的量化算子）使用同样的乘法，因此逐算子路径与图对同一权重的乘法相同。

| 环境变量 | 适用范围 | 功能影响 | 运行时基线 | 扫描值 | 默认扫描 |
|---|---|---|---|---|---|
| `TS_GGML_CPU_THREADS` | `ggml_cpu` 后端 | ggml-cpu 提示线程池的宽度：凡是权重乘法读取超过 4 行激活的步骤（提示分块、验证窗口、编码器）。图运行时之外的逐算子 ggml 计算以同样的方式选择线程池，依据它自己的乘法读取的最多激活行数；没有乘法的图步骤或逐算子计算沿用上一步留下的线程池。因此仍经逐算子图解码的模型族在解码线程池上解码（M5 Pro 上的 Gemma 4 E2B Q8_0，交替 3 轮：深度 0 的 tg64 为 63.3 -> 69.5 tok/s，深度 1,024 为 60.9 -> 62.4；贪心回复会在近似平局处分叉，线程池宽度的任何变化都可能如此）。单独设置时它也是解码线程池的宽度，与 `llama-bench -t` 同时设置二者一致。线程池的工作线程在每个节点处互相等待，一个工作线程的核被宿主自己的线程（.NET 运行时、服务器）抢走，整步就会被拖住；在同时有性能核与能效核的 Apple CPU 上，默认留一个物理核给它们。M5 Pro 上的 LFM3-1.7B Q4_K_M，18 -> 17 线程交替测量：服务时 512 token 提示的首 token 延迟 628 -> 568 ms（p50，3 轮；llama-server 为 612）。引擎基准的提示在各自的批次波动范围内变化：Q4_K_M 的 pp128 / pp512 为 909 -> 923 / 933 -> 922 tok/s，Q8_0 为 1107 -> 1122 / 1173 -> 1128（3-4 轮）；更早一次 4 轮测量为 Q4_K_M 812 -> 893 / 893 -> 899（去掉一轮与 Spotlight 同时运行的数据后 pp128 为 824）、Q8_0 1149 -> 1170 / 1115 -> 1170。Q4_K_M 的 pp512 在 12 / 14 / 16 / 18 线程下为 667 / 763 / 881 / 874 tok/s | 在同时有性能核与能效核的 Apple 平台上（`hw.perflevel0` / `hw.perflevel1`；只在 macOS 上测量过）：全部物理核减一（`hw.physicalcpu` - 1，M5 Pro 上为 17）；其他平台取全部物理核（Apple 平台上为 `hw.physicalcpu`） | 未注册 | 否 |
| `TS_GGML_CPU_DECODE_THREADS` | `ggml_cpu` 后端 | 解码线程池的宽度：权重乘法最多读取 4 行激活的步骤（一个序列的一个 token，或一步里几个序列的 token）在一个独立的常驻线程池上运行，此时提示线程池休眠。解码一步把每个权重读一遍，并在几百个小节点处停在每个线程都必须到达的屏障上，因此一个被调度走的工作线程就会拖住整步：每个核都放一个工作线程时，宿主自己的线程会从线程池手里抢走核。LFM3-1.7B tg128 在深度 0 / 4096：Q4_K_M 在 10 线程下 166.6 / 139.6 tok/s，12 线程 157.3 / 134.4，14 线程 166.2 / 143.7，16 线程 168.6 / 147.6，18 线程 124.5 / 128.4；Q4_0 与 Q8_0 在 16 线程时都在各自最佳值的 4 % 以内 | 在同时有性能核与能效核的 Apple 平台上（`hw.perflevel0` / `hw.perflevel1`；只在 macOS 上测量过）：全部物理核减二（M5 Pro 上为 16）；其他平台与提示线程池相同；只设置了 `TS_GGML_CPU_THREADS` 时取该值 | 未注册 | 否 |
| `TS_GGML_CPU_REPACK` | `ggml_cpu` 后端 | `0` 让量化权重保持 GGUF 布局；`1` 在默认关闭的平台上开启重排。图中只作为乘法权重被读取（对 F32 行做 MUL_MAT，整体读取或按 8 行对齐的行块读取）、且属于 ggml-cpu 可重排类型（Q4_0、Q4_K、Q5_K、Q6_K、Q8_0、IQ4_NL、MXFP4）的权重，会被复制一次到 ggml-cpu 的 `CPU_REPACK` 缓冲类型中——即它交错排列的 i8mm / dotprod GEMM 与 GEMV 布局，也就是 llama.cpp 加载权重时使用的布局——之后读取它的每个图都绑定这份副本；以其他方式读取的权重（按行收集、复制）在那个图中仍使用自己的字节。副本是与这些权重同样大小的匿名内存（LFM3-1.7B Q4_K_M 为 1.04 GB，首步时用 18 个线程约 90 ms 完成），文件的映射页随之变冷。它让提示吞吐大约翻倍（LFM3-1.7B Q4_K_M 在 18 线程下 pp512：462 -> 874 tok/s；Q8_0 与 Q4_0 类似），单序列解码保持原样。无法分配或绑定副本的权重保持 GGUF 布局，并打印一次警告指明该权重。默认只在实测过的 ARM64 上开启 | ARM64（Apple Silicon、ARM64 Linux 与 Windows）上开启，其他平台关闭 | 未注册 | 否 |

## 矩阵外的通用运行时开关

这些变量是真实运行时开关，但目前未注册到 `EnvVarMatrix.All`，也不在默认
TestMatrix 配置中 sweep。

| 环境变量 | 适用范围 | 功能影响 | 运行时 baseline | Sweep 值 | 默认 sweep |
|---|---|---|---|---|---|
| `TENSORSHARP_UPLOAD_DIR` | `TensorSharp.Server` | 上传媒体与抽取出的视频帧所在目录；不可变部署时设为应用目录之外的绝对路径 | 服务端二进制旁的 `uploads` | 未注册 | 否 |
| `TS_UPLOAD_MAX_MB` / `TS_UPLOAD_QUOTA_MB` / `TS_UPLOAD_TTL_HOURS` | `TensorSharp.Server`（也可用 `--upload-max-mb`、`--upload-quota-mb`、`--upload-ttl-hours`） | 客户端上传的单文件上限（超过返回 HTTP 413）、上传目录的总预算（用尽时返回 HTTP 507），以及该目录中文件被删除前的存留时长。Jev 内联图片同样受这些限制约束 | `500` / 关 / 关 | 未注册 | 否 |
| `TS_LORAS_DIR` | `TensorSharp.Server`（也可用 `--loras-dir`，命令行优先） | 文本模型 LoRA 适配器目录（llama.cpp 的 `.gguf` 适配器，或张量名为 `<tensor>.lora_a` / `.lora_b` 的 `.safetensors`）。顶层的每个适配器都在启动时、模型加载之后加载；`POST /v1/loras` 可以再加载，但只能从该目录内、以相对路径给出；最多同时保留 32 个。不是已存在目录的路径会导致启动失败。空值视为未设置；嵌入服务忽略它 | 未设置（没有适配器；`POST /v1/loras` 返回 403） | 未注册 | 否 |
| `TENSORSHARP_PREFIX_CACHE_DIR` | `TensorSharp.Server` | 共享前缀检查点文件的根目录，使重启后不必再为共享提示做 prefill；每个模型有自己的 `<模型文件名>-<哈希>` 子目录，最多两个文件。`--no-prefix-cache` 关闭持久化。TensorAgent 把自己的检查点放在应用缓存目录下；CLI 只在内存中保留检查点 | 服务端二进制旁的 `prefix-cache` | 未注册 | 否 |
| `TS_GEMMA4_AUDIO_GGML_CUDA_PEDANTIC` | `ggml_cuda` 上的 Gemma 4 / EmbeddingGemma 2 音频图（进程启动时读取） | 未设置：conformer、注意力、深度卷积与 SSCP 图的 F32 矩阵乘在 TensorSharp 自有的 pedantic cuBLAS 句柄上计算。ggml-cuda 自己的句柄使用 TF32 tensor-op 数学模式，曾使 conformer 固件偏离双精度参照 5.8e-4。Q8_0 投影仍用 ggml 整数内核。`1` 另把 Q8_0 投影换成稠密 F32 投影（EmbeddingGemma 2 已验证的默认）。`0` 保留 ggml 的 TF32 cuBLAS 乘法，并关闭 EmbeddingGemma 2 的已验证 F32 策略 | pedantic F32 乘法 | 未注册 | 否 |
| `TS_H3_CUDA_F32_PRODUCTS` | `ggml_cuda` 上的 MiniMax-H3 DiT 前向（每个图读取） | `1`：DiT 前向的权重矩阵乘（F32/F16/BF16 权重与 LoRA 插件因子，含其行视图）改在 TensorSharp 自有的 pedantic cuBLAS 句柄上以 F32 GEMM 计算，而不用 ggml-cuda 的 TF32 张量核 cuBLAS；量化权重保留其内核，注意力自身的乘法保留 ggml 的。在全 F32 的 LoRA 一致性夹具上，原生步对直接 CPU 路径的底噪由 6.08e-4 降到 8.07e-6（只改 LoRA 乘法时仍为 6.08e-4）。没有 F32 路径的乘法、或无法创建句柄的设备，会在 stderr 上点名一次并在 ggml-cuda 上运行。真实检查点上的开销未测 | 未设置（ggml-cuda 的 TF32/BF16 乘法） | 未注册 | 否 |
| `TS_CONTEXT_COMPACTION` | `TensorSharp.Server` 聊天端点与 CLI 的交互式聊天（也可用 `--context-compaction`，后者优先） | 对话超出上下文窗口时的处理：`summarize` 让模型为最早的一部分写交接摘要（按对话缓存，后续请求复用它及其 KV 前缀）；`drop` 直接删除最早的轮次，不留记录。无效值会让服务器或 CLI 在启动时报错 | `summarize` | 未注册 | 否 |
| `TS_MCP` | `TensorSharp.Server`、`TensorSharp.Cli`（也可用 `--mcp`，后者优先；`--embeddings` 时忽略） | 要启动的内置 MCP 目录服务器 id，逗号分隔（如 `fetch,time`）；见 [mcp.md（英文）](mcp.md#the-built-in-catalog)。`TensorSharp.Cli --list-mcp` 会打印这些 id。 | 未设置（不启动目录服务器） | 未注册 | 否 |
| `TS_MCP_CONFIG` | `TensorSharp.Server`、`TensorSharp.Cli`（也可用 `--mcp-config`，后者优先；`--embeddings` 时忽略） | MCP 服务器（`mcpServers`）的 JSON 文件，其工具与主机自带工具一起提供给模型，名为 `mcp__<server>__<tool>`；见 [mcp.md（英文）](mcp.md)。文件格式错误会阻止启动 | 未设置（无 MCP 服务器） | 未注册 | 否 |
| `TS_NO_MULTI_AGENT` | `TensorSharp.Server` 聊天端点 | 取 `0` 以外的任何值都会关闭子代理委派，等同 `--no-multi-agent` | 未设置（委派开启） | 未注册 | 否 |
| `TS_THINKING_BUDGET` | 开启思考的聊天轮次（`TensorSharp.Server` 与交互式 CLI） | 思考块最多可用的 token 数。有训练过的闭合 token 的系列（DeepSeek V4.1、Nemotron 3.5 / Omni、Qwen 3.5-3.8、GLM 5.x）随后闭合思考，并在 `max_tokens` 内作答；Qwen 和 GLM 会先写入 Qwen 的交接句。其他系列以结束原因 `thinking_budget` 停止该轮。无论上限如何，有闭合 token 的系列在模型于思考中抽到停止 token，或思考重复模板行时（`ReasoningLoopDetector`，32 行），都会闭合思考而不是结束该轮；仍以只有思考、没有答案结束的轮次报告 `thinking_budget`（issue #338）。`0` 只取消上限 | 请求（或 `--max-tokens`）设置了不小于 512 的 `max_tokens` 时为其 75%，否则无（请求自己的 `thinking.budget_tokens` 会调低它）：答案保留四分之一，因此客户端的推理会在其 `max_tokens` 之前停止；没有输出上限的请求（只受上下文窗口约束）无此上限 | 未注册 | 否 |
| `TS_JEV_MAX_BODY_MB` / `TS_JEV_MAX_CANVAS` / `TS_JEV_MAX_PENDING` | `POST /v1/systemone`（Jev，DiffusionGemma） | 请求体上限（MiB，1-64）、每个问题分块的答案 canvas 宽度（token，8-4096，同时受检查点限制），以及同时可接纳的请求数（1-1024），超出后端点返回 HTTP 529。超出范围的值会报错而不是被截断 | `8` / `64` / `32` | 未注册 | 否 |
| `TS_NEMOTRON_AUDIO_MMPROJ` | 带 `--mmproj` 的 Nemotron-H | 改从该音频配套 GGUF（NVIDIA `sound_encoder.*` / `sound_projection.*` 张量）而不是 `--mmproj` 文件加载 Parakeet 音频塔，从而可以同时使用视觉 mmproj 与音频配套文件。除非该文件的张量校验通过，音频仍被拒绝（HTTP 400）；见 `docs/models/nemotron_zh-cn.md` §4.7 | 未设置（`--mmproj` 含这些张量时从中读取音频塔） | 未注册 | 否 |
| `TS_PDF_MAX_PAGES` | PDF 文档输入（CLI `--pdf`、服务端 `/api/upload`） | 文本提取与页面图像渲染读取的 PDF 页数上限 | `0`（全部页面） | 未注册 | 否 |
| `TS_GGUF_PREFAULT` / `TS_GGUF_PREFAULT_THREADS` / `TS_GGUF_PREFAULT_RESIDENT` | 通过 `GgufReader` 加载模型 | `PREFAULT=0` 跳过并行页缓存预热。所有分片所选张量总量共享进程内存预算一半的上限，跳过 Qwen 的稀疏 PLE 表。所选张量超过上限时，模型仍可预热加载时立即读取的子集：默认是路由专家（`*_exps*`）以外的全部张量，比内存大的 MoE 之后只读取其中一部分专家（geesefs 上的 Qwen3.8-Flash-Next：3.7 GiB 用 13 秒，原先是 137 秒的串行缺页）。所有读取都经过每个文件 32 个句柄的池，在读取任何张量数据之前打开一次，并在文件生命周期内保留：geesefs 这类 FUSE 挂载每次 `open()` 都会丢弃该文件的全部页缓存。读取线程数不随 CPU 配额变化（它们主要在等存储）；`THREADS` 最多 32。Linux 检查页驻留状态，避免复制已缓存的数据；`RESIDENT=0` 强制读取，供 A/B 测量。其他平台常规读取所选范围，iOS/tvOS 跳过预热。该预算不代表当前主机空闲内存。 | 开，32，开启驻留检查 | 未注册 | 否 |
| `TS_DUMP_LOGITS` | 所有模型、所有后端，CLI 与服务端 | 把**决定第一个生成 token 的 logits** 以原始 float32（小端）写入该路径，每个进程只写一次：即**整个提示词处理完之后的最后一行**，不论提示词走的是哪条路径——一次前向还是分成多块（前缀缓存检查点、递归块边界、分块上限）、逐序列 / fused / 批量 prefill、`--tp` / `--layer-split`、模型自带的引擎（q4e、GLM 等），还是 CLI `--benchmark`（`Forward`，或带 `--bench-chunked` 时的 `ForwardRefill`）。它在引擎为请求采样第一个 token 的地方取得（以及 benchmark / `--test` 的提示词前向之后），因此**绝不会**是预热前向、decode 前向或预热请求：在预热中提交的请求（`--warmup-runs`、服务端与 TensorAgent 的前缀缓存预热、各 benchmark 的预热轮）在整个生命周期内都被排除——即使被取消的预热仍留在引擎里也一样——而与预热同时提交的真实请求不受影响。并发请求时，最先采样的那个请求会被导出，因此请用单请求的运行来对比。旁边的 `<路径>.json` 记录向量的 SHA-256、提示词长度与 token id 指纹、媒体片段数量与 LoRA 适配器（不对媒体**内容**做指纹）、前缀缓存复用量、每一次 prefill 前向所属的调度计划路径（只是标签而非实际执行的内核；CLI 的直接循环对整段提示词只记一步，因此不要据此断言前向次数），以及第一个 token。进程启动时（CLI 启动、每个推理引擎创建时）会删掉这两个文件，因此没跑到第一个 token 的运行不会留下旧文件。`eng/validation/compare-parallel-logits.py` 会拒绝比较：sidecar 指向不同提示词、媒体数量或适配器的两个向量；与旁边向量不符的 sidecar（过期 sidecar：哈希、长度或 argmax 不一致）；无法解析的 sidecar；加 `--require-sidecar` 时也拒绝没有 sidecar 的向量。（此前导出的是第一次非预热的 `ModelBase.Forward`：只要提示词用了不止一次前向，它就是提示词的**某一块**——若提示词根本不经过 `Forward`，则是第一步 decode——两种配置可能比较的是不同的计算。）这样就能用 logit 向量而不是生成文本来比较两个后端——贪心解码会把一次几乎打平的比分变成一句明显不同的话。DiffusionGemma 不写（没有自回归的第一个 token） | 未设置（不导出） | 未注册 | 否 |
| `TS_CUDA_QMM_F16GEMM_MIN_ROWS` | 直连 `cuda` 后端 | 激活行数达到该阈值的量化矩阵乘会把权重一次性反量化为 F16 并走张量核心 cuBLAS GEMM（ggml 风格的 prefill 路线），替代分块量化内核 | `32` | 未注册 | 否 |
| `TS_CUDA_QMM_F16GEMM_MAX_MB` | 直连 `cuda` 后端 | F16 权重暂存区上限（MB）；超过上限的权重（如 LM head）继续使用量化内核 | `768` | 未注册 | 否 |
| `TS_CUDA_Q80_VEC_MIN_OUT` | 直连 `cuda` 后端 | Q8_0 dp4a 矩阵-向量乘的最小输出宽度（诊断开关） | `0` | 未注册 | 否 |
| `TS_CUDA_Q80_MMQ_MAX_ROWS` | 直连 `cuda` 后端 | 激活行数在 32 到该值之间的 Q8_0 矩阵乘直接在原始 Q8_0 块上执行 int8 张量核心 GEMM（mma.m16n8k32，ggml MMQ 风格）；超过该值后 F16 GEMM 路线更优（MMQ 的权重扫描次数随 ceil(rows/128) 增长） | `512` | 未注册 | 否 |
| `TS_CUDA_PREFILL_GRAPH_MAX` | 直连 `cuda` 后端 | 缓存的 prefill + decode CUDA graph 数量（LRU 淘汰；每个 graph 固定持有其捕获时使用的内存池块）。Qwen 3.5 / 3.6 纯文本 prefill 与 decode 会把逐算子层循环捕获为 graph 并重放（结果逐位一致；捕获失败时回退普通路径） | `4` | 未注册 | 否 |
| `TS_CUDA_PREFILL_GRAPH_LOG` | 直连 `cuda` 后端 | 打印 graph 捕获/重放/中止事件（`1`） | 关闭 | 未注册 | 否 |
| `TENSORSHARP_CUDA_POOL_LARGE_MB` | 直连 `cuda` 后端 | 全局大块（≥ 2 MB）显存缓存预算；让 prefill 级激活保持池化，避免每层重复 cuMemAlloc/cuMemFree（每次释放都会同步设备）。归还的块若会超出该预算，先把工作已不再使用的缓存大块交还驱动（只在自它的尺寸上次使用以来未被使用过的尺寸中、按最久未用优先，从不动与它同尺寸的块；在设备上录制 CUDA graph 期间及 graph 接管其块之前不这样做），再缓存该块；否则，以及大于预算的块，直接交还驱动 | 显存的四分之一，至少 `1024` | 未注册 | 否 |
| `TENSORSHARP_CUDA_POOL_MIN_FREE_MB` | 直连 `cuda` 后端 | 分配器块缓存要留出的空闲显存（MB）。低于该值时，归还的块会先把工作已不再使用的缓存大块交还驱动（最久未用的尺寸优先，从不动与它同尺寸的块），若由此恢复了这么多空闲显存就缓存该块；否则把它交还驱动。在设备上录制 CUDA graph 期间及 graph 接管其块之前，不会以这种方式交还任何缓存块。分配发现设备已满时，先按最久未用顺序交还缓存大块，直到分配量、64 MB 与该保留量都空出，再交还缓存的小块。仍不够时，它会向该设备上的模型索要内存（单 GPU 上挂接了前缀缓存的共享解码运行时；只在运行其步骤的线程上、且不在录制 CUDA graph 时）：已结束请求池中的 slot、保留的 slot 留着的验证窗口缓冲区，然后是前缀缓存保留的已结束会话（最旧的先释放），这些会话下一轮会重新 prefill（stderr 会打印一行说明释放了几个）。只有这些都不够时，才执行完整 GC 并清空整个缓存（每个进程警告一次）。`0` 关闭保留：归还的块在缓存预算内总被缓存，设备已满时只释放分配量加 64 MB | `256` | 未注册 | 否 |
| `TENSORSHARP_CUDA_DEVICE_BUDGET_MB` | 直连 `cuda` 后端 | 分配器与模型容量检查可使用的显存（MB）：其总量至多为该值，空闲量至多为该值减去整个设备的已用量（NVML 能识别该设备时取 NVML 的读数，否则取 cuMemGetInfo 的）。池的大块缓存预算、模型的预留余量（1/32，至少 1 GB）以及每次 slot、检查点和拷贝的容量检查都由它推出。会超出该值的分配会先交还缓存的大块、缓存的小块，再交还该设备上模型可释放的内存（与遇到显存不足错误时相同）；仍不够时照常分配。未设置时自动读取独占显存：NVML（nvml.dll / libnvidia-ml.so.1，存在时才加载）约束 cuMemGetInfo——在 Windows（WDDM）上后者的总量包含共享系统内存，空闲量只计调用进程自己；在 Windows 上，会超出独占显存的分配也会这样先交还内存，而不是溢出到共享内存（已无可交还时警告一次）。在 Linux 上，除非设置了该值，这一保护不启用：那里设备满时分配会直接失败，显存不足回收流程照旧运行。缺少 NVML（Windows 上会有警告）或设备与其他进程共用时，可设为略低于独占显存；这是唯一的写法（没有 CLI 或服务器参数） | 未设置（设备的独占显存） | 未注册 | 否 |
| `TENSORSHARP_CUDA_NVML` | 直连 `cuda` 后端 | `0` 不加载 NVML：容量检查只读取 cuMemGetInfo（设置了 `TENSORSHARP_CUDA_DEVICE_BUDGET_MB` 时再受其约束） | 未设置（存在 NVML 时使用） | 未注册 | 否 |
| `TS_CUDA_PROFILE` | 直连 `cuda` 后端 | 退出时打印 CPU 回退算子与主机↔设备同步计数（`1`），含调用点归因（`2`） | 关闭 | 未注册 | 否 |
| 无：仅 `--nvfp4-prompt-activations fp4\|q8` | CC 12.x GPU 上的 NVFP4 模型：`--backend cuda`（每个模型族）与 `ggml_cuda`（共享解码运行时上的模型族，也包括其 MXFP4 矩阵乘），CLI 与服务器 | prompt 行 NVFP4 矩阵乘（在 `ggml_cuda` 上也包括 MXFP4 矩阵乘）的激活：`fp4` 在 FP4 Tensor Core 上以 W4A4 运行，`q8` 以 8 位激活按 W4A8 运行（与 decode 行相同）。每个模型在加载时读取；其他情况下 `q8` 会记录它不起作用。若设置了 ggml 自己的 `GGML_CUDA_MMQ_PREC`（`q4` / `q8`），它会在 `ggml_cuda` 上对整个进程覆盖这一选择 | `fp4` | 未注册 | 否 |

## 矩阵外的知识库配置

这些宿主设置不在 TestMatrix 中注册或扫描；它们配置[个人知识库](knowledge-system_zh-cn.md)，
不改变聊天模型的数值后端。启动宿主前设置；提取器或嵌入身份变化时需重新索引。
独立服务端通过 `TS_KNOWLEDGE_DIRECTORY` 启用；TensorAgent 使用自己的持久化资料库目录。

| 环境变量 | 适用范围 | 功能影响 | 默认值 | 扫描值 | 默认扫描 |
|---|---|---|---|---|---|
| `TS_KNOWLEDGE_DIRECTORY` | 独立服务端 | 启用本地资料库与 `/api/knowledge`；聊天仍显式选择 `knowledgeCollections` | 未设置（关闭） | 未注册 | 否 |
| `TS_KNOWLEDGE_EMBEDDING_MODEL` | 知识运行时 | 独立于聊天模型的本地句向量 GGUF | 未设置（仅 BM25） | 未注册 | 否 |
| `TS_KNOWLEDGE_EMBEDDING_BACKEND` | 知识编码器 | 编码器后端 | `CPU` | 未注册 | 否 |
| `TS_KNOWLEDGE_QUERY_PREFIX` / `TS_KNOWLEDGE_DOCUMENT_PREFIX` | 知识编码器 | 模型要求的前缀；更改会改变向量空间身份 | 均为空 | 未注册 | 否 |
| `TS_KNOWLEDGE_RERANK` | 已选知识的聊天 | `0` 关闭一次有界模型相关性排序；无效输出或超时保留检索顺序 | 有聊天模型且至少三个候选时启用 | 未注册 | 否 |
| `TS_KNOWLEDGE_PDF_OCR` | PDF 知识提取 | `auto`、`apple`、`tesseract` 或 `none`；`none` 保留可选择文本 | `auto` | 未注册 | 否 |
| `TS_KNOWLEDGE_PDFTOPPM_PATH` / `TS_KNOWLEDGE_TESSERACT_PATH` | 可移植 PDF OCR | 显式工具绝对路径；退出 TensorAgent 托管安装 | 查找本地工具或使用提供的托管安装器 | 未注册 | 否 |
| `TS_KNOWLEDGE_TESSDATA_DIRECTORY` | 可移植 PDF OCR | 显式语言数据目录；退出托管安装 | 提取器配置 | 未注册 | 否 |
| `TS_KNOWLEDGE_OCR_LANGUAGES` | 可移植 PDF OCR | 已安装的 Tesseract 语言名 | 托管 `eng+chi_sim`，可选 `eng+chi_tra` | 未注册 | 否 |

独立 Windows/Linux 宿主需要已安装工具或显式提供 `PdfOcrProvisioner`；
仅设置 `auto` 不会准备 TensorAgent 的私有 OCR 运行时。
平台、媒体模型与验证限制见[知识库指南](knowledge-system_zh-cn.md)。

## 功能覆盖

功能目录位于
[`TensorSharp.TestMatrix/Matrix/FeatureCatalog.cs`](../TensorSharp.TestMatrix/Matrix/FeatureCatalog.cs)。
当前功能集合如下：

| 功能 | 驱动方式 | 能力门控 |
|---|---|---|
| `pp512` | `--benchmark --bench-prefill 512 --bench-decode 0` | 所有模型 |
| `pp2048` | `--benchmark --bench-prefill 2048 --bench-decode 0` | 所有模型 |
| `tg128` | `--benchmark --bench-prefill 32 --bench-decode 128` | 所有模型 |
| `short_text` | `--input prompts/short_text.txt --max-tokens 64` | 所有模型 |
| `long_text` | `--input prompts/long_text.txt --max-tokens 64` | 所有模型 |
| `uploaded_text` | `--input prompts/upload_text.txt --max-tokens 64` | 所有模型 |
| `multi_turn` | `--multi-turn-jsonl multi_turn/three_turn.jsonl` | 所有模型 |
| `tools` | `--tools tools/weather_tools.json` | 矩阵能力标记为支持工具调用的模型 |
| `thinking` | `--think` | 矩阵能力标记为支持思维链的模型 |
| `image` | `--image media/apple.png --mmproj ...` | 图像模型且有 mmproj |
| `audio` | `--audio media/sample.mp3 --mmproj ...` | 音频模型且有 mmproj |
| `video` | `--video media/sample.mp4 --mmproj ...` | 视频模型且有 mmproj |

默认语义检查刻意保持较弱，用于捕获灾难性回归。相关功能会检查 `blue`、
`paged`、`08:01:12`、`alex` + `teal`、`get_current_weather` + `tokyo`、
`10:38` 与 `apple`。音频与视频没有默认期望子串，因为样例媒体由运行环境提供。

## 过滤规则

运行前会过滤组合爆炸：

1. 后端可用性：CUDA 与 Vulkan 后端在 macOS 跳过（macOS 上的 GPU 后端是 Metal）；MLX 需要 Apple Silicon；GGML Metal 需要 macOS。
2. 模型能力：当发现或配置的模型不支持图像 / 音频 / 视频 / 工具 / 思维链时，对应功能跳过。
3. 投影器可用性：多模态功能需要 mmproj 路径。
4. 环境变量适用性：每个 `EnvVarSpec.AppliesTo` 决定该变量是否对当前 `(model, backend, feature)` cell 有意义。

## 更新矩阵

新增高影响环境变量时：

1. 在 [`TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs`](../TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs) 注册一个 `EnvVarSpec`。
2. 如果它应进入默认 sweep，把它加入
   [`Defaults/matrix-config.json`](../TensorSharp.TestMatrix/Defaults/matrix-config.json)
   的 `default_env_vars`。
3. 更新本文和英文版本中的对应行。
4. 如果该变量改变功能适用性，同步更新
   [`FeatureCatalog.cs`](../TensorSharp.TestMatrix/Matrix/FeatureCatalog.cs)
   或模型发现的能力推断。
