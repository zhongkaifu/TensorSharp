# 统一运行时与 Tensor Executors 架构改进：实施记录（第一轮、第二轮）

**日期：** 2026-11-28
**基线：** `main` @ `75e17d9`（含 2026-11-28 合并的多 GPU layer split / TP 更新）
**分支：** `claude/sleepy-heisenberg-pqokd1`
**对应计划：** 《TensorSharp 统一运行时与 Tensor Executors 架构改进设计及实施计划》（2026-11-28），D01–D09

本文记录该计划首轮的实际实施内容、每项设计（D01–D09）的结论（完成 / 部分完成 / 延期）与理由，以及验证覆盖范围和限制。
计划第八节建议的首轮交付是 D01、D03、D04；第一轮完成了这三项，并完成了 D02 的资源所有者层及其首批迁移。第二轮（第 6 节）实现了第一轮延期的 D05–D09 的首个切片，并逐项写明未做的部分及其原因。

---

## 1. 结论一览

| 设计 | 优先级 | 结论 | 本轮交付 |
|---|---|---|---|
| D01 统一执行契约独立成立 | P0 | **完成** | `ISequenceStateStore`；`EngineServability`；统一 step 的状态绑定（契约绑定 + 旧接口适配器）；按契约释放；V4.1 native slot 由声明决定；`ExecutionPlanner.PlanAdmission` |
| D02 资源生命周期由所有者管理 | P0/P1 | **部分完成** | `DeviceResidency` / `ResidentTensorLease`；CUDA/MLX 注册常驻权重释放器；`NetworkWeights`、LFM3（depthformer、codec decoder、audio encoder）、LTX 2.5、MiniMax-H3 的释放迁移；扩散家族的阶段交接操作（池 trim、scratch、host range、按 rank 失效、workspace）由 backend 注册，Qwen-Image、MiniMax-H3(-Image)、LTX 2.5、Wan、direct 层迁移 |
| D03 Graph 协议单一来源 | P0 | **完成** | `graph-ops.json` + `eng/graph-schema` 生成器；C#/C++ 三份定义生成；建图期结构校验；ABI hash 握手；slot 常量与 typed emitter |
| D04 配置作用域与生效时机 | P0 | **完成（核心路径）** | step 级 `ExecutionOptionsSource`；模型级 `MoeCpuOffloadPolicy`、`ModelPlacementOptions`、holder pool 快照，以及 diffusion 家族的 `DiffusionLoadOptions`（伴随文件、LoRA、画布与 edit noise 默认值）；进程级 `ProcessSettings` 冲突报告（含 `TS_DIFFUSION_PRODUCTS`）；CLI/Server 不再通过环境变量传递 TP/layer split 与 diffusion 伴随文件 |
| D05 BackendSession | P1 | **部分完成（managed 层）** | `BackendSession`（引用计数，最后一个所有者退役）+ `IBackendSessionProvider` 注册表；`ModelBase` 构造不再按后端分支创建 allocator/context/TP group；`ModelBase.Create(path, session)` 让多个模型共享一个 session；layer-split 的 stage allocator 由 provider 创建、随 session 退役。native 全局状态未改为 session handle |
| D06 共享 decoder 组件化 / 权重描述 | P1 | **部分完成（权重描述）** | `WeightShardSpec`/`WeightShardPlan`：角色、层、切分轴、存储形式、融合分段、复制规则；`ShardForMesh` 先描述再执行；Gemma 4 与 Qwen 3.5 dense/MoE 验证。decoder 内部状态的组件拆分未做 |
| D07 数学语义与后端策略分离 | P1 | **部分完成** | `ResolvedLoadPlan`：一次加载一个决策（placement 模式、度数、expert offload active/inert/off）及按来源区分的证据；`GraphRunContext`（不可变 run context）；diffusion 的 wide-token 调优迁出 Core IR（IR 只携带 `GraphWideTokenProfile` 键，GGML 后端的 `GgmlWideTokenLowering` 负责映射到原生路由）；safetensors 加载与 GGUF 同走 resolved load plan。Qwen-Image 在 `ggml_cuda` 上与基线逐像素相同（第 9 节）。精度约束机制未做 |
| D08 TP×PP 原生子通信组 | P1 | **部分完成（direct CUDA）** | `ISubgroupCapableGroup`；direct CUDA 的 stage 子通信组（P2P communicator 子集）；`DeviceMesh` 记录每个 stage 的规约路径与计数器；direct CUDA TP 组按 placement 的设备列表建立。2 GPU 的子组测试在 2×A40 上通过；3/4 GPU 的子组与 2×2 hybrid 仍未在硬件上运行；GGML native 子通信组未做 |
| D09 多模态扩展边界与 workload 基础设施 | P1/P2 | **完成（首个切片）** | `IMultimodalPromptContext`：家族通过公共上下文展开 prompt；10 个家族（含 main 新增的 Inkling 2）的展开代码在各自目录；`ModelMultimodalInjector` 不再引用任何家族类型，由编译产物级的边界测试保证；图像与视频 job 共用 `MediaJobTurn`（取消到达 pipeline、图像 job 参与退役与 GPU 锁） |

---

## 2. D03：Graph 协议单一来源（完成）

**问题。** `GraphOp`（Core）、`GgmlGraphOp`（GGML managed bridge）、`TsgGraphOp`（native）三处手工同步；参数位置（`ip[3]`、`fp[2]`）在 managed executor、native builder 和各家族 emitter 中各自解释；参数缺失只在 executor 读越界时暴露。

**实现。**

- 唯一定义：[`TensorSharp.Core/Graph/Schema/graph-ops.json`](../../TensorSharp.Core/Graph/Schema/graph-ops.json)。每个 op 记录 code、名称、native 名称、操作数列表（可选项以 `?` 标记、可变尾部给出上限）、`ip`/`fp` 槽位（`Name=default`）及必需个数，以及文档。
- 生成器：[`eng/graph-schema`](../../eng/graph-schema/README.md)（`dotnet run --project eng/graph-schema`，`-- --check` 只检查）。生成：
  - `TensorSharp.Core/Graph/GraphOp.g.cs`：`GraphOp`、`GraphOpSchema`（结构表、`Check`/`Validate`、`Hash`、`Version`）、`GraphOpParams`（槽位常量与默认值）、`GraphOpEmit`（`IGraphOpEmitter` 上的 typed emitter）。
  - `TensorSharp.Backends.GGML/GgmlGraphOp.g.cs`：`GgmlGraphOp`。
  - `TensorSharp.GGML.Native/tsg_graph_ops.g.h`：`TsgGraphOp`、`signature()`/`check()`、`kHash`/`kVersion`、`slots::<op>::IP_*`/`FP_*`/`SRC_*`。
- 结构校验在建图时进行：`GraphProgramBuilder.Op`（记录与 hash-only 两种模式）和 native `TSGgml_GraphOp` 都按同一张表拒绝操作数或参数个数不符的 op。运行时表示仍是紧凑的整数/浮点数组，没有新增每 token 的对象分配或动态派发（每个 op 一次数组下标查表）。
- ABI 握手：native 导出 `TSGgml_GraphSchemaHash`/`TSGgml_GraphSchemaVersion`；GGML backend 初始化（`GgmlNative.EnsureAvailable`）和每个 `GgmlGraph` 构造前比较 managed/native 的 hash，不一致或旧库缺少该导出时报告需要重新构建 `TensorSharp.GGML.Native`。两个新导出已加入 TensorAgent Release 链接清单。
- 迁移：native builder 与 `TensorGraphExecutor` 中 RoPE、RoPE multi、flash attention、view、KV window 的参数读取改用槽位常量；共享 decoder 的 RoPE/KV window emitter 与 `GraphEmitter.FlashAttention` 改用 typed emitter，产生的 `ip`/`fp` 与原手写版本逐字节相同（签名不变，计划缓存不受影响）。

**验证。** `GraphOpSchemaTests`：生成文件与 schema 一致（过期即失败）、hash 只覆盖结构不覆盖文档、schema 自身的一致性检查、建图期拒绝、native 拒绝、typed emitter 与手写 op 的 program 与签名逐字节一致、native/managed 握手。全量 CPU 测试与 A40 实模型 A/B 见第 8 节。

---

## 3. D01：统一执行契约独立成立（完成）

**问题。** 只实现 `IUnifiedBatchModel` 的模型无法被 host 接入（`InferenceEngineHost` 只接受 snapshot 或 `IBatchedPagedModel`）；统一 step 中把模型转换为 `IBatchedPagedModel` 去绑定 holder、`RestorePrimaryCache()`；请求状态通过旧的 `OnSequenceReleased` 释放；`StandardDecoderModel.SupportsUnifiedBatching` 沿用旧能力；`PrefixCacheCoordinator.PredictRoute()` 重新读配置并检查接口；InferenceEngine 用架构名 `deepseek41` 识别 native slot。

**实现。**

| 契约 | 职责 | 位置 |
|---|---|---|
| 执行能力 | `IUnifiedBatchModel`：batched forward、greedy/row IO、media | `TensorSharp.Runtime/Scheduling/IUnifiedBatchModel.cs` |
| 序列状态存储 | `ISequenceStateStore`：`EnsureSequenceSlot`（创建/预留/增长）、`HasSequenceState`、`TryRewindSequenceState`、`ReleaseSequenceState`、`StateStorage`（slots / native slots） | `ISequenceStateStore.cs`；`IUnifiedBatchModel : ISequenceStateStore` |
| 状态复用能力（可选） | `IPrefixCacheModel`（copy/donate/materialize/checkpoint） | 既有 |
| 推测执行能力（可选） | `IBatchedSpeculativeTarget` | 既有 |

- **Host 接入**：`EngineServability.ContractOf/CanServe/RefusalReason` 是所有 host 共用的判断（Unified、BatchedPaged、KvStateSnapshot、None）；`InferenceEngineHost.TryGetEngine` 与 `ChatGenerationPipeline` 的报错改用它。
- **统一 step 的状态绑定**（`BatchExecutor.UnifiedState.cs`）：执行器构造后一次性选定绑定方式——
  - `StoreStateBinding`（只实现新契约的模型）：计划中的回退通过 `TryRewindSequenceState`，回退失败则释放状态并从头重算；没有状态的 live-cache 声明被撤销；`EnsureSequenceSlot` 返回的 token 数少于已计算数时，在该请求自己的 slot 上重新 forward 丢失的尾部（`RecomputeLostTailUnified`），多于时回退。
  - `LegacyHolderBinding`（仍实现 `IBatchedPagedModel` 的模型，即共享 decoder）：保持原 bind → inject（paged block 前缀注入）→ restore 顺序的适配器。
  统一分支本身不再做 `IBatchedPagedModel` 类型转换。
- **释放**：`InferenceEngine` 在模型有状态存储时通过 `ReleaseSequenceState` 释放，否则走旧 hook。
- **共享 decoder**：`SupportsUnifiedBatching` 成为独立能力（`_cacheK != null && LayerSplitGroup == null`），旧的 `SupportsPerSequenceFusedForward` 由它派生；在 slots 上实现状态存储成员。
- **native slot**：`DeepSeek41Model`（已于 DeepSeek 的 S11 阶段随原生引擎删除；V4.1 现在运行于共享 decoder）声明 `UsesNativeSequenceSlots`；引擎读取声明（或 `ISequenceStateStore.StateStorage == NativeSlots`），不再比较架构名。物理 KV 存储与调度预留预算的区别写入 `SequenceStateStorage` 的文档。
- **Admission plan 与 step plan**：`ExecutionPlanner.PlanAdmission` 是唯一的准入路由决策（slot 或 primary、可恢复哪类 end state、miss 时是否改走 batched paged 路由）；`PrefixCacheCoordinator` 的路由预测、构造期 end-state 路由、miss 后重规划和持有状态判断都消费它。step plan 仍按每步的 batch 成员和动态条件变化。

**验证。** `UnifiedContractStandaloneTests`：只实现统一契约（可选 `IPrefixCacheModel`）的 oracle 模型通过提交、并发 batched forward（多个请求同一 forward）、精确前缀复用（与冷启动 greedy 输出一致）、取消、forward 失败、首步前状态丢失后的尾部重算和释放；并通过 `InferenceEngineHost` 创建引擎并运行请求（基线下 host 会拒绝该模型）。`AdmissionPlanTests` 检查所有能力 × 开关组合下，step plan 读取状态的路由与 admission 放置的一致。旧模型经适配器运行：全量测试与 A40 实模型（共享 decoder 的 Gemma 4、Qwen 3.5/3.6）见第 8 节。

**保留。** `IBatchedPagedModel` 仍有消费者（DeepSeek V4/V4.1、GLM-DSA、MiniMax-M3、Muse Spark 以及共享 decoder 的 paged-block 前缀注入），本轮不删除。共享 decoder 内部仍以 primary/active 字段实现 slot 绑定，这是模型内部细节，已不再泄漏到统一分支。

---

## 4. D04：配置的作用域与生效时机（核心路径完成）

| 作用域 | 内容 | 本轮实现 | 生效方式 |
|---|---|---|---|
| Process | 只能初始化一次的原生设置 | `ProcessSettings.Claim/TryClaim`：GGML backend 类型（第二种类型在调用 native 前明确拒绝，说明由谁先初始化）；MLX `MLX_ENABLE_TF32`（首个 MLX allocator 声明实际精度，LTX 2.5 需要不同值时报告冲突）；TP 的 `GGML_CUDA_DISABLE_GRAPHS` 由 loader 按解析后的 placement 在 backend 初始化前设置 | 首次声明即固定；冲突报告 |
| Model instance | TP/layer split/设备列表/多节点；MoE CPU offload；holder pool 上限 | `ModelPlacementOptions`（`ModelBase.Placement`）；`MoeCpuOffloadPolicy`（`ModelBase.MoeOffload`，权重驻留、expert placement 和 FFN 派发都读它）；共享 decoder 的 `_holderPoolMax` | 加载时形成不可变快照；之后修改进程默认值只影响下一次加载 |
| Engine step | `ExecutionOptions`（batched/per-seq 开关、保留与 checkpoint 预算、KV 预留等） | `ExecutionOptionsSource`：每个 step 边界取一份快照（带版本号），该步的 admission、planner、executor 和 prefix cache coordinator 读同一份；`SchedulerConfig.ExecutionOptions` 传入显式配置；`InferenceEngine.UpdateExecutionOptions` 是 step 边界生效的 engine command | 未显式给出时兼容地在 step 边界读取环境变量 |
| Request | sampling、adapter | 既有 | 请求创建时 |

**输入渠道与优先级。** CLI 参数 > 进程环境变量 > 默认值（`ModelParallelismOptions.Parse` 逐项解析，`Placement` 给出结果）。宿主只在入口解析一次：

- CLI：不再调用 `ModelParallelismOptions.ApplyEnvironment()`；`ModelBase.Create(path, backend, placement, tpGroup, draft)` 接收解析结果；交互式 reload 沿用已加载模型的 placement 快照。
- Server.Host：`ServerOptionsBuilder.ResolveModelParallelism` 解析；`ModelService.Placement` 交给每次加载，分布式 group factory 读同一份选项，日志与 OpenTelemetry resource 也读它。`ApplyTensorParallelCliFlags` 保留给仍需写环境变量的集成。
- `ModelBase.Create` 的显式 placement 重载不读取环境变量；旧重载为兼容保留，从环境读取一次后转交新重载（修复了“显式传入 1 无法覆盖环境里的 2”的歧义，宿主改用新重载）。

**行为变化。** MoE offload 与 holder pool 上限在模型加载后不再跟随进程默认值变化（`MiniMaxM3ModelTests.ShouldPrefaultSkipsOnlyOffloadedExperts` 已改为在加载前配置，并断言加载后的修改不影响已加载模型）。

**扩散家族。** Qwen-Image-2.1、MiniMax-H3、MiniMax-H3-Image、LTX 2.5、Wan 的加载期配置是一份不可变快照 `DiffusionLoadOptions`（伴随文件：VAE、text encoder、mmproj、视频 text encoder/VAE/audio VAE/upscaler/diffusion VAE、第二个 DiT、tokenizer 目录、LTX Ingredients LoRA；checkpoint 声明；LoRA 列表；请求默认值：Qwen-Image 默认画布尺寸、edit noise、CPU 内存检查）。宿主一次解析（参数 > 环境变量 > 默认值）：CLI 由 `DiffusionLoadOptions.FromEnvironment()` 加参数得到，Server 由 `ServerOptionsBuilder.ResolveDiffusionLoadOptions` 得到并交给 `ModelService.Diffusion`；与 placement 同路传递（`ModelBase.Create(..., diffusion)` → `ModelCreateContext.Diffusion` → 家族构造函数 → `ModelBase.DiffusionOptions`），模型此后只读快照。未给出时（直接构造、旧 `Create` 重载、无显式选项的 model service）在构造时读一次环境变量。原先每个请求读取的 `TS_QWEN_IMAGE_WIDTH/HEIGHT`、`TS_QWEN21_EDIT_NOISE`、`TS_QWEN_IMAGE_CPU_MEMORY_CHECK`，以及每次打开 text encoder 读取的 `TS_VIDEO_TOKENIZER`、重新挂载时读取的 `TS_LTX25_INGREDIENTS_LORA`，现在加载后修改只影响下一次加载。CLI 与 Server 不再发布这些变量（`ApplyQwenImageCompanionCliFlags` 为仍读变量的集成保留；TensorAgent 仍按目录项发布伴随文件变量，其每次加载读一次）。进程级：native 产品在首个宽乘积时锁定 `TS_DIFFUSION_PRODUCTS`，现为 `ProcessSettings` 声明（宿主发布 `--diffusion-products` 时声明；`ggml_cuda` 上每次扩散加载成功后、首个乘积之前声明 native 实际会运行的值，被拒绝的加载不声明），首个值生效，不同的后续值打印冲突并指明先声明者；变量仍经 `NativeEnvironment` 发布，因为 native 库读取它。`VaeReferenceMath.UseGpuConv/UseFusedGraph21` 原为每个 VAE 构造时覆写的进程静态量（纯 C# `cpu` 与 GGML 后端可在同一进程共存，二者会互相覆盖），改为每个 VAE 在其 encode/decode 期间生效的作用域开关，不是进程设置。详见 `docs/design/diffusion-runtime.md` 3.13 节；测试 `DiffusionConfigurationScopeTests`。

**未迁移（列入后续）。** Server 其余以环境变量为通道的 CLI applier（`--gpu-device`→`TS_GGML_VULKAN_DEVICE`、`--prompt-attention`、`--kv-cache-dtype`、`--spec*`、`TS_SCHED_*` 等）、native 侧直接 `getenv` 的调优项（如 `TS_CPU_MOE_THREADS`）、扩散家族的诊断与调优开关（`TS_H3_*`、`TS_WAN_*`、`TS_VIDEO_READAHEAD` 等）以及 `LayerSplitPlan` 的 driver stage 仍按原方式工作；它们按同一模式迁移即可。

---

## 5. D02：资源所有者层（部分完成）

- [`DeviceResidency`](../../TensorSharp.Core/Graph/DeviceResidency.cs)：backend 在模块加载时注册其常驻权重缓存的释放方式（CUDA、MLX 按 cache key）；模型用 `ReleaseWeightCopies`（常驻权重 + 绑定 host 指针的 executor 副本）、`ReleaseTensor`（先失效再释放）或 `ResidentTensorLease`（释放顺序由 lease 保证、只释放一次）释放自己拥有的资源。不会为查询而创建 executor，也不引入设备同步。
- 迁移：`NetworkWeights.Release`（原先按 CUDA/MLX/其他分支）、LFM3 depthformer/codec decoder/audio encoder、LTX 2.5 denoiser、MiniMax-H3 denoiser 的释放代码不再区分 backend 类型。
- 验证：`DeviceResidencyTests`（路由与顺序的单元测试；`[CudaFact]` 的地址复用测试：权重驻留 → 通过 `DeviceResidency` 释放 → 同一地址写入新值 → 再次上传得到新值）。
- 扩散家族（第三批）：`DeviceResidency` 增加阶段交接时归还给设备的操作，由持有资源的 backend 在其 module initializer 中按 allocator（或 executor）的确切类型注册，模型只对自己持有的 allocator / executor 调用，未注册的类型什么也不做：`ReleaseResidentWeight`（按 cache key 的常驻权重，不问也不建 executor）、`ClearResidentWeights`（direct CUDA `ClearDeviceCache`；MLX 按 device id）、`InvalidateHostCopy`（GGML `InvalidateHostBuffer`）、`ReleaseHostRanges`（GGML `ReleaseHostRanges` + `ResetSharedGraphCaches`）、`ReleaseComputeScratch`（GGML `ReleaseReuseComputeBuffers`）、`TrimPool` / `PoolsDeviceBlocks`（direct CUDA 的 `TrimPool`，其内部先等 stream）、`ClearSharedCache`（MLX 的进程级 buffer cache，`MlxBackend.ClearCache`，不是某个 allocator 的池）、`TrimRecycledHostMemory`（managed CPU 的 `RecyclingCpuAllocator.Trim`）、`Synchronize`（direct CUDA stream）、`ReleaseWorkspaces`（`CudaGraphExecutor.ReleaseDirectWorkspaces`）、`InvalidateOnRank`（GGML ranked executor：取 active rank、设为目标 rank、`Invalidate`、恢复）。三种“池”分开注册，因为各调用点原先只做其中一种（LTX 在 CPU 上不 trim，MiniMax-H3 在 MLX 上不清 cache）。迁移：Qwen-Image denoiser（按 rank 失效、managed 中间结果 trim）、`ReleaseComputeBuffers`、vision tower 的 host 写回失效；MiniMax-H3-Image 与 MiniMax-H3 denoiser 的 `FinishRequest`/trim；MiniMax-H3 family/model 的 scratch 释放；LTX 2.5 `TrimDevicePools`、denoiser workspace、mapped linear；direct 层 `ResidentWeightLease`；Wan pipeline 的阶段交接。每个后端的 native 调用及顺序不变（逐站点对照）。
- 第三批保留的站点：只在 GGML 路径上运行、直接调用自身 ggml 图入口的组件（MiniMax-H3 text encoder / video VAE / audio VAE / vision tower、Wan DiT / text encoder / VAE、`QwenImageVaeGraph`、MiniMax-H3-Image conditioner 的 scratch）没有 allocator 或 executor 可按类型路由，其中 H3 的组件与 `WanTextEncoder` 在 direct 后端上也会调用 `InvalidateHostBuffer`，按 allocator 路由会去掉这些调用；三个 LoRA set 按 `BackendType` 打包、不持有 allocator 或 executor（GGML 上由它们自己调用 `InvalidateHostBuffer` 丢弃因子副本，测试也只按后端类型加载它们；Qwen-Image 的 denoiser 另经自己的 executor 释放），迁移需要把模型的 allocator 传进 `Load`；各家族“在哪些后端于阶段边界释放”的策略门（H3 的 `GgmlCuda`、Wan 的 GGML GPU 后端、H3 denoiser 的 GGML GPU 判断、`Ltx25MappedLinear` 与其 CUDA 计算路线对应的 `IsCuda`）。
- 验证（第三批与 D05 stage allocator，云端容器 4 核 CPU，ggml `v1.1.1` `bb877c0` 未修改，仅 ggml-cpu）：`DeviceResidencyTests` 新增按 allocator / executor 类型路由（替身：顺序、null 与未注册类型什么也不做、不创建 executor）、managed CPU trim（幂等）、GGML 注册（rank 恢复）；`BackendSessionTests` 新增计数 provider 看到模型的 stage 请求、其创建的设备随 session 释放、`Own` 幂等且逆序、内置 provider 与 D05 之前的设备一致，以及一个 2-GPU 的 direct CUDA 测试（本环境跳过）。QwenImage、MiniMaxH3、Ltx25、Wan、AceStep、Diffusion、DeviceResidency、BackendSession、LayerSplit、Residency、Lora、Vae、Denoiser、Placement、Lfm3、Network 过滤：基线 `9fc97fc` 3918 个（3528 通过，0 失败，390 跳过）；变更后 3926 个（3535 通过，0 失败，391 跳过；新增 8 个，其中 1 个 2-GPU 测试跳过）。另跑 Qwen4Exp runtime（含 managed CPU 上的 whole-layer stage）、TextLora、RecyclingCpuAllocator、HostMemory、ResolvedLoadPlan 等 733 个（622 通过，0 失败，111 跳过）。跳过的是 CUDA、Metal、MLX 与真实权重测试，不计为通过；direct CUDA / MLX / GGML-CUDA 路径只经编译与逐站点对照，未在 GPU 上运行。
- 未完成：storage generation、view 借用关系、异步工作与 captured graph 的有效期追踪；其余模型（Gemma 4 vision/audio、embedding encoder、`ModelBase` 权重释放等）的迁移。

---

## 6. 第二轮：D05–D09

### 6.1 D05：BackendSession 与 backend provider（managed 层完成，native session 未做）

- [`BackendSession`](../../TensorSharp.Models/Backends/BackendSession.cs)：一个执行上下文所用的后端资源——rank 0 allocator、TP device group、native context（GGML 上是带内存池的 `GgmlContext`）及其是否由本 session 创建。引用计数：模型构造时取得引用、`Dispose` 时归还；最后一个所有者退役 session 拥有的资源（先 allocator，再 native context 的内存池），因此 draft 模型、媒体组件或共享同一 device group 的第二个模型不会释放别人仍在用的资源。host 内存统计只在最后一个所有者处计入内存池。
- [`IBackendSessionProvider` / `BackendSessions`](../../TensorSharp.Models/Backends/BuiltInBackendProviders.cs)：GGML（cpu/metal/cuda/vulkan，含 layer split 与 TP 的 context/group 复用）、direct CUDA、MLX、managed CPU 四个内置 provider 在注册表中组合；宿主可以替换某个后端的 provider（测试替身、带计量的 provider）。`ModelBase` 构造函数不再按后端分支创建 allocator、context 和 TP group。
- `ModelBase.Create(path, session, placement?, draft?)`：在已有 session 上加载模型。
- Stage allocator：`--layer-split` 的每个本地 stage 的 allocator 由 session 的 provider 创建（`BackendSession.StageAllocator(StageAllocatorRequest)` → `IBackendSessionProvider.CreateStageAllocator`），`ModelBase` 中按后端分支的 `CreateLayerDeviceAllocator` 已删除；decoder 的 `ConfigureLayerPlacement` 与扩散家族的 `StageDeviceAllocators` 都经由它。设备序号不变（模型自己的 placement：`DeviceIds(LayerSplitDegree, collectives: false)`）：GGML 每个 rank（含 rank 0）一个新的 `GgmlAllocator`；direct CUDA 的 rank 0 是 session 的 allocator，rank r 是第 r 个 layer-split 设备上的新 `CudaAllocator`；managed CPU 的 rank 0 是 session 的 allocator，其后是普通 `CpuAllocator`；MLX 拒绝。provider 创建且需释放的（direct CUDA 的 rank ≥ 1）交给 session（`BackendSession.Own`），由最后一个所有者退役 session 时先于主 allocator 释放（按创建的逆序）。此前这些 `CudaAllocator` 从未被释放（`_layerAllocators` 与 `DenoiserDevices` 没有任何释放者；`DenoiserStages`、executor 都不释放 allocator），`GgmlAllocator` 与 `CpuAllocator` 无需释放；`CudaAllocator.Dispose` 幂等，session 对同一资源只登记一次。
- **未做**：ggml_ops 的进程级状态（`g_backend_type`、`g_device_states`、`g_tp_comm`、异步状态）仍是一进程一份；文档写明两个不同 GGML 后端类型或两个多 GPU GGML session 不能共存于一个进程（由 `ProcessSettings` 报告）。把它们改为 native session handle 需要修改 TensorSharp 自有的 native bridge，并在多 GPU、Metal、Vulkan 上验证。
- 验证：`BackendSessionTests`——模型自建并退役 session；两个模型共享一个 session，logits 与单独加载的模型逐位相同，释放第一个模型不退役 session，调用方归还最后一个引用后退役，在已退役 session 上加载被拒绝；provider 注册表被 loader 使用（计数 provider）。另跑了加载/卸载/TP/layer split/host memory 相关的 851 个测试（755 通过，0 失败，96 个 GPU 相关跳过）。

### 6.2 D06：标准化权重描述（权重描述完成，decoder 组件拆分未做）

- [`WeightShardSpec` / `WeightShardPlan`](../../TensorSharp.Models/SharedDecoder/WeightShardSpec.cs)：每个权重的数学角色（Q/K/V、融合 QKV、output、per-head、sinks、gate/up/融合 gate-up/down、routed 与 shared expert、expert bias、recurrent mixer）、层号、切分轴（输出行 / 输入列 / 家族自定义）、存储形式（矩阵、向量、expert stack、expert member、expert bias、家族自有）、融合输出的逻辑分段（`[q | k | v]` 每段各自切分）以及融合 `[gate | up]` 的两半。没有被描述的权重是复制的（norm、embedding、router）。
- `ShardForMesh` 先对每个 stage 生成描述（`DescribeStageWeights`），再由既有的切分 helper 执行（`ApplyShardSpecs`），执行顺序与原实现相同；模型保留其切分所依据的计划（`StandardDecoderModel.WeightShardPlan`）。层布局只在描述中表达一次，不再散落在切分分支里。
- 验证：Gemma 4（dense、MoE）与 Qwen 3.5（dense、MoE）在 `--tp 2` 下——描述中、且 checkpoint 中存在的每个权重都按 rank 持有、不再保留整份；分段能被 mesh 整除；名字唯一。数值由既有的 placement 与单设备对比测试覆盖（Gemma 4 / Qwen 3.5 的 `PlacementMatchesOneDevice`、`SlotBatchesMatchEachSequenceAlone`、`RoutedExpertsUnderTensorParallelismMatchOneDevice` 等）。TP/placement/各家族相关的 1868 个测试：1490 通过，0 失败，378 个 GPU 相关跳过。
- **未做**：`StandardDecoderModel` 内部状态（KV、recurrent state、holder pool 等）的组件拆分；描述目前只覆盖 TP 切分，residency 与 layer split 的 stage 归属仍按名字判断。

### 6.3 D07：resolved load plan 与 wide-token 调优（加载决策、调优路线迁移完成；精度约束机制未做）

- [`ResolvedLoadPlan`](../../TensorSharp.Models/ModelBase.LoadPlan.cs)：一次加载只有一个决策——placement 模式（单设备、TP、跨节点 TP、layer split、hybrid、跨节点 layer split）、本进程的度数、expert offload（active / inert / off，inert 带提示），以及加载要打印的说明。决策在应用任何 native 调优、读取任何权重之前做出，拒绝信息与原先各 gate 的完全相同；计划保存在 `ModelBase.LoadPlan`。
- 证据按来源分开记录：serving contract 的静态声明、家族的 fixture loopback（不作为多设备证据）、session 实际创建的设备组（device availability）。哪些组合真正跑通仍由 conformance 测试与验证记录给出，不从计划推断。
- `ResolveTensorParallelSupport` 与 `ValidateExpertOffloadRequest` 保留为计划的薄封装。`ResolvedLoadPlanTests` 遍历所有已注册家族 × 所有后端 × 6 种度数组合，检查计划的分类，并检查拒绝之处与 gate 相同。
- 第一轮已加入 `GraphRunContext`（[`IGraphExecutor.cs`](../../TensorSharp.Core/Graph/IGraphExecutor.cs)）：`Drafting`、`StepSequences` 这类单次运行属性合成一个不可变值，用 `executor.EnterRun(context)` 进入、作用域结束（包括抛出异常）时恢复先前的值；共享 decoder 的 draft 与 pipelined prompt 路径已改用它（`GraphRunContextTests`）。
- safetensors 模型文件（MiniMax-H3-Image 的 release）不再绕过计划：`CreateCore` 先由 safetensors 检测器或 GGUF 头确定架构，两种文件随后走同一个 `ResolveLoadPlan`（expert offload 的 dense 判断改为读取文件的张量名）、同一次 `LoadPlan` 赋值与 `VerifyTensorParallelShardedWeights`。拒绝信息不变；`--n-cpu-moe` / `--cpu-moe` 对 safetensors 文件现在与 GGUF 一样打印 inert 提示（`ResolvedLoadPlanTests.ASafetensorsLoad*`）。
- wide-token 调优迁出 Core IR：原先的 `GraphWideTokenRoutes(MinRows, Q6K, StridedAttention, FloatWeightsOnGgml)` 是 Core 类型并进入签名。现在 IR 只携带家族所测调优的名字 [`GraphWideTokenProfile`](../../TensorSharp.Core/Graph/GraphProgram.cs)（键为名字的 FNV-1a，跨进程稳定，进入签名）；[`GgmlWideTokenLowering`](../../TensorSharp.Backends.GGML/GgmlWideTokenLowering.cs) 是 GGML 后端的 lowering 策略，把 profile 映射到 `GgmlWideTokenRoutes` 并在编译时交给 `TSGgml_GraphWideTokenRoutes`。家族在创建 profile 的静态初始化中经 GGML 后端登记路由（`QwenImage21Tuning`），因此不存在先携带 profile、后登记路由的程序。一个 profile 在进程内只能有一种 lowering（重复登记不同路由、登记已按默认 lower 过的 profile、键冲突都被拒绝），所以签名相同的程序 lowering 相同，按签名缓存的 plan 与新编译的一致。Qwen-Image 交给原生的参数与迁移前逐字相同（MinRows 256，flags 7），在所有 GGML 后端都如此（原生只在 ggml_cuda 读取）；MiniMax-H3、MiniMax-H3-Image、LTX-2.5 不带 profile，仍只标记 wide、走 offload 默认值；tensor executor 只读 `WideTokenProducts`，不变。原生代码只改了注释，ggml 未改。验证：`GraphProgramWideTokenProfileTests`（键的确定性、签名区分、标记规则）、`GgmlWideTokenLoweringTests`（策略的登记与拒绝、执行器交给原生图的路由、Qwen-Image 与 MiniMax-H3-Image 的实际 step 在 ggml_cpu 上记录的路由）。
- **未做**：Qwen-Image 在 ggml_cuda 上的实模型复验（与迁移前逐位相同的图像）尚待在 GPU 上进行，本环境没有 GPU 与该模型。“数值精度约束不能被普通调优覆盖”没有加入新机制：现有路由都满足程序声明的累加精度（`MulMat` / `FlashAttnExt` 的 `AccPrecision` 槽：cuBLAS BF16 GEMM 以 F32 计算，cuDNN SDPA 以 F32 累加 P·V，int8 以 int32 精确求和），对它的检查不会触发；路由真正改变的是激活的舍入（cuBLAS 路由为 BF16，ggml MMQ 为 q8_1），而 IR 中唯一声明激活精度的 `FloatProducts` 在 GGML 上任何路由都不遵守，要让它在 GGML 上成为约束需要 ggml_cuda 中块格式乘积的 F32 路径，属于数值变更，需 GPU 验证。lowering 策略的输入只有 profile，看不到也不改写程序的 op 条目，`AccPrecision` 按程序所写到达原生 builder。

### 6.4 D08：TP×PP 的 stage 子通信组（direct CUDA 完成；GGML native 未做；多 GPU 未实测）

- [`ISubgroupCapableGroup`](../../TensorSharp.Core/ISubgroupCapableGroup.cs)：device group 在自己的一段连续 rank 上创建子通信组；子组 rank r 是父组 rank `firstRank + r`，共享父组的 allocator，从不释放父组设备；父组释放时先释放存活的子组。
- direct CUDA `TensorParallelGroup`：真正的设备子组，`CudaP2PCommunicator.CreateSubset` 复制父组已自检的 peer 表并拥有自己的 event 和 scratch，流水线并行的各 stage 不共享状态；顺带修复了 host-staged 回退按设备序号（只在从设备 0 开始时正确）而非按 rank 查找 context 的问题。`SimulatedDeviceGroup` 用相同的精确 host 循环实现，使 CPU 测试覆盖子组路径。
- `DeviceMesh`：父组提供该能力时每个 stage 使用子组，否则保留 host-staged `StageGroup` 作为显式回退；记录每个 stage 的路径与原因（`CollectivePath`、`DescribeCollectives`，hybrid 加载时打印），并通过 `CollectiveCounters` 统计 all-reduce 次数、设备上/经 host、payload/host 字节和设备等待次数。单 stage 或单设备 stage 的 mesh 行为不变。
- **未做**：GGML 的 native 子通信组。ggml_ops 的 TP 状态是进程级的（`g_device_states`、覆盖全部设备的一个 `g_tp_comm`、一次性的可用性判断与 scratch），需要在 TensorSharp 自有 native 代码中为每个子组维护 communicator 与 scratch，并至少在 4 GPU 上验证。
- 验证：`StageCollectiveSubgroupTests`、`HybridStageCollectiveTests`（2×2 Qwen 3.5 hybrid 在模拟设备上走子组路径，与 host 回退逐位相同、规约次数与 payload 相同，与单设备 relL2 ≤ 1e-4）。`CudaStageSubgroupTests` 需要 2–4 块 GPU，本环境（本地无 GPU、pod 单 A40）全部跳过，**不计为通过**；direct CUDA hybrid 现在在 stage 的 GPU 上规约而不再经 host，这一行为变化尚未在多 GPU 上测量。

---

### 6.5 D09：多模态扩展边界（首个切片完成）

- [`IMultimodalPromptContext`](../../TensorSharp.Models/Architecture/MultimodalPromptContext.cs)（公共）：家族展开 prompt 时可用的通用操作——按类型（image / video frame / audio）取得或创建缓存的 embedding、成对视频帧的缓存（两文件版本、竞争条目检查）、只查不触碰的查找、`Retain`（触碰并固定）、存入、添加 vision/audio span、设置 M-RoPE 位置表。注入器显式实现该接口，每个成员转发到原来的私有操作，缓存 key、过期检查、固定、竞争处理、LRU 与预算不变。`IMultimodalPromptExpander.ExpandMultimodalPrompt` 改为接收该上下文。新的公共接缝类型只有 `MediaCacheKind`、`EncodedMedia`、`IMediaEmbedding`、`MediaPairSource`。
- 家族代码迁移：Gemma 4（含 DiffusionGemma 复用）、Muse-Glimmer（含 Muse Spark）、Qwen-VL（Qwen 3.5 / Qwen3-VL）、Mistral 3、Nemotron、GLM-5.3-Flash、DeepSeek V4.1、MiniMax-M3.1、LFM3 的展开方法分别移入各自目录下的 `*MultimodalPrompt.cs`；LFM3 原来的 partial 文件持有家族状态（视频索引），现在由每个模型实例持有。注入器到家族的唯一路径是 `IMultimodalPromptExpander`；M-RoPE delta 直接由位置表计算，不再调用 Qwen 的类型。
- 边界测试 `MultimodalInjectorFamilyBoundaryTests`：扫描注入器及其嵌套类型、编译器生成的闭包的基类、接口、字段、签名、局部变量、catch 子句以及所有 IL 操作数，来自 TensorSharp.Models / Runtime 程序集的类型必须在 18 个通用接缝类型的白名单内；源码中不出现 `TensorSharp.Models/Models/` 下声明的类型名；接缝类型均为公共且只暴露公共类型。人为在注入器中加入对 `Qwen35RopePositions` 的调用后，测试会失败并指出该类型（已回退）。
- 验证：多模态相关的 5340 个测试（ggml-cpu）0 失败、4598 通过、742 跳过（GPU、Metal、MLX、真实权重）；A40 上的真实模型对比见第 8 节。
- **未做 / 保留**：`DiffusionGemmaModel` 仍把注入器转换为 `ModelMultimodalInjector`（家族依赖通用注入器，边界允许）；部分注入器注释仍以 Gemma 4、LFM3-Omni 为例。成对编码器返回数量不符时现在明确抛出异常（原先是越界错误）。
- **媒体作业的共享基础设施（第二个切片）**：图片与视频作业各自保留驱动方式（图片在服务进程唯一的图片 `DiffusionJobQueue` 上先进先出，视频在视频锁下一次一段；DiffusionGemma 的画布/分块调度不变），共享部分集中在 [`MediaJobs.cs`](../../TensorSharp.Chat/MediaJobs.cs)：`MediaJobs` 从作业被接受起计数，直到其工作线程离开模型（`IsGeneratingMedia` 与媒体指标）；作业轮到运行时进入 `MediaJobTurn`——模型在等待期间被切换或正在卸载时拒绝该作业（视频沿用原来的 `InvalidOperationException` 文本，图片路由返回 503），否则持有一次模型使用（`TryEnterUse`）和模型的 `GpuComputeLock` 直到作业离开模型。因此卸载或切换模型时，正在运行的图片与视频一样会被等待，排在其后的图片被拒绝，而不是在正在释放的模型上运行。作业的取消令牌（图片为队列作业的令牌，已与请求令牌关联；视频为请求令牌）经新增的 `QwenImageParams.CancellationToken` 与已有的 `VideoGenerationParams.CancellationToken` 传入 Qwen-Image-2.1、MiniMax-H3-Image 与 MiniMax-H3 视频的 `pipeline.Run`（LTX 2.5 原本已传入），取消在下一个阶段、去噪步或 VAE 分块行处生效，并走流水线原有的失败释放路径；`MediaJobTurn.Checkpoint` 是步回调统一调用的检查点（图片仍是队列作业的 `Checkpoint()`）。CLI 的第一次 Ctrl+C 取消该令牌（退出码 130），第二次立即结束进程。数值、步数安排、种子与驻留均不变。
- 验证（ggml-cpu，ggml `v1.1.1`）：`MediaJobTurnTests`（turn 的拒绝顺序与释放、服务端图片作业的取消与下一作业、卸载等待运行中的图片、退役后与排在卸载之后的图片被拒绝、流式视频的令牌到达模型、MiniMax-H3 视频在第 k 步取消后不再执行第 k+1 步并释放工作区、CLI 的 Ctrl+C）与 `DiffusionPipelineTests` 中经 Qwen-Image-2.1、MiniMax-H3-Image 模型的同类取消测试；把服务端改回原实现后 5 个图片作业测试失败，把模型改回 `CancellationToken.None` 后 3 个模型级取消测试失败。按名称过滤（Diffusion、Image、Video、QwenImage、MiniMaxH3、Ltx25、Wan、WebUi、ChatService、Lifecycle、Unload、Retir、Cancel、Upload、OpenAI、Media、Jev）共 3727 个测试：3479 通过、247 跳过（GPU、Metal、MLX、真实权重，不计为通过）、1 失败——`Qwen4ExpRuntimeTests.MediaPositionsSelectAsTheManagedCpuOnGgmlCpu`（ggml-cpu 上两行 relL2 为 1.54e-2、1.52e-2，阈值只允许一行超过 1.5e-2），在基线 `9fc97fc` 上以相同数值失败，与本改动无关。GPU 上的取消时延与真实权重下的卸载未在本环境测量。

---

## 7. 模块化指标（计划 7.3）

| 指标 | 本轮状态 |
|---|---|
| 新统一执行路径依赖旧接口 | 已消除；旧路径由 `LegacyHolderBinding` 承接 |
| 同一执行事实的权威来源 | 准入路由：`PlanAdmission`；op 协议：`graph-ops.json`；可服务性：`EngineServability`；加载决策：`ResolvedLoadPlan`；TP 权重布局：`WeightShardPlan` |
| 模型层的 backend 创建分支 | `ModelBase` 构造中已消除，由 `BackendSessions` 的 provider 承担 |
| 通用多模态注入器中的家族方法 | 0（边界测试保证）；`ModelMultimodalInjector` 2283 → 997 行 |
| hybrid stage 规约路径 | 每个 stage 记录路径（子组 / host 回退）与计数器 |
| 模型中的手工设备缓存失效 | 已迁移的家族由 `DeviceResidency` 收拢；其余待迁移 |
| Graph 协议维护源 | 一份 schema |
| step 配置读取 | 同一步一份快照（`ExecutionOptionsSource`） |
| Bespoke / known gaps 清单 | 未改变（`ServingContractConformanceTests` 照常通过） |

---

## 8. 验证

### 8.1 环境与方法

- **本地（云端容器，4 核 CPU，无 GPU）**：.NET 10.0.115；ggml `v1.1.1`（`bb877c0`，上游未修改，`eng/fetch-ggml.sh` 获取）；`libGgmlOps.so` 以 ggml-cpu 构建。运行 `InferenceWeb.Tests` 全量（ggml-cpu 固定为测试进程的 GGML backend；Metal、MLX、Vulkan、CUDA 以及需要真实权重的测试被跳过，不计为通过）。
- **GPU（RunPod，1× NVIDIA A40 48 GB，驱动 595.112.07 / CUDA 13.2，cgroup 约 7.6 个 CPU）**：同一 ggml `v1.1.1`，`build-linux.sh --cuda --no-vulkan --cuda-arch=86-real`。基线 `75e17d9` 与分支各自构建 Release 二进制，之后只运行预构建的二进制，按 ABBA 顺序交替，两次运行之间空闲 10 s。
- **模型**：`gemma-4-E4B-it-Q8_0`（ggml-org）、`Qwen3.5-9B-Q4_K_M`（unsloth）、`Qwen3.6-35B-A3B-UD-Q4_K_M`（unsloth，MoE），均在 `ggml_cuda` 上运行。
- **测量**：CLI greedy 生成 160 token（`--temperature 0`）比较完整文本；CLI `--benchmark --bench-prefill 1024 --bench-decode 128`（prefill 取每轮最好值、decode 取每轮平均值，再对 ABBA 轮次取均值）；`benchmarks/ConcurrentDecodeBench`（`InferenceEngine` 路径，即共享 decoder 在统一 step 上的服务路径；N=1 与 N=4，prompt 256、生成 96，每个并发请求与单独运行的 greedy 输出逐 token 比较）。

### 8.2 第一轮 A/B（分支 = D03 + D01，提交 `5645002`）

| 模型 | greedy 文本 | CLI prefill tok/s 基线→分支 | CLI decode tok/s 基线→分支 | 引擎 N=1 tok/s | 引擎 N=4 合计 tok/s | 引擎正确性 |
|---|---|---|---|---|---|---|
| gemma-4-E4B-it-Q8_0 | 完全相同 | 8632 → 8913 | 85.8 → 86.3 | 89.5 → 89.5 | 287.4 → 295.1 | 全部与单独运行一致 |
| Qwen3.5-9B-Q4_K_M | 完全相同 | 4327 → 4101 | 90.6 → 90.4 | 93.5 → 93.4 | 264.4 → 264.2 | 全部与单独运行一致 |
| Qwen3.6-35B-A3B-UD-Q4_K_M | 完全相同 | 4814 → 4930 | 106.6 → 108.4 | 114.1 → 114.3 | 235.8 → 208.9 | 两棵树都有 N=4 不一致（见下） |

**MoE 并发 decode（Qwen3.6-35B-A3B，N=4）的专项复测。** 第一轮分支的 N=4 合计吞吐较低（236 → 209），因此对基线与分支交替各运行 4 次（每次 3 轮，期间清理了 pod 上残留的 MSBuild 进程）：相同 prompt 时中位数基线 261 / 258、分支 234 / 253 tok/s；不同 prompt 时基线 235 / 213、分支 237 / 236 tok/s。两者区间重叠，没有一致的差距，第一轮的差异属于该负载的运行间波动。另外，**基线本身**在 N=4 下就有请求与单独运行的 greedy 输出不一致（例如 4 个相同 prompt 的请求中，第 0 行在第 56 个 token、第 2 行在第 24 个 token 处与单独运行分叉），说明 batched MoE decode 的数值与行位置有关；这是基线已有的行为，不由本轮修改引入，记录为后续待查问题。N=1 时两棵树均与单独运行完全一致。

单次 1024-token prefill 约 120–280 ms，轮间波动可达 15%（Qwen3.5 基线第二轮 3642、分支第一轮 3319/3002/3843，分支第二轮 4316/4308/4360，基线最好 4301），因此第一轮 prefill 均值的差异属于噪声范围；第二轮增加到每轮 5 次。

### 8.3 第一轮第二次 A/B（分支 = 第一轮最终提交：D01–D04 + D02 + D07 的 run context，代码提交 `1bbee6c`）

每次 CLI benchmark 5 轮；其余同第一轮。另加 `--n-cpu-moe 20`（Qwen3.6-35B-A3B 前 20 层的 routed experts 留在 host 内存、在图中暂停时由 host 计算），覆盖 `MoeHostExperts` op 的 schema 边界与模型级 MoE 快照。

| 模型 | greedy 文本 | CLI prefill tok/s 基线→分支 | CLI decode tok/s 基线→分支 | 引擎 N=1 tok/s | 引擎 N=4 合计 tok/s | 引擎正确性 |
|---|---|---|---|---|---|---|
| gemma-4-E4B-it-Q8_0 | 完全相同 | 9042 → 8949 | 86.9 → 87.2 | 89.4 → 89.4 | 283.6 → 292.0 | 全部与单独运行一致 |
| Qwen3.5-9B-Q4_K_M | 完全相同 | 4239 → 4099 | 88.0 → 86.7 | 93.4 → 91.8 | 262.3 → 257.5 | 全部与单独运行一致 |
| Qwen3.6-35B-A3B-UD-Q4_K_M | 完全相同 | 4829 → 4999 | 108.5 → 110.2 | 113.6 → 114.4 | 232.7 → 227.3 | 两棵树 N=4 均有不一致（基线既有） |
| Qwen3.6-35B-A3B，`--n-cpu-moe 20` | 完全相同 | 2814 → 2864 | 37.8 → 37.8 | — | — | — |

Qwen3.5 本轮各项略低，逐次数据显示为单次运行的波动：同一次 CLI benchmark 内 decode 在 81–91 tok/s 之间变化（基线两次分别为 83.4–89.9 与 86.6–91.3，分支两次为 81.5–89.3 与 82.8–89.0）；引擎 N=1 基线 93.44 / 93.31，分支 93.57 / 90.06，其中一次与基线相同，另一次偏低。

### 8.4 服务端端到端（`eng/serving-e2e.py`，Server.Host + `ggml_cuda`）

14 个场景（exact chat、streaming 一致性、stop、max_tokens、thinking、JSON object/schema、tool call（含并行）、agent loop、multi-turn reuse、4K/16K needle、混合并发）在基线和分支上、对 Qwen3.5-9B 与 Gemma 4 E4B 均 **14/14 通过**。前缀复用的 cached token 数逐轮完全相同（Qwen3.5 multi-turn：0 / 3522 / 3550 / 3580 / 3613；Gemma 4：7 / 3284 / 3308 / 3334 / 3355；agent loop 亦同），各场景时延在单次运行的波动范围内。


### 8.5 第二轮 A/B（分支 = D01–D08，提交 `7efa0b8`）

方法同 8.3（ABBA、每次 CLI benchmark 5 轮、引擎 N=1/N=4 各 2 次重复）。ggml 与 `TensorSharp.GGML.Native` 自第一轮以来未改动（`git diff 0630742 HEAD -- TensorSharp.GGML.Native` 为空），因此只重新构建了 managed 二进制。

| 模型 | greedy 文本 | CLI prefill tok/s 基线→分支 | CLI decode tok/s 基线→分支 | 引擎 N=1 tok/s | 引擎 N=4 合计 tok/s | 引擎正确性（N=4 请求-轮次与单独运行一致） |
|---|---|---|---|---|---|---|
| gemma-4-E4B-it-Q8_0 | 完全相同 | 9104 → 9024 | 87.3 → 87.4 | 89.8 → 89.8 | 283.8 → 288.7 | 基线 8/8、8/8；分支 8/8、8/8 |
| Qwen3.5-9B-Q4_K_M | 完全相同 | 4368 → 4364 | 89.9 → 90.0 | 93.4 → 93.5 | 244.2 → 264.3 | 基线 8/8、8/8；分支 8/8、8/8 |
| Qwen3.6-35B-A3B-UD-Q4_K_M | 完全相同 | 4965 → 4982 | 109.4 → 110.2 | 114.3 → 114.2 | 228.8 → 234.3 | 基线 6/8、5/8；分支 6/8、6/8（基线既有，见 8.2） |
| Qwen3.6-35B-A3B，`--n-cpu-moe 20` | 完全相同 | 2792 → 2956 | 45.3 → 44.0 | — | — | — |

所有差异都在单次运行波动范围内：例如 `--n-cpu-moe 20` 的 decode 基线两次为 43.6 / 47.0、分支为 44.2 / 43.9；Qwen3.5 引擎 N=4 的差距来自基线一次偏低的运行。N=1 时三个模型在两棵树上都与单独运行完全一致。

服务端端到端（同 8.4）：两棵树、两个模型均 **14/14 通过**。首个请求（`chat_exact`，服务启动后的冷请求）的 TTFT 在本轮为基线 1.33 s / 分支 2.46 s（Qwen3.5）、1.40 s / 2.07 s（Gemma 4），而第一轮同一场景为基线 2.89 s / 分支 2.57 s、2.34 s / 2.04 s——同一基线二进制在两轮之间相差一倍。原因已查明：Server.Host 默认把共享前缀 checkpoint 持久化到二进制目录下的 `prefix-cache/`，基线目录里已有前几轮留下的 460 MB checkpoint，首个请求的日志为 “Restored the 3454-token public prefix checkpoint from disk”；而分支二进制每轮都重新构建（目录被清空，日志为 “0 bytes already there”），首个请求必须重新 prefill 这 3454 个 token。这是测量设置造成的不对称，不是回归；两棵树缓存都已填充后的冷启动 ABBA 见第 8.7 节。第二轮（D09 头，`8f3cdda`）同样 14/14 通过，cached token 数与第一轮、与基线逐轮完全相同（Qwen3.5 multi-turn 0 / 3522 / 3550 / 3580 / 3613，agent loop 0 / 460 / 519 / 626；Gemma 4 multi-turn 7 / 3284 / 3308 / 3334 / 3355，agent loop 5 / 201 / 249 / 299 / 380 / 447）。

### 8.6 多模态（D09；`--mmproj`，greedy，`ggml_cuda`）

模型：`gemma-4-E4B-it-Q8_0` + `mmproj-gemma-4-E4B-it-Q8_0`（ggml-org），`Qwen3.5-9B-Q4_K_M` + `mmproj-F16`（unsloth）。输入：仓库中的测试图片 `InferenceWeb.Tests/Fixtures/MuseSpark/vision-chart-a.png`（单图）、再加 `DeepSeek41Vision/non_square.png`（双图）、`JevAttachments/ticket.wav`（Gemma 4 音频，147 个音频 token 经编码后注入）。比较基线与分支生成的完整文本。

| 用例 | D01–D04 头（第一轮二进制） | D01–D08（`7efa0b8`） | D01–D09（`8f3cdda`） |
|---|---|---|---|
| Gemma 4 单图（128 token） | 完全相同 | 完全相同 | 完全相同 |
| Gemma 4 双图（96 token） | 完全相同 | 完全相同 | 完全相同 |
| Gemma 4 音频（96 token） | 完全相同 | 完全相同 | 完全相同 |
| Qwen 3.5 单图（128 token） | 完全相同 | 完全相同 | 完全相同 |
| Qwen 3.5 双图（96 token） | 完全相同 | 完全相同 | 完全相同 |

两个模型对图表的描述均正确（标题 “CODE: 7319”、三根柱 A/B/C）。音频用例中模型的回答本身是“无法转写”，但音频编码与注入路径确实执行，两棵树输出一致，因此只作为回归对照。

### 8.7 冷启动首请求（Server.Host，D09 头 `8f3cdda`）

两棵树的 `prefix-cache/` 都已填充后，每次重新启动服务、等待就绪、计时一个固定的短 chat 请求（含服务默认注入的 7 个工具），按 base/new/new/base × 2 交替，每棵树每个模型 4 次：

| 模型 | 基线 中位数（4 次） | 分支 中位数（4 次） |
|---|---|---|
| Qwen3.5-9B-Q4_K_M | 0.278 s（0.285 / 0.285 / 0.228 / 0.271） | 0.271 s（0.222 / 0.267 / 0.274 / 0.289） |
| gemma-4-E4B-it-Q8_0 | 0.277 s（0.271 / 0.280 / 0.273 / 0.292） | 0.262 s（0.252 / 0.252 / 0.281 / 0.272） |

没有差距；8.5 中首请求 TTFT 的差异来自持久化前缀缓存的不对称。

### 8.8 测试套件

| 运行 | 提交 | 通过 | 失败 | 跳过 | 说明 |
|---|---|---|---|---|---|
| 本地全量（ggml-cpu 固定） | 第一轮最终代码 | 14053 | 0 | — | 第一轮记录 |
| A40 全量（`TS_TEST_GGML_BACKEND=cuda`，direct CUDA 与 `ggml_cuda` 测试运行） | 第一轮最终代码 | 15569 | 0 | 952 | 48 分 36 秒 |
| 本地定向：加载/卸载/TP/layer split/host memory（D05） | `c6095a8` 之前的工作树 | 755 | 0 | 96 | |
| 本地定向：serving contract、gate、expert offload（D07） | `dd417f1` | 390 | 0 | 37 | |
| 本地定向：TP/placement/各家族（D06） | `288686a` | 1490 | 0 | 378 | |
| 本地定向：mesh/collective/subgroup/hybrid 等（D05–D08 合并后） | `4e81845` | 637 | 0 | 108 | `CudaStageSubgroupTests` 需 2–4 GPU，跳过 |
| 本地定向：多模态（D09，子任务工作树，基于 `75e17d9`） | `bc5d9e4` | 4598 | 0 | 742 | |
| **本地全量（ggml-cpu 固定）** | **`ef99ef5`（D01–D09）** | **14094** | **0** | **1463** | 24 分；共 15557 个 |
| **A40 全量（`TS_TEST_GGML_BACKEND=cuda`）** | **`8f3cdda`（D01–D09，代码同 `ef99ef5`）** | **15610** | **0** | **955** | 46 分 54 秒；共 16565 个 |
| 本地全量（ggml-cpu 固定，第一次合并 main 后） | `b384ab8` | 14135 | 0 | 1469 | |
| 2×A40 全量（`TS_TEST_GGML_BACKEND=cuda`） | `13a5c51` | 15781 | 4 | 905 | 见 9.4；第 4 个为 `qwen3vl` TP rank-graph 近似平局（3.8% 差距），单独运行 4/4 通过 |
| **本地全量（ggml-cpu 固定，最终头）** | **`4ded960`（第二次合并 main 后）** | **14168** | **0** | **1469** | 共 15637 个 |
| **`TensorAgent.Tests`（最终头）** | **`4ded960`** | **1668** | **0** | **172** | 修复了一个早于本分支的源码规则失败（LTX 2.5 的 `ImageIO` 未带命名空间） |

A40 全量中与第二轮直接相关、实际在 GPU 上运行并通过的测试：`Qwen35RuntimeTests.DirectCudaRankGraphsMatchOneDevice`（4 个用例，一块 A40 上两个 rank、各自 allocator 与 stream，覆盖 D06 按描述切分后的 direct CUDA 数值）、`BackendSessionTests`（含 `ggml_cuda` 上两个模型共享一个 session）、`DeviceResidencyTests`、`ResolvedLoadPlanTests`、`StageCollectiveSubgroupTests`、`MultimodalInjectorFamilyBoundaryTests`。`CudaStageSubgroupTests`（3 个）与 `GgmlCudaRankGraphsMatchOneDevice` 需要多块 GPU，在 A40 上同样被跳过，**D08 的真实多 GPU 子通信组没有在任何硬件上运行过**。

跳过的测试（GPU、Metal、MLX、Vulkan、多 GPU、需要真实权重）不计为通过。

## 9. 第三轮：2×A40 多 GPU、diffusion 家族迁移与 main 合并

### 9.1 环境

RunPod，2× NVIDIA A40 48 GB（驱动 595.112.07 / CUDA 13.2），两块卡分属两个 NUMA 节点（`nvidia-smi topo`：SYS），cgroup 16 核，503 GB 内存。同一 ggml `v1.1.1`（`bb877c0`，未修改），`build-linux.sh --cuda --no-vulkan --cuda-arch=86-real`。基线 `75e17d9` 与分支各自构建 Release 二进制，预构建后交替运行。

**本机的点对点 DMA 不可用。** `nvidia-smi topo -p2p r` 报告 OK，但 direct CUDA TP 组的自检每次都报告 “P2P DMA self-test FAILED for GPU 0 → GPU 1 (cuDeviceCanAccessPeer=1 but data is corrupt)”，随后对该 GPU 对使用 host-staged 传输（基线与分支相同）。因此本机上 direct CUDA 的 `--tp 2` 规约全部经过 host：其 prefill 只有约 400–570 tok/s（`ggml_cuda --tp 2` 为 4400–6500），且依赖设备上规约的 CUDA graph 录制无法进行。这些是硬件条件，不是本次修改的结果；direct CUDA 设备上规约路径（含 D08 的设备子组路径）在本机无法测量。

### 9.2 LLM 多 GPU A/B（基线 `75e17d9` → 分支 `817a02d`）

CLI greedy 160 token（文本比较）；`--benchmark --bench-prefill 1024 --bench-decode 128 --bench-runs 3`，ABBA。

| 模型 / 后端 / 放置 | greedy 文本 | prefill tok/s 基线→分支 | decode tok/s 基线→分支 |
|---|---|---|---|
| gemma-4-E4B Q8_0 / ggml_cuda / `--tp 2` | 完全相同 | 6539 → 6450 | 105.3 → 105.7 |
| gemma-4-E4B Q8_0 / ggml_cuda / `--layer-split 2` | 完全相同 | 5732 → 5769 | 85.7 → 85.5 |
| gemma-4-E4B Q8_0 / cuda / `--tp 2` | 完全相同 | 441 → 463 | 42.5 → 40.5 |
| gemma-4-E4B Q8_0 / cuda / `--layer-split 2` | 完全相同 | 3817 → 3971 | 74.7 → 75.0 |
| Qwen3.5-9B Q4_K_M / ggml_cuda / `--tp 2` | 完全相同 | 4412 → 4563 | 122.4 → 121.7 |
| Qwen3.5-9B Q4_K_M / ggml_cuda / `--layer-split 2` | 完全相同 | 4044 → 4132 | 89.8 → 88.0 |
| Qwen3.5-9B Q4_K_M / cuda / `--tp 2` | 完全相同 | 418 → 404 | 59.4 → 60.0 |
| Qwen3.5-9B Q4_K_M / cuda / `--layer-split 2` | 完全相同 | 3524 → 3537 | 91.9 → 91.8 |
| Qwen3.6-35B-A3B Q4_K_M / ggml_cuda / `--tp 2` | 完全相同 | 4829 → 4879 | 112.5 → 113.3 |
| Qwen3.6-35B-A3B Q4_K_M / ggml_cuda / `--layer-split 2` | 完全相同 | 4783 → 4762 | 110.1 → 109.7 |
| Qwen3.6-35B-A3B Q4_K_M / cuda / `--tp 2` | 完全相同 | 571 → 573 | 50.2 → 48.3 |
| Qwen3.6-35B-A3B Q4_K_M / cuda / `--layer-split 2` | 完全相同 | 4831 → 4777 | 129.7 → 129.7 |

引擎路径（`ConcurrentDecodeBench`，`ggml_cuda --tp 2`，N=1/N=4 各 2 次重复）：N=1 与 N=4 吞吐在两棵树上相同（Gemma 4 N=4 合计 274–278 → 271–273，Qwen3.5 287–293 → 280–288，Qwen3.6 231–244 → 248–249）；Gemma 4 与 Qwen3.5 的 N=4 请求全部与单独运行一致（8/8）；Qwen3.6 MoE 的 N=4 在基线为 6/8、4/8，分支为 4/8、4/8——与单卡时相同的、基线既有的 batched MoE 行为（8.2）。

### 9.3 Diffusion A/B（基线 `75e17d9` → 分支 `817a02d`，即 D02/D05/D07/D09 的 diffusion 迁移之后）

CLI，固定 seed；图像比较 ffmpeg 解码后的像素，视频比较解码后的全部帧，音频比较 WAV 样本。

| 用例 | 设置 | 输出 | 时间 s 基线→分支（含加载） |
|---|---|---|---|
| Qwen-Image 2.1 Q4_K_M，t2i | ggml_cuda，1024²，20 步 | 逐像素相同 | 27.6 → 26.3 |
| 同上，`--tp 2` | ggml_cuda | 逐像素相同 | 36.9 → 36.3 |
| 同上，`--layer-split 2` | ggml_cuda | 逐像素相同（且与单卡相同） | 26.5 → 27.0 |
| Qwen-Image 2.1 Turbo Q5_K_S | ggml_cuda，1024² | 逐像素相同 | 15.5 → 15.2 |
| Qwen-Image 2.1 edit（参考图 + 指令） | ggml_cuda，20 步，`TS_QWEN21_EDIT_NOISE=seed` | 逐像素相同 | 118.6 → 118.8 |
| MiniMax-H3-Image Q4_K_M | cuda，1024² | 逐像素相同 | 30.9 → 26.4 |
| 同上 | ggml_cuda | 逐像素相同 | 12.4 → 11.5 |
| 同上，`--tp 2` | cuda | 逐像素相同 | 54.0 → 54.5 |
| 同上，`--layer-split 2` | cuda | 逐像素相同 | 26.4 → 27.2 |
| LTX 2.5 distilled，512×320×33 | cuda | 帧与音频均相同 | 25.8 → 24.7 |
| 同上，`--tp 2` | cuda | 帧与音频均相同 | 55.4 → 52.1 |
| 同上，`--layer-split 2` | cuda | 帧与音频均相同 | 25.3 → 24.8 |
| Wan 2.2 TI2V-5B Turbo，640×352×33 | ggml_cuda | 帧相同 | 18.9 → 15.5 |
| MiniMax-H3 视频（fl2va），384×224×13，4 步 | cuda | 帧与音频均相同 | 30.4 → 27.0 |
| 同上，`--tp 2` | cuda | 帧与音频均相同 | 44.5 → 40.4 |
| 同上，`--layer-split 2` | cuda | 帧与音频均相同 | 27.7 → 27.7 |

32 次运行全部退出码 0。抽查输出：Qwen-Image 与 MiniMax-H3-Image 均生成雪地中的狐狸；Qwen-Image edit 把柱子改为绿色并在右上角加了太阳，与指令一致。

### 9.4 测试套件（2×A40，`TS_TEST_GGML_BACKEND=cuda`）

| 运行 | 提交 | 通过 | 失败 | 跳过 |
|---|---|---|---|---|
| 全量 | `408c7a0` | 15728 | 3 | 901 |

单卡 A40 上跳过 955 个；双卡上多出的约 50 个多 GPU 测试运行。3 个失败均已查明，均不是本分支引入：

- `Qwen35RuntimeTests.DirectCudaTensorParallelDecodeReplaysItsRecording(dense)`：本机 P2P DMA 自检失败，规约走 host，无法录制 CUDA graph；基线在本机上同样失败（同一输出 “0 recordings … its recording failed”）。
- `PendingDeviceCopyTests.AFailedPreloadLeavesNoUnwrittenDeviceCopy` 与 `DeviceResidencyTests.AReleasedAddressBindsTheNewBytesOnTheDevice`：单独运行时通过；在全量中，此前某个 2 GPU 的 GGML 测试在进程内留下多设备 native 状态（`g_device_count > 1`），`TSGgml_DownloadDeviceCopyRanges` 在该状态下返回 -1——这一拒绝在基线的 native 代码中已存在，是 D05 所述“一进程一份 GGML TP 设备状态”的表现。

同一轮中真实运行并通过的 2 GPU 测试包括 D08 的 `ASubgroupSharesTheParentsDevicesAndRefusesOtherDevicesPartials` 和新增的 `AGroupRunsOnThePlacementsDeviceList`（rank 0 在 GPU 1、rank 1 在 GPU 0 时按 rank 顺序求和正确）。为在 2 GPU 上运行 3/4-rank 子组测试而尝试的“多个 rank 共用一块 GPU”测试模式在 hybrid 测试中触发 CUDA 700 非法访问并污染进程，已删除（`408c7a0`）；3/4 GPU 子组仍需相应硬件。

### 9.5 与 main 的合并

main 在 `75e17d9` 之后合入 Inkling 2 的视觉输入（`d2f467c`），其 prompt 展开写成 `ModelMultimodalInjector` 的方法，与 D09（注入器不引用家族、由边界测试保证）冲突。解决方式：注入器保持分支版本，Inkling 2 的展开移入 `Models/Inkling2/Inkling2MultimodalPrompt.cs`，经 `IMultimodalPromptContext` 完成，逻辑不变（同一 image token、同样就地展开为图像行、同一缓存与 vision span）；`Inkling2RuntimeModel` 的 expander 改接上下文。main 对共享 decoder（`StreamInputReadsMediaRows`）、模板与 vision tower 的其余修改自动合并。合并提交 `b384ab8`。

合并后本地全量（ggml-cpu）：**14135 通过，0 失败**，1469 跳过；`TensorAgent.Tests`：1668 通过，0 失败，172 跳过。

### 9.6 合并后的复验（分支头 = D04 diffusion + main 合并之后）

**Diffusion A/B 第二次**（基线 `75e17d9` → 分支 `13a5c51` 之后的文档提交，代码同 `13a5c51`）：9.3 的 16 个用例全部再次逐像素 / 逐帧 / 逐样本相同，全部退出码 0；每个用例两棵树加载的伴随文件完全相同（比较 CLI 日志中出现的全部模型文件路径），说明 D04 的 `DiffusionLoadOptions` 与原来的环境变量通道选中同样的文件。

**服务端画布默认值（D04）**：`Server.Host --config config/qwen-image-2.1.json --width 1536 --height 1024`，请求不带尺寸：基线与分支都生成 1536×1024，PNG 字节相同（sha256 前缀 `1964025e7d88e212`）。

**服务端图像取消（D09）**：Qwen-Image 2.1，`/v1/images/generations`，1024²，20 步，seed 42：客户端在 8.0 s 断开（日志：请求在 8103 ms 处以 `TaskCanceledException` 结束），随后的同一请求 24.0 s 完成（不需要等前一个完整跑完），其 PNG 与一次未被取消的同参数请求逐字节相同（`ffd1ed08d79d05b4`）。

**DiffusionGemma（文本 diffusion）**：`config/diffusiongemma-26b-a4b-q4.json`，`ggml_cuda`：基线与分支生成的文本逐字节相同（1071 字节，217 token，29 个 canvas 步，3.5 s）。

**Inkling 2 视觉（main 新增功能，在合并后的分支上）**：
- 真实权重测试（`TS_TEST_GGML_BACKEND=cuda`）：77 通过，含 `RealTowerGivesTheRowsLlamaCppPrinted`（真实 mmproj 与 llama.cpp 打印的行对比）与 `TowerOnGgmlCudaGivesTheReferenceRows`；3 个跳过（ggml_cpu/Metal/Vulkan 通道）；`Inkling2CheckpointTests.TracksTheVllmReference` 与 `Inkling2TokenizerTests.TokenizesAndRendersAsVllmDoes` 另需 `INKLING2_VLLM_REFERENCE`（未公开的 vLLM 参考 JSON），本次未提供，记为未运行。
- CLI 对比 main（`d2f467c`）→ 分支：单图描述逐字节相同（547 字符）；双图与纯文本有差异。复测表明 Inkling 2 在 `ggml_cuda` 上本身不是逐次确定的：同一 main 二进制两次运行在第 497 个字符处分叉，同一分支二进制两次运行在第 538 个字符处分叉，而 main 的一次运行与分支的一次运行逐字节相同。差异属于 main 已有的运行间不确定性，不由合并引入。

**2×A40 全量测试（合并后 `b384ab8`）**：15770 通过，3 失败，905 跳过（共 16678，比合并前多 46 个，来自 main 的 Inkling 2 测试）；3 个失败与 9.4 相同且原因相同。

### 9.7 Qwen3.8-27B 与 Qwen3.8 Flash Next（基线 `75e17d9` → 分支头 `13a5c51`，2×A40）

模型与配置均取自仓库的固定配置（SHA-256 校验）：Qwen3.8-27B UD-IQ3_XXS（内置 NextN/MTP 头；`qwen3.8-27b-cuda-dflash2.json` 另带 DFlash2 草稿模型与 mmproj）；Qwen3.8 Flash Next GSQ-RCO Q2_0（两个分片 66.4 GB，其中 28.8 GB 的 PLE n-gram 表按需从映射读取；共享 MTP 头与 DFlash2 草稿模型；mmproj）。CLI greedy 192 token（`--temperature 0 --repeat-penalty 1`），每个用例按 base/new/new/base 各运行 4 次，比较完整文本与 decode 速度。

| 用例 | 文本（4 次运行） | decode tok/s 基线→分支 | 草稿接受率 |
|---|---|---|---|
| 27B，`ggml_cuda` | 完全相同 | 41.2 → 41.1 | — |
| 27B，`ggml_cuda` + 内置 MTP（`--spec`） | 完全相同 | 57.0 → 57.5 | 53% |
| 27B，`ggml_cuda` + DFlash2 | 完全相同 | 48.9 → 48.5 | 26% |
| 27B，`cuda` | 完全相同 | 30.9 → 30.9 | — |
| 27B，`cuda` + 内置 MTP | 完全相同 | 37.4 → 37.5 | 47% |
| 27B，`ggml_cuda --tp 2` | 完全相同 | 54.7 → 55.3 | — |
| 27B，`ggml_cuda --layer-split 2` | 完全相同 | 41.7 → 41.5 | — |
| 27B，`cuda --tp 2`（本机 host 规约） | 完全相同 | 25.8 → 25.6 | — |
| 27B，`cuda --layer-split 2` | 完全相同 | 31.8 → 31.7 | — |
| 27B，图像输入（mmproj） | 完全相同 | 41.1 → 41.0 | — |
| Flash Next，`cuda` | 完全相同 | 69.8 → 69.7 | — |
| Flash Next，`cuda` + 共享 MTP | 4 次中 3 次相同（另 1 次为基线的一次运行，见下） | 75.1 → 76.3 | 57% |
| Flash Next，`ggml_cuda` | 完全相同 | 63.7 → 63.8 | — |
| Flash Next，`ggml_cuda` + DFlash2 | 完全相同 | 54.1 → 55.8 | 52% |
| Flash Next，`cuda --layer-split 2` | 完全相同 | 66.7 → 67.8 | — |
| Flash Next，`ggml_cuda --layer-split 2` | 完全相同 | 63.8 → 62.8 | — |
| Flash Next，`cuda --tp 2`（本机 host 规约） | 完全相同 | 29.5 → 29.9 | — |
| Flash Next，`ggml_cuda --tp 2` | 完全相同 | 55.3 → 55.0 | — |
| Flash Next，图像输入（mmproj，`ggml_cuda`） | 完全相同 | 62.3 → 62.7 | — |

推测解码的输出与不推测时的 greedy 文本不同（例如 27B `ggml_cuda` 980 / 878 / 944 字符），两棵树相同：多行 verify 的数值与单行 decode 略有差异，接近平局的 token 会翻转。Flash Next 的 MTP 由自适应 governor 依据实测步时决定何时推测，步时变化会改变 verify 与普通步的组合，从而改变文本；这是基线已有的行为。

**一次性能异常的排查。** 第一轮运行中 Flash Next + MTP 的两次分支运行 verify 每步 74–98 ms（基线 23–26 ms）、prefill 7.1 s（基线 1.4–2.4 s）。为此逐提交二分：在同一台机器上依次构建并运行 `75e17d9`、D03、D01、D04、D02、D07 首个切片、D05、D08、D09、diffusion 的 D09、main 合并以及分支头，全部为 22–25 ms/步、prefill 1.4–1.6 s；main（`d2f467c`）亦同。随后在确认 GPU 空闲的条件下对同一个 `bin-new` 二进制做 6 次交替复测：基线 23.0–24.5 ms/步、分支 21.6–23.0 ms/步，6 次运行文本逐字节相同。结论：代码没有回归；那两次慢运行是当时机器状态造成的测量异常（期间没有我的其他任务在运行；可能是 28.8 GB n-gram 表被页缓存逐出后按需重新读盘），异常也是第一轮 MTP 文本不一致的原因。

**引擎路径（`ConcurrentDecodeBench`，N=1 / N=4，每次 2 次重复，ABBA）**：

| 模型 / 后端 | N=1 tok/s 基线 → 分支 | N=4 合计 tok/s 基线 → 分支 | N=4 与单独运行一致 |
|---|---|---|---|
| 27B / `ggml_cuda` | 41.6、41.3 → 41.3、41.3 | 101.3、105.6 → 105.6、99.3 | 全部 8/8 |
| 27B / `cuda` | 31.0、31.0 → 31.1、30.7 | 70.6、67.6 → 70.5、65.9 | 全部 8/8 |
| Flash Next / `cuda` | 74.7、73.9 → 74.5、74.3 | 157.9、147.5 → 156.9、156.3 | 全部 8/8 |
| Flash Next / `ggml_cuda` | 62.7、62.6 → 62.7、62.6 | 见下 | 见下 |

Flash Next 在 `ggml_cuda` 上的 N=4 第一次测得分支 128.6 / 129.5（7/8）对基线 145.9 / 146.1（8/8）。逐提交二分时，用同样方式构建的基线 `75e17d9` 也得到 129.49（7/8），同一个基线二进制在两次进程中分别得到 129.7（7/8）与 146.8（8/8），说明这是运行间的双峰行为而不是代码差异。原因有两个，基线与分支都有：(1) 偶尔一次重复中，4 个请求之一在第 55 个 token 处提前结束（输出是单独运行的前缀，“len-only” 不一致），该次重复只生成 343 个 token，合计吞吐因此降为约 114–118；(2) 偶尔一次重复在完整生成 384 token 的情况下也只有约 113–118 tok/s。随后做 8 次交替运行（每次 3 次重复，共 24 次重复）：提前结束基线 2/12、分支 1/12；无提前结束的慢重复基线 1/12、分支 1/12；其余重复的均值基线 147.9、分支 147.4 tok/s。结论：没有回归；这两个现象是 Flash Next 在 `ggml_cuda` 上批量解码的既有问题（提前结束尤其值得单独排查），记录为待查。

**服务端端到端（`eng/serving-e2e.py`）**：
- `qwen3.8-27b-cuda-dflash2.json`（`ggml_cuda` + DFlash2）：两棵树均 13/14，`agent_loop` 在两棵树上都未通过（模型给出的修复不含期望的 `return a + b`，属于该量化模型的回答）；cached token 数逐轮相同；时延在波动范围内。
- `qwen3.8-flash-next-cuda.json`（`cuda` + 共享 MTP）：两棵树均 13/14，`stream_identity` 在两棵树上都未通过（同一 greedy 请求两次结果不同，即上文 MTP governor 的时序敏感性）；cached token 数逐轮相同（agent loop 0 / 459 / 504 / 560 / 667，multi-turn 0 / 3554 / 3577 / 3601 / 3622）；首个冷请求 TTFT 3.9 → 7.8 s 来自 8.7 节所述的持久化前缀缓存不对称（`bin-new` 新构建、缓存目录为空），其余场景时延相同或更低。

### 9.8 第二次与 main 合并（`4ded960`）

main 又合入 #432（Qwen 3.5 / 3.6 / 3.8 在 `</think>` 之后启用结构化输出语法）与 #433（推理阶段的遥测）。两者与分支无冲突；新代码不从环境变量读取配置，也不绕过统一执行契约（只在引擎中增加了推理阶段的遥测钩子），无需改写。合并后本地定向测试（Qwen35Thinking、Reasoning、Telemetry、OpenAI、ProtocolAdapter、ChatGeneration、InferenceEngine、UnifiedContract、AdmissionPlan、MultimodalInjector、ConfigurationScope）997 通过、0 失败。2×A40 复查：Qwen3.8-27B（`ggml_cuda`）与 Flash Next（`cuda`）的 greedy 文本与合并前的分支逐字节相同（41.2 / 67.4 tok/s）；Qwen3.8-27B + DFlash2 的服务端端到端 13/14（`json_object`、`json_schema` 通过；`agent_loop` 与基线相同地未通过），cached token 数不变。

### 9.9 Flash Next：MTP verify 变慢与 N=4 提前结束的修复

**MTP verify 变慢：页缓存冷启动时 PLE 表的后台复制。** 9.7 中“机器状态”的推测在本轮得到复现与定位：用 `posix_fadvise(DONTNEED)` 逐出两个分片的页缓存后运行 CLI（Flash Next，`cuda` + 共享 MTP，greedy 192 token），verify 每步 124–184 ms（热缓存 22.6 ms），prefill 4.2–7.6 s（热缓存 1.5 s），decode 26.6–51.5 tok/s（热缓存 78.6），文本也随之变化（governor 依据步时选择推测与否）。原因在代码里：加载时运行时把 28.8 GB 的 PLE n-gram 表在后台复制进进程内存（Linux 上内存足够时），复制方式是通过映射 `memcpy`；而同一模型的构造函数随后对该表的映射设置了随机访问建议（`MADV_RANDOM`），于是复制剩余部分的每次缺页只读 4 KB，在冷缓存下一次 CLI 运行结束时复制仍未完成；同时复制占用的是线程池线程，decode / verify 步内并行读取 PLE 行的 `Parallel.For` 得不到工作线程，只能在步自己的线程上逐个缺页，排在复制的 I/O 之后。（`TS_HOST_WARM_WAIT=1` 时复制在设置建议之前完成，2.5 s，因而不受影响。）

修复（`9ab6da9`）：`GgufFile.TryCopyMapped` 用文件句柄池以 8 MB 显式并行读取把表直接读入进程内存（不经过映射，不受页建议影响）；读取线程是专用线程（`GgufFile.RunReaders`），不再占用线程池；主机预热（`WarmFileRanges`）与 DeepSeek V4 Engram 表预热（`MappedTableWarm`）同样改用专用线程。无法解析到映射或读取失败时退回原来的映射复制。

冷页缓存下的 ABBA（每次运行前逐出分片的页缓存，new / fix / fix / new）与热缓存下的 ABBA：

| 运行 | 表复制 | prefill（2207 token） | decode | verify 每步 | 文本 |
|---|---|---|---|---|---|
| 冷，修复前 `bin-new`（2 次） | 运行结束时未完成 | 4067 / 6628 ms | 27.1 / 40.1 tok/s | 181 / 156 ms | 冷缓存变体 `a661d28e` |
| 冷，修复后 `bin-fix`（2 次） | 4.8 / 3.5 s | 1324 / 1347 ms | 81.0 / 81.9 tok/s | 21.9 / 21.2 ms | 与热缓存相同 `7715c19a` |
| 热，修复前 / 修复后 | — / 2.7 s | 1386 / 1316 ms | 82.2 / 79.9 tok/s | 20.8 / 22.4 ms | 均为 `7715c19a` |

**MTP 文本与普通 greedy 的关系（真实权重探针 `Qwen4ExpMtpVerifyRowsRealTests`）。** 在 `cuda` 上用共享 MTP 头、关闭 governor（每步都推测，结果与机器时序无关）服务 3 个 prompt，再把 MTP 流逐 token 喂给普通单行 decode 比较：每个 MTP token 都等于抽出它的 verify 行的 argmax（159/159、159/159、143/143，greedy 无损）；单行 decode 与 MTP 流在 157/160、160/160、142/144 个位置一致（≥ 97% 标准），不一致处都是近似平局（0.006–0.16 nat）；同一 MTP 运行两次逐 token 相同。说明真实模型的 verify 行与单行 decode 只在末位舍入上不同，没有状态错误；生产中 MTP 文本的运行间差异来自 governor 按实测步时决定推测与否，冷缓存时步时剧烈波动（已由上面的修复消除）。另测：hyper-connection 矩阵取 BF16（`TS_Q4E_HC_Q8=0`）或关闭 decode-once kernels（`TS_DENSE_FAST=0`）都不能使 MTP 与普通 greedy 在 2207 token 的 prompt 上相同，因而不是这两条路径的问题。服务端 `stream_identity`（同一 greedy 请求两次文本相同）在修复前后都未通过，原因仍是 governor 的时序依赖。

**N=4 提前结束的根因。** 先排除了几个假设（均在 2×A40 上用 `ConcurrentDecodeBench` 的新开关复现）：

| 实验（Flash Next，`ggml_cuda`，prompt 256，生成 96） | N 与单独运行一致 |
|---|---|
| 4 个请求同一步接纳（`ComputeGate` 门控，本轮默认） | 24/24 |
| N=2 / N=3 同一步接纳 | 8/8、12/12 |
| 第 4 个请求晚到 700 ms（`TS_CONC_LATE_MS`），混合步拆分 | 22/24（r0 在第 55 个 token 提前结束 2/6） |
| 同上，混合步为一次前向（`TS_UNIFIED_MIXED_FORWARD=1`） | 22/24（2/6） |
| N=2，第 2 个请求晚到 700 ms | 10/12（2/6） |
| 4 个请求同一步接纳，但 prompt 长度为 256 / 264 / 272 / 280（`TS_CONC_PREFILL_SKEW=8`） | 18/24（r0 每次都在第 55 个 token 结束，6/6） |

即与“prompt 与 decode 混在同一次前向”无关，也与 decode 行数无关。用合成模型与真实权重做逐位比较（`BatchedRowsBesideOtherPositionsTests`：序列 a 单独 decode 与在另一序列旁边 decode，teacher-forced，比较 logits）：直接 `cuda` 上 Qwen3.5、Qwen4Exp（含/不含 QSA）逐位相同；`ggml_cuda` 上 Mistral3 与 Qwen4Exp 合成模型逐位相同，Qwen3.5、LFM3 合成模型即使两序列位置相同也相差 5e-3 / 1.3e-2；真实 Flash Next 在 `ggml_cuda` 上 a 的第一行 decode 就相差 0.24–1.35（logit），与另一序列的位置无关（`TS_Q4E_HC_Q8=1` 时 0.24–0.63）。所以根因是：**`ggml_cuda` 按激活列数选择 kernel，几个序列同一步 decode 时每一行的数值与该行单独运行时不同**（浮点矩阵从 2–3 列起走 tensor core / cuBLAS 路径并把 BF16 矩阵的激活舍入为半精度，专家乘积走多 token kernel），r0 第 55 个 token 处 EOS 与继续之间是近似平局，扰动方式不同时就会翻转；4 个等长 prompt 时扰动恰好没有翻转它。直接 `cuda`（NVIDIA 上 Flash Next 的预设后端）的 decode kernels 按设计与行数无关，N=4 全部一致。

**修复。**
- `ConcurrentDecodeBench` 默认用 `ComputeGate` 让一次运行的所有请求在同一步被接纳（`TS_CONC_STAGGER=1` 恢复旧行为），消除测量中的“慢重复”（原因是第 4 个请求错过第一步、窗口被拉长）：N=4 合计 146.8–149.2 tok/s，24/24 与单独运行一致。新增 `TS_CONC_LATE_MS`、`TS_CONC_PREFILL_SKEW`、`TS_CONC_TRACE` 用于复现。
- 统一 step 中同时包含 prompt 块与普通 decode token 时，分为两次前向（先 prompt，其首 token 立即发布，再 decode）：decode 行只与 decode 行同批，按 decode kernels 计算（`TS_UNIFIED_MIXED_FORWARD=1` 恢复一次前向）。它不是本次提前结束的原因，但在直接 `cuda` 上保证了 decode 行与无 prompt 的步逐位相同（prompt 块超过 32 行时整批会走 GEMM 路径）；代价很小（晚到请求的那次接纳，非提前结束重复的均值 130.8 对 131.7 tok/s）。服务端 `concurrency_mixed` 重复 5 次：旧二进制、修复后、修复后一次前向均 5/5。
- `ggml_cuda` 的行不变 decode（`TS_GGML_ROW_INVARIANT_DECODE=1`，默认关闭；`GgmlBasicOps.SetRowInvariantDecode`）：共享运行时的 GGML 图构建器（`ggml_ops_graph_builder.cpp`，TensorSharp 自有代码，ggml 未改动）在 2–8 行的 decode 步中，把浮点（F32 / F16 / BF16）矩阵的乘积放到 broadcast 轴上（每行一次单列 `mul_mat_vec_f`），专家乘积逐行运行（GLM 5.3 span graph 的做法，`ggml_ops_precision_policy.h`）。合成模型在 `ggml_cuda` 上：Qwen3.5、LFM3 从相差 5e-3 / 1.3e-2 变为与单独运行逐位相同，`BatchedJoinBitwiseTests` 不变。Flash Next 的 N=4（prompt 长度 256 / 264 / 272 / 280，此前每次都在第 55 个 token 提前结束）：

| `ggml_cuda`，A40 | 关闭（默认） | 开启 |
|---|---|---|
| N=4 与单独运行一致（BF16 hyper-connection 矩阵） | 18/24、12/16 | 24/24、16/16 |
| N=4 合计 tok/s（BF16 hyper-connection） | 138.7–139.6 | 111.1–111.2 |
| N=4 合计 tok/s（`TS_Q4E_HC_Q8=1`） | 142.8–143.2 | 130.1–130.3 |
| N=1 tok/s（BF16 / Q8_0） | 62.6 / 67.4 | 61.9 / 67.0 |

  关闭 MoE 的近似捷径（`TS_MOE_ROUTE_TAIL_SKIP=0 TS_MOE_TIER_ADAPT=0`）而不开启该模式时仍为 12/16，说明这里的提前结束来自 `ggml_cuda` 的按列数选择 kernel，而不是 MoE 捷径。代价主要是浮点矩阵按行重复读取（BF16 hyper-connection 矩阵每 token 1.27 GB）与逐行的专家乘积，因此默认关闭，与 vLLM 的 batch-invariant 模式同为按需开启。量化矩阵保留 ggml 的乘积：曾尝试让单行乘积与一个全零行一起运行以避开 `mul_mat_vec_q` 单列的 small-K 布局（K < 128·vdr·qk/qi，Q2_K / Q3_K / IQ4_XS / Q2_0 为 4096），单请求慢 13%（Q8_0 hyper-connection）而测得的行没有变化，已撤回并在代码中记录。
- 仍然存在的差异：见 9.10。这里先前把剩余差异归于分层专家，那是错的——A40 上 Flash Next 的专家全部常驻；9.10 给出逐层定位后的真实原因与修复。

### 9.10 批量 decode 与单独运行逐位相同：剩余差异的定位与修复

9.9 末尾记录的“仍然存在的差异”（a 在另一序列旁边的第一行 decode 相差 0.2–0.57 / 0.24–1.15）不是分层专家造成的：A40 上 Flash Next 的专家全部常驻（两个后端都没有 tier），两项 MoE 捷径在测试中也已关闭。本轮用真实权重逐层、逐个乘积地定位（ggml `bb877c0` 未修改，2×A40；`RealFlashNextRowsBesideOtherPositions`、`RealFlashNextFirstLayerApart`，序列 a 单独 decode 与在 1 个或 3 个序列旁边 decode 比较 logits，对照组“a 单独运行两次”在每次运行中都逐位相同）。

**定位方法。** `CaptureLayersForTests` 取每层的行（层 L 的捕获在第 L 层开始处，即第 L−1 层的输出）；`ProductTapPrefixesForTests`（测试中 `TS_TEST_TAP_FILTER`）按名字前缀取每个权重乘积与层边界节点的第一行；`TS_TEST_APART_OTHERS` 设置 a 旁边的序列。注意：抽头是额外的图输出，会阻止 ggml-cuda 融合它所读的节点，并改变分配器的内存复用，因而本身会改变 ggml 上的结果（只抽前 15 层就让第 15 层的差异消失）——在下文的“无融合、无复用”模式之前，ggml 上的抽头结果只能用来缩小范围，不能直接当作观测。

**直接 `cuda`（Flash Next 在 NVIDIA 上的预设后端）。** 第一个分开的是第 0 层（共享专家的 Q5_0 down），第 2 层的 Q4_0 down 也一样：`CudaGraphExecutor.DenseRows` 不接 Q4_0 / Q5_0，它们的 decode 行走通用的常驻乘积，其 kernel 随行数变化。改为走 `DenseQ81Rows`（多行 kernel 每行与单行逐位相同；`Dsv4DenseRowInvarianceTests` 新增 Q2_0 / Q4_0 / Q5_0 用例，2..16 行逐位相同）。之后在 1 个与 3 个序列旁边（含 256 / 264 / 272 / 280 这一组）、BF16 与 Q8_0 hyper-connection 矩阵下都逐位相同，581 个节点逐个比较无差异。性能（四次运行中位数，交替运行）：单请求 77.3 / 77.4 对 76.6 / 76.7 tok/s，四请求合计 173.0 对 172.0 / 172.6 tok/s，没有代价。

**`ggml_cuda`（行不变模式，`TS_GGML_ROW_INVARIANT_DECODE=1`）。** 关闭 ggml-cuda 的全部融合（`GGML_CUDA_DISABLE_FUSION=1`，一个进程级、只读一次的开关）后逐位相同，因此差异来自融合的选择，而它取决于整张图，不取决于行：
- 乘积的融合（gate、up 与 GLU；乘积与 bias）只对单列（`dst->ne[1] == 1`）做，单独运行的步融合，批量的步不融合；
- 每个融合在分配器把输出放在某个输入之上时放弃（`ggml_cuda_check_fusion_memory_ranges`），而这由图的其余部分决定：第 15 层的注意力因此在 1 行与 2 行的图中走了不同的 kernel，误差 5.3e-5 并逐层放大；
- 从 3–4 列起 ggml-cuda 把 K-quant 与 IQ4_NL（行长 ≥ 2048）交给 few-row MMQ（tensor core 分块，舍入与 mat-vec 不同；Q3_K / Q5_K 从 3 列、Q4_K / Q6_K / IQ4_NL 从 4 列、Q8_0 从 5 列、IQ4_XS 从 6 列），mat-vec 在 5 列时改变 warp 布局：3 个序列旁边时第一个分开的是第 0 层的 Q4_K gate 乘积，而它的 IQ4_XS 乘积与 1 个序列旁边时的所有乘积都相同。

修复（只在行不变模式下，TensorSharp 自有的 `ggml_ops_graph_builder.cpp`）：
1. 1–8 行的 decode 图（含单行的步）把所有计算节点标为图输出：ggml 的融合匹配（`ggml_can_fuse_ext` / `ggml_can_fuse_subgraph_ext`）不会跨过一个输出节点融合，输出节点也各有自己的内存，于是单行与多行的步对每一行运行相同的 kernel。步的行数按权重叶子（及其视图）与专家的乘积计算——Qwen4Exp hyper-connection 的外积是两个激活的乘积，按列数算会把 4 行的步算成 16 行而保留融合。
2. 量化矩阵的 decode 行超过它保持单列布局的宽度时，按该宽度分组计算（Q3_K / Q5_K 每组 2 列，Q4_K / Q6_K / IQ4_NL 3 列，其余 4 列）。曾尝试所有量化矩阵都按 2 列分组：四请求慢 22%（102.2 / 102.3 对 130.4 tok/s），而且仍不相同（原因是上一条的行数统计），已撤回。
3. 原先只拆 GLU 融合的做法（复制 up 输入）被第 1 条取代并移除：它让单请求慢 4%，而注意力的差异仍在。

结果（真实权重，`TS_MOE_ROUTE_TAIL_SKIP=0 TS_MOE_TIER_ADAPT=0`，对照组逐位相同）：`ggml_cuda` 行不变模式下 a 在 1 个与 3 个序列旁边（提示 9–300，含 256 / 264 / 272 / 280、256 ×3、16 / 30 / 9）的每一行 decode 都与单独运行逐位相同，BF16 与 Q8_0 hyper-connection 矩阵下皆然；`RealFlashNextFirstLayerApart` 不加抽头时 48 层与 logits 逐位相同。代价（`ConcurrentDecodeBench`，Q8_0 hyper-connection，prompt 256 / 264 / 272 / 280，生成 96，每组四次，交替运行）：

| `ggml_cuda`，A40 | 默认 | 9.9 的行不变模式 | 本轮的行不变模式 |
|---|---|---|---|
| a 在 1 个 / 3 个序列旁边的 decode 行与单独运行逐位相同 | 否 | 否（相差 0.24–1.9） | 是 |
| 单请求 tok/s | 67.4 | 67.0 | 61.7 / 61.9 |
| 四请求合计 tok/s | 143.3 | 130.2 / 130.5 | 113.6 / 113.7 |
| 四请求与单独运行一致 | 16/16 | 16/16 | 16/16 |

  单请求的 8% 来自单行步不再融合；四请求的 13%（相对 9.9 的模式）来自 4 行的图不再融合（此前行数统计把它算成 16 行而保留了融合）与 K-quant 乘积的分组。“四请求与单独运行一致”这一列在默认与 9.9 的模式下本轮也是 16/16：它只检验 greedy 流，近似平局处翻转与否取决于扰动的具体数值，逐位检验才说明行是否与批次无关。BF16 hyper-connection 矩阵下的代价本轮未测。

**同一次前向 prefill 的提示。** 引擎同一步接纳几个请求时，它们的 prompt 在一次前向中 prefill：前向的乘积与专家按总行数选择 kernel 与分块，a 的提示与另外三个（264 / 272 / 280）一起 prefill 后，a 的第一行 decode 与 a 单独 prefill 后相差 2.0（直接 `cuda`）与 0.97（`ggml_cuda`），与等长的提示一起也相差 1.66 / 1.15。这就是直接 `cuda` 上四请求 greedy 仍有 12/16 不一致的原因（r0 前 55 个 token 相同，单独运行在第 56 个 token 处 EOS，批量运行没有停）。新增 `ExecutionOptions.UnifiedPromptsApart`（`TS_UNIFIED_PROMPTS_APART=1`，默认关闭）：统一步中每个请求的 prompt 块各自一次前向，然后再一起 decode。它只在提示的分块也与单独运行相同时成立——调度器按步的 token 预算切分提示，预算放不下所有等待的提示时会切得不同。`ConcurrentDecodeBench`（prompt 256 / 264 / 272 / 280，生成 96，每组四次）：

| 后端 | 默认 | `TS_UNIFIED_PROMPTS_APART=1` |
|---|---|---|
| 直接 `cuda`，四请求与单独运行一致 | 12/16（每次都是 r0） | 16/16、16/16 |
| 直接 `cuda`，四请求统计窗口 | 2.17–2.24 s（384 token，r0 没停） | 2.69–2.83 s（343 token） |
| `ggml_cuda` 行不变，四请求与单独运行一致 | 16/16 | 16/16 |
| `ggml_cuda` 行不变（9.9 的模式），四请求统计窗口 | 2.60–2.74 s | 3.21–3.33 s |
| `ggml_cuda` 行不变（本轮），四请求与单独运行一致 | 16/16 | 16/16（统计窗口口径 93.9 tok/s，不分开时 113.6） |

  窗口从最早的首 token 到最后一个 token：分开 prefill 时第一个请求的首 token 在它自己的前向之后就发布，其余三个提示的 prefill 落在窗口内，所以“合计 tok/s”按这个口径下降（直接 `cuda` 123.6 / 123.5，`ggml_cuda` 105.4），decode 本身并没有变慢；真正的代价是同时到达的请求中后几个的首 token 晚约 0.5–0.6 s。

**route-tail skip 按路由决定。** 托管的 host experts（`TensorGraphExecutor`）、GGML 的 tier（`ggml_ops_moe_hot_tier.cpp`）与直接 CUDA 的路由拆分 kernel（`ts_graph_moe_route_split`）都改为按每条路由自己决定是否跳过：一条在 tail rank 或更低、其专家不在设备 tier 中（无论是否被 staging）的路由被跳过。此前若另一行把同一专家路由得更高，这一行的 tail 路由会被保留（staging 的专家总被保留），使一行的和取决于同批的其他行。新增 `CudaMoeStagingKernelTests.TheRouteTailSkipDecidesEachRouteAlone`（同一行在旁边一行改变路由时，设备路由与发布给主机的路由表都不变）。committed PTX 用与基线相同的 nvcc 13.0.88（`eng/install-cuda-redist.py` 并行安装）重新生成：8 个 kernel 文件中只有 `tensorsharp_graph_kernels.ptx` 变化，且只在这个函数内。

**仍未覆盖（如实记录）。**
- 分层专家（显存放不下全部专家时）：staging 只取一步中前若干个不同的未命中专家（按槽位顺序），同一专家在一步中由设备 kernel 计算、在另一步中由主机计算，数值不同；自适应 tier（`TS_MOE_TIER_ADAPT`）随历史交换专家。A40 上 Flash Next 没有 tier，这些在本轮没有可测的场景。
- DeepSeek V4 / Strata 的 doorbell（`ts_moe_doorbell_publish_tail`，及其主机端的同一规则）仍按“每一行都把它路由在 tail 时才跳过”的专家级规则，与本轮无关，未改动。
- 同一提示被切成不同分块时（见上），prefill 的结果不同；行不变只覆盖 decode 与短 verify 窗口（≤ 8 行）。
- 默认行为不变：行不变模式与分开 prefill 都需要显式开启。

**验证**（2×A40，ggml `v1.1.1` `bb877c0` 未修改；直接 CUDA kernels 由 VM 上的 nvcc 13.2 编译，committed PTX 由 nvcc 13.0.88 生成）：
- 真实权重（Qwen3.8 Flash Next GSQ-RCO Q2_0）：`RealFlashNextRowsBesideOtherPositions` 在直接 `cuda` 与 `ggml_cuda`（行不变模式）上、BF16 与 Q8_0 hyper-connection 下通过：每个 decode 用例逐位相同；两个“一起 prefill”的用例按设计只报告（直接 `cuda` 1.66 / 2.02，`ggml_cuda` 0.85–1.38），不计入断言。`RealFlashNextFirstLayerApart`（`ggml_cuda`，旁边 256 / 264,272,280 / 256,256,256 / 16,30,9，无抽头）通过。
- 合成模型与 kernel：`BatchedRowsBesideOtherPositionsTests`（qwen35、qwen4exp、qwen4exp-qsa 在两个后端，mistral3、lfm3 在 `ggml_cuda`；1 个与 3 个序列旁边）、`BatchedJoinBitwiseTests`、`UnifiedContractStandaloneTests`（含新的 `PromptsAdmittedTogetherForwardApartWhenAsked`）、`CudaMoeStagingKernelTests`（含新的 `TheRouteTailSkipDecidesEachRouteAlone`）共 39 个通过；`Dsv4DenseRowInvarianceTests` 33 个通过。
- 本地（云端容器，ggml-cpu）：Unified / BatchExecutor / InferenceEngine / Scheduler / ExecutionOptions / Batched 过滤 349 个：279 通过、0 失败、70 跳过（GPU 测试，不计为通过）。
- 本轮没有重跑 A40 上的全量 CUDA 套件，也没有在 Metal、MLX、Vulkan 上运行；分层专家没有可测的场景（见上）。
