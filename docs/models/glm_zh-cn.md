# GLM-5.x（`glm-dsa`、`glm5next`）

> **多 GPU 模式选择：** 整层放置使用 `--layer-split N`，支持的张量并行使用 `--tp N`。未配置两种模式时默认单设备。GLM-5.3-Flash（`glm5next`）还能在共享解码运行时上同时使用两者（`--tp T --layer-split P`），并在 `ggml_cuda` 上通过 `--tp-node-id` 和 `--tp-peers` 使用两种多节点模式，N 为每个节点的 GPU 数量（自 2026-12-17 起多节点加载同样运行在共享解码运行时上，见[跨节点](#跨节点)）。较早的 `glm-dsa` 变体仍仅支持单机。见[多节点指南](../multi-node-inference.md)；下文单机历史测量不代表多节点性能。

[← 返回模型索引](README_zh-cn.md) | [English](glm.md)

GLM-5.2 是一个 744B 参数的 MoE 模型（256 个路由专家，top-8，外加 1 个共享专家），
构建在 **DeepSeek 稀疏注意力**之上：带权重吸收的 Multi-head Latent Attention，
再加一个 "lightning indexer"，由它决定每个 query 可以看见哪些已缓存的 token。
官方宣称上下文：1M token。GGUF 架构 id 是 `glm-dsa`（加载器也接受 `glm_dsa`）。**GLM-5.3** 是同一套层结构的
新版本，整页内容对它同样适用——见[下文专节](#glm-53glm-dsa)。**GLM-5.3-Flash**
（`glm5next`）只运行在共享解码运行时上，覆盖所有后端与放置方式；它的旧引擎（本页描述的 `glm-dsa` 两套实现中的 Flash 代码，外加一个直连 CUDA 引擎）已于 2026-12-17 在 S11 阶段删除——见[下文专节](#glm-53-flashglm5next)。
也支持较新 GGUF 使用的 `glm5-next` 架构名；元数据按文件的实际前缀读取，
聊天协议统一使用 GLM-5.3-Flash。

## 这一层长什么样

| 部件 | 形状（GLM-5.2） | 说明 |
|---|---|---|
| 注意力 | MLA，64 个 query head，1 个 key head | `q_lora_rank` 2048、`kv_lora_rank` 512、`n_embd_head_k/v_mla` 256、`n_rot` 64 |
| KV 缓存 | **每层每 token 只有一行 576 宽** | `kv_lora_rank + n_rot`；逐 head 的 K/V 解压被折进了 query（`attn_k_b`）和输出（`attn_v_b`） |
| DSA indexer | 32 head × 128，top-k 2048 | 对每个已缓存 token 打分；只有 top-k 能进入注意力掩码 |
| indexer 层 | 78 层里的 21 层 | 第 0、1、2 层，之后从第 6 层起每隔 4 层；中间的层复用上一个完整层的选择 |
| MoE | 256 专家，top-8，`n_ff_exp` 2048 | sigmoid 门控，路由 bias **只影响选择**，权重重归一化，路由分支 ×2.5 |
| Dense 层 | 前 3 层 | 普通 SwiGLU，`feed_forward_length` 12288 |
| NextN / MTP | 末尾 1 个块 | `block_count` 把它算在内；主干图跑的是 `block_count - nextn_predict_layers` 层。传入 `--spec` 时用于[投机解码](#nextn--mtp-投机解码)，否则不加载 |
| RoPE | NORM，base 8e6，无 YaRN | 作用在 Q 的 64 宽 rope 切片和单个 K 的 rope 尾部 |

注意力 softmax 的缩放是 `1/sqrt(n_embd_head_k_mla)` = 1/16 —— 用的是**解压后**的
head 尺寸，而不是 576 宽的缓存行。

## TensorSharp 如何运行它

GLM-5.2 与 GLM-5.3（`glm-dsa`）由两套实现运行，都复现 llama.cpp 的 `src/models/glm-dsa.cpp`：

- **GGML 后端**（`--backend ggml_cuda` / `ggml_vulkan` / `ggml_cpu` / `ggml_metal`）
  走**原生整模型执行器**（`TensorSharp.GGML.Native/ggml_ops_glm_dsa.cpp`）。它自己
  加载分片 GGUF；在 CUDA 或 Vulkan 上通过 `--layer-split N` 将整层放到 N 张本地
  GPU（226 GiB 放不进单卡）。未配置两种并行模式时默认单设备。它在设备上持有
  MLA 与 indexer 缓存，并通过 `ggml_backend_sched` 每个 ubatch 只提交**一张**
  ggml 图；再配一个按形状索引的 LRU 图缓存，于是稳定态 decode 只是重放一张已分配
  好（在 CUDA 上还是已捕获）的图。
- **`--backend cpu`（100% 托管）和 `--backend cuda`** 走
  `TensorSharp.Models/Models/GlmDsa/*` 里的逐算子路径，建立在共享的 `Ops` /
  `ManagedQuantizedOps` / `CudaQuantizedOps` 之上。它同时也是原生执行器的参考
  实现；在 GGML 后端上用 `TS_GLM_NATIVE=0` 可以切到它做 A/B 对比。

2026-12-15 之前，GLM-5.3-Flash（`glm5next`）也运行在这两套实现上，`--backend cuda` 上另有一个
直连 CUDA 引擎（在该后端上一直沿用到 S6c 阶段）。现在它在所有后端与放置方式上运行于共享解码运行时，包括 `--backend cpu`、
`ggml_vulkan` 与多节点 `ggml_cuda`（见 [GLM-5.3-Flash](#glm-53-flashglm5next)）。S11 阶段（2026-12-17）删除了两套实现中的
Flash 代码与该直连 CUDA 引擎：`GlmDsaModel` 与原生执行器只服务 `glm-dsa`，两者都会拒绝 `glm5next` 文件。本节其余部分直到
[环境变量](#环境变量)描述的是 `glm-dsa` 引擎，下面那段 GLM-5.3-Flash 历史记录除外。

### `--backend cpu` 上的 GLM-5.3-Flash

> 历史记录。本小节记录的是 GLM-5.3-Flash 最初在旧引擎的托管逐算子路径上运行的情况（2026-09）。S11 阶段删除了
> 这条路径的 Flash 代码，包括下面的 NoPE MLA 分支与限定范围的布局检查：`GlmDsaModel` 现在会拒绝 `glm5next` 文件，
> 以及 `rope.dimension_count` 为 0 的 `glm-dsa` 文件。`--backend cpu` 上的 GLM-5.3-Flash 运行共享运行时系列
> （见 [GLM-5.3-Flash](#glm-53-flashglm5next)），它与这条路径不同，超出稀疏预算后会像其他后端一样对 indexer 做池化选择。
> 下面的加载器修复（`IQ2_XS` / `IQ4_XS` 支持与文件映射的量化权重）对所有模型生效，至今仍然适用。

要把 `glm5next` 跑到纯 C# 后端上，一共修了四处问题，其中三处是静默失败或干脆跑不完，
而不是干净地报错：

- **NoPE MLA。** GLM-5.3-Flash 的 `rope.dimension_count = 0`：任何地方都没有 rope
  分量（非 Flash 的 GLM-5.3 仍然是 base 8e6、`n_rot` 64 的 RoPE NORM），
  `n_nope == n_embd_head_k`，压缩后的 latent 本身就是整行缓存。GLM-5.2 的路径会把每个
  head 拆成 NoPE 段与 RoPE 段，于是切出了一个零宽切片并抛异常。当时
  `GlmDsaModel.Attention` 改为与原生执行器的 `hp.n_rot == 0` 分支保持一致：
  query 与 key 都不再有 pe 分量，不分配 `_kPeCache`，注意力**和** DSA 索引器都不做 rope，
  打分只剩被吸收的那一项。
- **MLA 权重吸收检查**原本要求 45 个主干层每层都有 `attn_k_b` / `attn_v_b`。glm5next
  只在 12 个全注意力层上带这两个张量（从第 3 层开始），因此一个完好的 checkpoint 会在
  第 0 层被拒绝。该要求随后被限定为只作用于全注意力层。
- **`IQ2_XS` 与 `IQ4_XS` 此前没有托管支持**，加载器只能把它们展开成 F32——对这个模型
  就是 765 GB。加载不是失败，而是永远跑不完。现在两者都有托管反量化实现（与 ggml 自身
  逐位对比验证），并有直接的 `x Q8_K` 点积内核。
- **`BackendType.Cpu` 是唯一没有出现在 `CanUseFileMappedQuantizedWeights` 里的后端**，
  因此只有它会把每个量化张量复制进新分配的匿名内存，而不是直接做文件映射。

现在加载会打印 `Quantized: 103255 MB (103255 MB file-backed), F32: 983 MB`，
约 48 秒完成，其中大部分是页缓存预取。

**性能。** 在 122 CPU 的机器上，22 token 提示、输出 16 token：

| | prefill | decode |
|---|---|---|
| `cpu`，标量 i-quant 点积 | 0.9 | 0.4 |
| `cpu`，AVX2 i-quant 点积 | **3.1** | **1.6** |
| `ggml_cpu`，同文件同机器 | 17.7 | 3.9 |

约 89% 的时间花在 MoE 专家路径上——每个 token 要做 8 专家 x 3 矩阵 x 45 层的小矩阵乘法。
这部分不在 `Linear` 计时桶里，所以内置的耗时分解会把它显示成 “Other”。直接的
`IQ2_XS` / `IQ3_XXS` 点积去掉了 F32 展开；把它们向量化
（`VecDotIq2XsQ8KAvx2`、`VecDotIq3XxsQ8KAvx2`，一个 ib32 占一个 256 位通道，符号用
VPSIGNB 施加在**激活**而非码本上）才补上了剩下的大部分差距。当时 prefill 仍比
`ggml_cpu` 慢约 5.7 倍，decode 慢约 2.4 倍。

**质量：接近，且 token 差异来自近似平局而非缺陷。** 直接比较 **prefill** 的 logits
（用 `TS_DUMP_LOGITS`，它不会导出预热的那几次前向——拿预热结果去比等于在一个无意义的
token 上比较两个执行器；测量时它导出的是第一次非预热前向，现在导出的是决定第一个生成 token 的
logits，即提示词的最后一行）：

- 在 154880 词表上余弦相似度 **0.9567**；
- 原生 argmax 为 `1986`（18.71），`16360` 为 18.60——两者只差 0.11；
- 托管路径把两者的顺序调了个个儿，原生的首选在托管侧排**第 2**。

这就是贪心解码文本不同（`Simple arithmetic question, user wants a brief answer.</think>2+2 = `
对 `This is a simple arithmetic question. The user wants a brief answer. 2`）而推理内容
一致的原因。在 2 bit 下，逐算子执行器与融合执行器会因为很小的数值差异选到不同的专家，
这与批量融合 decode 同逐条 decode 结果不同是同一个效应（见[并发请求的服务方式](#并发请求的服务方式)）。0.96 的余弦与这个解释相符，但并不
构成证明：它低于更高精度 checkpoint 应有的 ~0.999，而机器上没有更高精度的
GLM-5.3-Flash GGUF 可作对照。那条托管路径是用于 A/B 的参考实现，而不是逐位对齐的实现。

分片 GGUF 由 `GgufFile` 自己处理（`split.count` / `-00001-of-000NN`），因此仓库里
任何模型现在都可以跨多个文件存放。

### 张量并行

**用 `--layer-split N` 将整层分配到 N 张本地 GPU。** 加载器测量空闲显存并均衡各设备占用。
未配置时默认单设备。所选设备装不下模型时，加载器会拒绝并给出所需的 `--n-cpu-moe N`。

`--tp N`（或 `TENSORSHARP_TP_DEGREE`）是另一种模式：让**每一层都跑在每一张 GPU 上**，
切分的是层*内部*的权重，于是 decode 时每张卡只需要读 1/N 的权重，而不是依次走完全部。
切分方式沿用仓库其它模型一致的 Megatron column/row 模式：

| 部件 | 切法 | 集合通信 |
|---|---|---|
| 注意力 head | `attn_q_b` / `attn_k_b` / `attn_v_b` 按列并行，`attn_output` 按行并行 | 每层一次 all-reduce |
| 路由专家 | `ffn_gate_exps` / `ffn_up_exps` 按列并行，`ffn_down_exps` 按行并行 —— **每个专家都按行切开，专家本身不在 rank 之间分配** | 每层一次 all-reduce |
| 路由器、norm、indexer、共享专家、dense 层 | 复制 | 无 |
| MLA 与 indexer 缓存 | **复制——每个 rank 各保留一份完整长度的副本。** 576 宽的 MLA 行由所有 head 共享，没有可按 head 切分的部分；这正是 `--tp N` 会把 KV 占用放大 N 倍、并把能装下的上下文压小的原因 | 无 |

切专家的**隐藏维**而不是切专家的 **id**，是这件事能成立的关键：`ggml_mul_mat_id`
要求同一个 token 选中的专家 id 互不相同，而按 id 切分就必须给"本 rank 没有的专家"
编造出重复的 id。按行切分让路由器的全局 top-8 在每个 rank 上都仍然有效，不论路由
如何倾斜每个 rank 都恰好承担 1/N 的工作量，而且省下的不只是显存，还有 1/N 的算力。

一个 rank 的 down 投影切片是横着切每一**行**的，所以它以完整的量化块为单位；如果某个
模型的专家隐藏维不是 N 个整块，那就保持专家完整、只切 head（结果依然精确，只是慢一些）。
`TS_GLM_TP_SHARD` 可以单独选择两半（1 = head，2 = 专家，3 = 两者都切），
`TS_GLM_TP_OVERSUBSCRIBE=1` 允许多个 rank 共用一张 GPU —— 单卡机器上就是这样验证
切分正确性的。

GLM-5.2 与 GLM-5.3（`glm-dsa`）的原生张量并行仍**仅支持本地单进程**，
会拒绝 `--tp-node-id` / `--tp-peers`。GLM-5.3-Flash（`glm5next`）的 `--tp N` 运行共享运行时的
按 rank 计算图（见[放置方式](#放置方式)），两种多节点模式也运行在同一个运行时上（见[跨节点](#跨节点)与
[多节点指南](../multi-node-inference.md)）。

### 并发请求的服务方式

原生执行器把所有缓存都留在设备上，所以一个请求的状态就是一个原生 **slot** ——
每层完整的一套 MLA 与 indexer 缓存，外加它自己的 `n_past`；把请求绑定到 slot 只是
切换活动 slot，不搬运任何 KV 字节（`GlmDsaModel.PerSeqCache.cs`，与 DeepSeek V4.1
使用同一套契约）。每个 slot 的计算图独立缓存与捕获，因此并发请求各自重放自己那张
已捕获的 CUDA 图，而不会重建、也不会重放别的请求里写死的缓存地址。

每个 slot 都容纳一整段上下文。未设置 `MAX_CONTEXT` 时，加载器按一个 slot
（`TS_GLM_PLAN_SLOTS`，默认 1）确定上下文长度，其余显存留给计算图，而计算图里的 DSA
掩码随上下文增长（旧 GLM-5.3-Flash 引擎在六张 A40 上：`--layer-split 6` 为 1,034,240 个 token，
`--tp 6` 为 143,872）。超出规划数量的 slot 只有在它落到的每张卡上都还能再放下一张与
已缓存最大计算图一样大的图、外加 1 GiB（`TS_GLM_SLOT_HEADROOM_MB`）时才会被接纳。
一个都接纳不了时，新请求先接管空闲的主 slot，再接管某个被保留会话的 slot，否则排在
队列最前面，等某个运行中的请求结束，服务器会记录一次它在等待。2026-09-29 之前，四个
并发请求中的第三、第四个会以 "GLM sequence-slot allocation failed (device memory
exhausted?)" 失败；在层切分下，第三个额外 slot 还让 0 号卡连它自己请求的第一张预填充
计算图都差 116 MiB 放不下。这项接纳保护的是请求当前在用的计算图，而不是它们之后的增长：
要以完整上下文同时服务 N 个请求，请设置 `TS_GLM_PLAN_SLOTS=N`（加载器随之按 N 个 slot
确定上下文长度），或把 `MAX_CONTEXT` 设为会话实际需要的长度。

按 token 批处理的**分页**路径是刻意不实现的：MLA 每个 token 只存一行压缩表示，
DSA indexer 又要对同一段连续历史打分，根本没有分页 KV 布局可批。取而代之实现的是
**批量融合 decode**：一张图、来自 N 个序列各一个 token，所有投影、路由器、专家与
LM head 在整批上只跑一次，只有写缓存、indexer 打分和 softmax 按 token 展开——于是
N 个并发请求之间只读一遍权重，而不是各读一遍。在这台 3 卡机器上实测：四个并发的
200 token 补全，**合计 75.2 tok/s，而单流为 41.6**（1.81×），每条流 18.8 tok/s。

它默认开启，与其他实现了它的系列一致；`TS_BATCHED_FUSED_DECODE=0` 可将其关闭。批量图只在单个 rank 上运行，因此在 `--tp`
下它会拒绝，请求改为逐序列 decode。它的代价是精确性：批处理改变
了每个 GEMM 的形状，CUDA 因此选择不同 kernel，结果的最后几位会不同——与逐条路径的
首个偏差出现在第 1 层，相对量级 2e-8。稠密模型里这点差别看不见，但这 78 层里有 75
层要在几乎并列的分数上做 256 选 8 的 top-k，最后一位的差别会翻转边缘专家，到 LM
head 时 logits 已经差到 O(1)——在 2 bit 权重上这就是肉眼可见的另一段续写，而不是
舍入抖动。在 CPU 后端（kernel 不随批大小切换）上，批量与逐条 decode 逐位相同。

设置 `TS_BATCHED_FUSED_DECODE=0` 时并发依然可用而且精确：引擎交替执行每个序列的整图
前向，四个并发补全的结果与依次执行同样四个提示逐字节相同，只是权重要按序列各读一遍。

跨请求的前缀复用走 Radix 前缀缓存。在原生执行器上，每个已结束请求的 slot 都会作为保留项
留下来，之后以相同 token 开头的请求直接接管它，而不必重新 prefill，因此 N 个并行会话各自
为下一轮保有自己的 slot。显存按从旧到新的顺序收回保留的 slot：没有空间分配 slot 的新请求，
或放不下的计算图（更长的上下文、更大的批），会释放一个保留 slot，而不是失败。glm-dsa
最多可以把这样的 slot 回退 16 个 token。共享运行时上的 GLM-5.3-Flash 则通过运行时前缀缓存与提示末尾检查点
复用提示（见[共享运行时上的服务](#共享运行时上的服务)）。`--no-prefix-cache` 会关闭这一切。

### 稀疏注意力这条路

当已缓存 token 数小于 `attention.indexer.top_k` 时，indexer 其实什么也去不掉——
对 `n_kv <= k` 求 top-k 会保留每一个 cell——所以 TensorSharp 干脆跳过打分，直接做
稠密注意力。这是同一个函数的廉价算法，也正因如此短 prompt 不必为 DSA 付出任何代价。
那些步骤里 indexer 的 **key 仍然会写进缓存**，因为后面更长的一步要给它们打分。

超过 top-k 之后，图会构建完整的 indexer：rope、Walsh-Hadamard 旋转、
`ggml_lightning_indexer`（后端没有该 kernel 时用等价分解），`ggml_top_k`，以及一张
先全部掩掉、再在选中位置解掩、最后加回因果掩码的注意力掩码。

**Hadamard 旋转是刻意复现的。** 它是作用在点积两侧的正交对合变换，在精确算术下会
相互抵消——但 indexer 的 key 缓存是 F16，先旋转再舍入能把误差均匀摊到 128 个维度上。
去掉它会改变一个 2741 token 的 prompt 上 top-k 选中的 token，从而破坏与 llama.cpp
的逐 token 一致；复现它则恢复了 6/6。

## NextN / MTP 投机解码

GLM-5.2 的官方 checkpoint 自带 **NextN 块**——`block_count` 是 79，
`nextn_predict_layers` 是 1，因此 `blk.78` 是一个完整的 glm-dsa 解码块（MLA 注意力、
带共享专家的 256 专家 sigmoid 门控 MoE），外面套着 deepseek 系的 NextN 接线：

```
h_mtp  = shared_head_norm( block( eh_proj( [ enorm(embed(t)) ; hnorm(h) ] ) ) )
logits = lm_head(h_mtp)
```

其中 `h` 是主干经过 **`output_norm` 之后**、`t` 前一个 token 的隐状态。该块由 token *t*
预测 token *t+1*，把它链式展开就得到一个草稿窗口，主干再用一次批量前向完成验证。
CLI 与服务端都用 `--spec` 启用，无需下载任何额外文件：

```bash
# CLI —— 单轮输入、chat REPL 或多轮 JSONL 运行
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model models/GLM-5.2-UD-IQ2_XXS-00001-of-00006.gguf \
    --backend ggml_cuda --n-cpu-moe 20 --spec --chat

# 服务端
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model models/GLM-5.2-UD-IQ2_XXS-00001-of-00006.gguf \
    --backend ggml_cuda --n-cpu-moe 20 --spec
```

`--spec-draft N` 与 `--spec-pmin X` 在两端都用来调节草稿窗口与置信度阈值（见[实测](#实测)）。
验证时每个输出 token 都取自主干的某一行，且用的是本次运行所配置的采样器——`--temperature 0`
下是 argmax，`--chat` 下是聊天采样器——因此投机不会改变 token 来自哪个分布，只改变得到它
需要几次前向。

有三点必须说清楚，因为弄错了不会报错：

- **草稿块走稠密注意力。** 它带有 lightning indexer 权重（`blk.78.indexer.*`），但
  llama.cpp 的 `graph_mtp` 构造的是普通 MLA 注意力输入，从不读取它们——而且该块也没有
  可供打分的 indexer key 缓存。在这里跑 indexer 得到的是另一个模型，而不是更快的模型。
- **它借用主干的词嵌入表与 LM head。** GLM-5.2 既没有 `nextn.embed_tokens` 也没有
  `nextn.shared_head_head`。这两个张量在 llama.cpp 中同样是可选的，存在时这里也会使用。
  正因为是「借用」，`--tp N > 1` 下会拒绝起草：那时主干的 head 是按列切分的，草稿会只读到
  某个 rank 的词表切片。
- **草稿块的 KV 缓存永远不需要回滚。** catch-up 总是从已验证位置往后重写，所以被拒的
  投机行在被任何人读到之前就已被覆盖。又因为 glm-dsa 没有递归状态，部分被拒的验证会
  保留主干中已接受前缀的 KV，只回退位置计数——省掉的正是长上下文下回滚的主要开销。

**默认关闭是有原因的。** 该块是一整个解码层——IQ2_XXS 下约 3 GiB——会和 KV 缓存争抢
loader 用来确定上下文长度的同一块显存，因此原生 loader 只在模型加载前设置了
`--spec`（环境变量 `TS_SPEC`）时才加载它。这也是为什么这个开关必须写在命令行上、而不能
事后再切换，以及为什么把它加到一条本来刚好放得下的命令上，会让 loader 最终确定的上下文
变短。loader 与调度器用同一条规则读取 `TS_SPEC`——只有 `1`、`true`、`yes` 或 `on`
表示开启——因此 `TS_SPEC=false` 不会把该块调入显存。

### 实测

2× RTX PRO 6000 Blackwell（各 97 GiB），GLM-5.2-UD-IQ2_XXS，`--n-cpu-moe 20`，
21 token 提示，生成 160 token，贪心（`InferenceWeb.Tests/GlmDsaSpeculativeModelTests.cs`）。
基线取三次的中位数（17.93 / 17.96 / 18.05 tok/s）——host 侧的专家矩阵乘是这组对比里
噪声较大的一半。

| 配置 | decode（5 轮） | 相对基线 | 草稿接受率 | 每次验证的草稿数 |
|---|---|---|---|---|
| 纯贪心 | 17.96 / 18.33 / 20.42 / 20.37 / 18.56 tok/s | 1.00x | — | — |
| `--spec`（k=8，pMin 0.75——实测时的默认值） | 20.50 / 25.68 / 25.83 / 25.85 / 23.52 tok/s | 1.14 / 1.40 / 1.27 / 1.27 / 1.27x，**中位数 1.27x** | 93.8% | 1.59 |
| `--spec --spec-draft 4 --spec-pmin 0.55` | 22.35 / 26.99 / 25.86 / 26.81 / 25.89 tok/s | 1.24 / 1.47 / 1.27 / 1.32 / 1.39x，中位数 1.32x | 75.0% | 2.04 |

整套基准跑了五轮：一轮不足以把 5% 的调优效果和噪声区分开。

**关于调优。** 更窄的窗口配更低的阈值在每一轮（以及 `--n-cpu-moe 34` 的变体）里都是最好或
并列最好，平均约 4%——但幅度和稳定性都不足以固化成模型级默认值：只单独调阈值、窗口仍为
k=8 时，四轮里赢三轮输三轮。这两个参数是相互作用的，要一起扫描。无论如何
`SpeculativeExecution` 里的运行期成本裁判都会实测这一对组合，不划算就停用起草。

窄窗口为什么有用：这里的验证摊薄效果特别好——主干把路由专家读一次就服务整个窗口：

| 验证行数 | 耗时 | 相对 1 行 decode | 折合每 token |
|---|---|---|---|
| 1 | 95.6 ms | 1.00x | 1.00x |
| 2 | 121.4 ms | 1.27x | 0.64x |
| 3 | 147.5 ms | 1.54x | 0.51x |
| 5 | 190.8 ms | 2.00x | 0.40x |
| 9 | 285.2 ms | 2.98x | 0.33x |

多推一行投机大约只花四分之一个 decode step，因此期望接受率远低于 50% 时仍然划算。0.75
阈值实际做的事是在第一个 token 之后就把草稿链切断（每次验证只有 1.59 个草稿）；调低它会
拉长链条，而限制窗口则给「链条最终被拒」的代价设了上界。两者单独用都不能稳定优于默认值，
合起来才行。

这个平衡点还会随 MoE 卸载比例移动，所以有必要知道自己的机器落在哪一侧。`--n-cpu-moe 34`
（84.4 GiB 专家在 host 上）时：

| 配置 | decode | 相对基线 |
|---|---|---|
| 纯贪心 | 12.57 tok/s | 1.00x |
| 默认值 | 14.57 tok/s | 1.16x |
| `--spec-draft 4 --spec-pmin 0.55` | 14.78 tok/s | 1.18x |

卸载得越多，1 行基线被拖慢的幅度大于宽验证被拖慢的幅度，曲线因此变平（那里 2 行验证是
1 行 decode 的 1.16 倍，而不是 1.27 倍），各配置随之收敛。

这些运行早于当前的逐 token 阈值：对这个 NextN 块这样的逐 token 草稿头，`--spec-pmin`
现在默认为 0.15（上面几张表实测时为 0.75），而 GLM-5.2 尚未在 0.15 下重新实测。表中的
“默认值”行指的是 k=8、pMin 0.75 的配置。

### 贪心输出与浮点

每个输出 token 都取自**主干**的某一行，因此投机不会改变 token 来自哪个分布——只改变得到
它需要几次前向。但它确实改变了**算术**：K+1 行的验证让主干的矩阵乘运行在与 1 行 decode
不同的 batch 尺寸上，从而选中不同的 kernel 与归约顺序。

在 GLM-5.2 上这并非不可见。2 bit 权重、256 专家 top-8，路由 logit 的最后一位差异会改变
**实际激活哪些专家**，78 层会把它放大。对 140 个验证行与逐 token decode 的实测：**2.9%**
的行 top-1 token 不同（logit 最大差 2.6），因此长贪心生成最终会走向另一条同样合理的分支。
这与[张量并行一节](#张量并行)描述的是同一种效应，而测试把它**不是**来自哪里也钉死了：

- 抓取隐状态本身是免费的：单 token 下抓隐状态的前向与普通前向**逐位相同**（最大差恰为 0）；
- 关闭起草后跑完整条投机循环——同样的缓存记账、同样的 catch-up、同样的回退——与贪心**完全一致**。

也就是说，该效应来自 batch 尺寸而非投机本身。如果需要与非投机贪心逐 token 一致，就不要
打开 `--spec`。

## 数值一致性

在同一台机器上，用 GLM-5.2-UD-IQ2_XXS（226 GiB）对比 `llama.cpp b200-9731ad3`，
输入**记录下来的** prompt token id，从而把前向过程与分词过程隔离开
（`.parity/gen_ref_glm.py`、`InferenceWeb.Tests/GlmDsaParityTests.cs`）：

| 后端 | 与 llama.cpp 逐 token 一致的 prompt 数 |
|---|---|
| `ggml_cuda`，3 张 GPU | 与同后端的 llama.cpp **6/6**（5 个短 prompt + 1 个走稀疏路径的 2741 token prompt） |
| `ggml_cpu` | 3/3 |
| `cpu`（100% 托管） | 1/1 |

**"同后端"这个限定是必要的**：在那个 2741 token 的 prompt 上，llama.cpp 自己的 CPU
与 CUDA 构建在第 5 个生成 token 上就不一致（`1467` 对 `8543`，两边读起来都是
"The … is a summary"），而 TensorSharp 会精确复现它当前所跑后端的那一个——在
`ggml_cpu` 上给出 CPU 的答案，在 `ggml_cuda` 上给出 CUDA 的答案。金标准是从一台 CPU
llama-server 上抓的，所以在 GPU 上跑校验时那一条会显示为不匹配。让这个 prompt 如此
敏感的正是 DSA 选择：indexer 的 key 缓存是 F16，在 2741 token 处 top-2048 里有两个
候选足够接近，分数上最后一位的差别就会把它们的顺序换过来。

张量并行与批量 decode 的切分用同样的方式验证，只是放在合成模型上，可以卡到严格得多
的标准：在 CPU 后端上 `--tp 1..4` 与批量 decode 与单 rank、逐条执行的路径**逐位相同**，
在 CUDA 上七种 head/专家切分组合全部逐 token 复现 golden 续写（校验工具里的
`--batched` 与 `TS_GLM_TP_SHARD`）。

`InferenceWeb.Tests/GlmDsaTinyModelTests.cs` 不需要下载 226 GiB 也能覆盖这套架构：
它会构造一个确定性的 1.9 MB `glm-dsa` GGUF，块结构与真模型相同（`top_k` 取 8，
所以 24 token 的 prompt 已经走稀疏路径），再用在该文件上从 llama.cpp 抓下来的
golden 校验贪心续写。

### 张量并行的实测数字

同样 3 张 GPU、GLM-5.2-UD-IQ2_XXS，`--tp 3`（head + 专家行）对比按层切分模式：

| 测试 | 按层切分 | `--tp 3` |
|---|---:|---:|
| pp2048 | **896.8 t/s** | 502.8 t/s |
| tg64 | **43.9 t/s** | 16.2 t/s |

动手之前有两点要清楚。第一是精确性：切开注意力会把一次 GEMM 变成各 rank 局部和的
加总，残差因此在最后几位上不同——和上面的批量 decode 完全一样，75 层 256 选 8 的路由
会把这点差别放大成 2 bit 权重上另一段续写。对着记录下来的 llama.cpp 金标准，按层切分
复现 6 条记录中的 5 条，`--tp 3` 复现 6 条中的 3 条；不同的那些 token 都是几乎并列的那种。第二
是速度，原因在互连：每层需要两次
对 `[6144, n_tokens]` 隐状态的 all-reduce，而这些卡是 PCIe 直连、没有 NVLink——一个
1024 token 的 prefill 分块每次跨越要搬约 25 MB，78 层 × 2 次归约下来，花在总线上的
时间超过切分省下的算术时间。按层切分每个 token 只搬两次隐状态，所以在这台机器上它
两项都赢。换到 NVLink/NVSwitch 主机上——all-reduce 便宜大约一个数量级——结论会反过来；
切分本身两边是一样的。

## 性能

3× RTX PRO 6000 Blackwell（每张 97 GiB），GLM-5.2-UD-IQ2_XXS，按层切分，两侧在同一
轮里背靠背测量（llama.cpp 用 `llama-bench`，TensorSharp 用校验工具的 `--bench`，同样
取两次重复中的最好值）：

| 测试 | llama.cpp | TensorSharp（默认 `n_ubatch` 1024） | TensorSharp（`TS_GLM_UBATCH=2048`） |
|---|---:|---:|---:|
| pp128 | **276.5 t/s** | 254.8 t/s | 264.4 t/s |
| pp512 | **695.4 t/s** | 666.9 t/s | 659.6 t/s |
| pp2048 | 763.1 t/s | **918.9 t/s** | **1145.8 t/s** |
| pp4096 | 715.8 t/s | **864.7 t/s** | **1048.7 t/s** |
| tg64 | 42.2 t/s | **43.7 t/s** | **43.9 t/s** |

交叉点大约在一千个 prompt token，原因在 micro-batch：256 个专家、top-8 的情况下，
512 token 的分块平均只给每个专家路由约 16 行，专家 GEMM 的 tile 大部分是填充，
把分块加大比图上任何别的改动都划算。再短一些时，整个 prefill 就是一张小图，每次调用
的固定开销——托管层跳转、输入上传、154880 宽的 logits 回传——占比就显出来了，
llama.cpp 那几个百分点就来自这里。decode 受显存带宽限制，两边都是 TensorSharp 略快
几个百分点。这些数字的重复测量波动约为 4%。

权重加载：热页缓存下 218 GiB 用时约 37 秒（5.9 GiB/s），16 个读线程跨 6 个分片并行。

## 怎么跑

```bash
# 3 张 GPU，显式按层切分；--input 从文件读取提示词
echo "用一段话解释 MLA。" > prompt.txt
dotnet run --project TensorSharp.Cli -- --model GLM-5.2-UD-IQ2_XXS-00001-of-00006.gguf \
    --backend ggml_cuda --layer-split 3 --input prompt.txt

# 指定 GPU 数量
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --layer-split 2

# 用 3 张 GPU 做张量并行，而不是按层切分
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --tp 3

# 显存不足：把路由专家（占 checkpoint 的 92%）留在系统内存里
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --cpu-moe
dotnet run --project TensorSharp.Cli -- --model ... --backend ggml_cuda --n-cpu-moe 30
```

offload 是让放不下的 checkpoint 能跑起来的手段，不是提速开关——模型本来就放得下时，
把专家挪到主机只会多出总线往返。同样 3 张卡、同一轮：按层切分模式 pp2048 **915.9** /
tg64 **43.9** tok/s，`--n-cpu-moe 30` 为 **94.7** / **16.4**，`--tp 3` 为 **505.6** /
**17.6**。只有在"否则根本跑不起来"时才该用 `--n-cpu-moe`。

offload 与张量并行可以叠加：`--n-cpu-moe 30 --tp 2` 能正常加载，主机常驻的那些层会
保持专家完整（切开它们既省不了主机内存也省不了主机时间，而且跨步切片没法直接由 GGUF
映射就地提供——那会把一个映射文件变成 200 GiB 的私有副本），于是这些层由 rank 0 计算，
而留在 GPU 上的层照常切分。单独用 `--n-cpu-moe 30` 时与 llama.cpp 3/3 一致。

主机侧的专家矩阵乘运行在执行器的 CPU 工作线程池上。默认大小为 `TS_GLM_THREADS`（或 min(核数, 32)），
开启 `--n-cpu-moe` / `--cpu-moe` 或没有 GPU 时改为全部可用 CPU；随后由 `--cpu-moe-threads N`
取代（Linux 上同样生效），而在进程启动前导出的 `TS_CPU_MOE_THREADS` 仍优先于该参数——与 DeepSeek V4.1
执行器的优先级相同。加载日志会打印结果：`[glm] CPU worker pool: threads=N, persistent=yes`。
共享运行时上的 GLM-5.3-Flash 不读取 `TS_GLM_THREADS`：其主机专家运行在由 `--cpu-moe-threads` /
`TS_CPU_MOE_THREADS` 决定大小的共享专家线程池上。

### 上下文长度

GGUF 宣称 1,048,576 token，但这并不意味着缓存放得下：78 层里每个 token 的 576 宽 MLA
行加上 indexer 的那一行约 93 KiB，1M 上下文就是约 93 GiB 的 KV——相当于在权重之外再多占一整张卡，而且还没
算计算图。所以宣称的数字被当作**上限**而不是请求：加载器会用权重落盘后设备上真正剩下
的显存（再扣掉一张 `n_ubatch` 计算图里 DSA 掩码与 LM head 所需的部分）来定上下文，并把
选中的数字打出来。在上面那三张卡上按按层切分模式，选出的是 342,272 token，`--n-cpu-moe 30` 则抬到 646,400。下面这行来自 `--tp 3` 的运行——那时每个 rank 都持有一份完整长度的缓存，所以选出的值会低得多：

```
[glm] context 91136 tokens (the GGUF advertises 1048576): 18.3 GiB free per rank
      after the weights, and the caches and graphs have to live in it.
```

`MAX_CONTEXT` 则反过来：你指定的上下文是硬性要求，放得下就照办，放不下就带着数字拒绝，
而不会在你背后悄悄缩小。

在 `--tp N` 下，拒绝信息只会给出在该并行度下真正能让加载放得下的办法：一个放得下的
`MAX_CONTEXT`、能容纳你所请求上下文的 `--n-cpu-moe` 数值，或者——当所有路由专家都放到系统
内存后，每个 rank 复制的权重仍然太大时——改为不使用 `--tp` 运行。以下是在 2x A40 上用
GLM-5.3-Flash UD-Q2_K_XL 在其旧引擎（S11 阶段之前与 glm-dsa 共用这个加载器）上实测的输出（行已截短）：

```
[glm] not enough VRAM for --tp 2: 52.5 GiB per rank of weights plus 5.5 GiB of KV and graphs
      for a 65536-token context, against 41.2 GiB usable on the smallest rank. Re-run with
      --n-cpu-moe 19 (keeps the routed experts of the first 19 layer(s) in system RAM).
[glm] not enough VRAM for --tp 2: 6.4 GiB per rank of weights plus 62.3 GiB of KV and graphs
      for a 1048576-token context, against 41.2 GiB usable on the smallest rank. Set
      MAX_CONTEXT to 571904 or less.
```

过去这类拒绝一律以 "Lower MAX_CONTEXT (N tokens would fit) or add --n-cpu-moe N" 结尾，
即使问题只是权重本身放不下、提示 "0 tokens would fit" 时也是如此。与所有被拒绝的加载一样，
宿主随后会把原因作为 stderr 的最后一行再打印一次，并以退出码 2 退出（见 USAGE_zh-cn.md 的"退出码"）。

### 环境变量

这些变量由原生整模型执行器与托管逐算子路径读取，因此只适用于 GLM-5.2 与 GLM-5.3（`glm-dsa`）。
GLM-5.3-Flash 忽略所有 `TS_GLM_*` 变量，改用共享运行时的设置：`TS_SCHED_*` 预算、运行时的提示步宽、托管 `cpu`
后端的 `TS_CPU_THREADS`、主机专家的 `--cpu-moe-threads` / `TS_CPU_MOE_THREADS`、`MAX_CONTEXT`、`KV_CACHE_DTYPE`、
运行时的设备内存预算，以及诊断用的 `TS_GGML_NODE_PROFILE`（GGML 计算图分析器）或 `TS_CUDA_PROFILE`
（`--backend cuda` 的回退与同步计数）。

| 变量 | 默认值 | 含义 |
|---|---|---|
| `TS_GLM_UBATCH` | 1024 | prefill micro-batch；显存允许时 2048 在长 prompt 上更快 |
| `TS_GLM_THREADS` | min(核数, 32) | CPU 后端线程数；开启 `--n-cpu-moe` / `--cpu-moe` 或没有 GPU 时改为全部可用 CPU，`--cpu-moe-threads`（其后是继承来的 `TS_CPU_MOE_THREADS`）可覆盖两者 |
| `TS_GLM_NATIVE` | 1 | 置 0 则在 GGML 后端上改走托管逐算子路径 |
| `TS_GLM_OP_OFFLOAD` | 自动 | 调度器 op-offload；一旦有层的专家常驻主机内存就默认关闭 |
| `TS_GLM_VRAM_RESERVE_MB` | 3072 | 层切分为计算缓冲区在每张卡上预留的余量 |
| `TS_GLM_GRAPH_CACHE` | 8 | 缓存的已构建+已分配计算图数量 |
| `TS_GLM_MOE_MMAP` | 1 | 置 0 则复制主机端专家，而不是映射 GGUF |
| `TS_GLM_TP_SHARD` | 3 | 张量并行切法：1 head，2 路由专家，3 两者 |
| `TS_GLM_TP_OVERSUBSCRIBE` | 0 | 置 1 允许多个张量并行 rank 共用一张 GPU（仅用于正确性测试） |
| `TS_GLM_TRACE` | — | 层号列表（或 `all`），按 `llama-eval-callback` 的排版打印逐层激活和 |
| `TS_GLM_BD_DEBUG` | 0 | 置 1 打印每一步批量 decode 的过程（涉及哪些 slot、图是复用还是重建、走到哪一步） |
| `TS_GLM_NODES_PER_LAYER` | 256 | 每层每 rank 的计算图节点预算 |
| `TS_GLM_LOAD_THREADS` / `TS_GLM_LOAD_CHUNK_MB` | 16 / 64 | 权重加载的并行度与分块大小 |

表中未列出的诊断变量 `TS_GLM_DEBUG` / `TS_GLM_DEBUG_LAYERS`（托管逐算子路径的逐层跟踪）与 slot 变量
`TS_GLM_PLAN_SLOTS` / `TS_GLM_SLOT_HEADROOM_MB`（见[并发请求的服务方式](#并发请求的服务方式)）同样只作用于 `glm-dsa`。

有四个变量随 GLM-5.3-Flash 的旧引擎在 S11 阶段移除。现在设置其中任何一个，CLI 与服务器都会在启动时报错并给出替代方案
（`TensorSharp.Runtime/RemovedCliFlags.cs`）：

| 已移除 | 原作用 | 替代 |
|---|---|---|
| `TS_GLM_PERF` | 直连 CUDA GLM-5.3-Flash 引擎的阶段计时 | `--backend cuda` 用 `TS_CUDA_PROFILE`，GGML 后端用 `TS_GGML_NODE_PROFILE` |
| `TS_GLM_GRAPHS` | 该引擎的 decode 步计算图捕获 | 无：运行时的执行器自行捕获并缓存计算图 |
| `TS_KDA_SCAN_R4` | 该引擎的 KDA 扫描变体 | 无：执行器运行在该设备上实测最快的 KDA 扫描 |
| `TS_GLM_TP_GRAPH_OPTIMIZE` | 原生执行器中 GLM-5.3-Flash 分段张量并行计算图的图优化步骤 | 无：GLM-5.3-Flash 的 `--tp` 运行在共享运行时上，`glm-dsa` 的 `--tp` 从未使用这些计算图 |

## 对话格式

```
[gMASK]<sop>[<|system|>Reasoning Effort: Max][tools]<|user|>...<|assistant|><think>
```

思考是**按需开启**的（`--think`、REPL 里的 `/think on`、API 请求里的
`"think": true`），与这里其他系列一致。开启后提示会多出
`<|system|>Reasoning Effort: Max` 这一行，并在生成提示里留下一个未闭合的
`<think>`，由模型自己闭合；不开启时提示里写的是 `<think></think>`，模型于是直接
作答。历史轮次的思考内容始终不会带进提示，与模板 `clear_thinking` 的默认行为一致。思考内容一旦达到
`TS_THINKING_BUDGET`（`max_tokens` 不小于 512 时默认为其 75%），服务端和交互式 CLI 都会闭合思考块，
答案随后在原 `max_tokens` 内生成：`</think>` 是单个训练过的 token（GLM-5.3-Flash 中为 154842），
宿主会先写入 Qwen 的交接句（"Considering the limited time by the user, I have to give the solution
based on the thinking directly now."）。2026-09-29 之前该系列没有闭合 token，这样的轮次会以**空答案**
结束（`finish_reason` 为 `thinking_budget`）；`max_tokens` 为 2000 时，六卡上每次运行的四个并发
GLM-5.3-Flash 会话中都有一到两个因此失败。工具调用回来的形式是
`<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>`，
每个参数一个 XML 元素（用 `tojson` 渲染的值会被解析回数字 / 数组 / 对象）。由于该系列
会渲染工具声明并带有这个解析器，GLM 5.x（包括 GLM-5.3-Flash）可以使用 skills、代码工具
（`--code-exec`），以及服务端的[子智能体委派](../multi_agent.md)（在 Web UI 对话中默认开启，API 请求用 `multi_agent: true` 要求）。
该系列没有发布任何委派相关的实测结果。

生成遇到 `<|observation|>` 也会停止（即 GGUF 的 `tokenizer.ggml.eom_token_id`，
llama.cpp 同样把它并入生成结束集合）：模型在工具调用之后紧接着写出它，不停下来的话
模型会自己编造工具结果。提示使用 `glm4` / `chatglm-bpe` 预分词器切分，数字最多三位
一组；若逐位切分，数字以模型训练时从未见过的形式输入，模型会把 `INV-472` 复述成
`INV-4472`。切分结果与 token id 都与参考 `tokenizer.json` 做了比对
（`Glm4TokenizerParityTests`）。


## GLM-5.3（`glm-dsa`）

GLM-5.3（非 Flash）与 GLM-5.2 是同一套架构，因此上文内容对它原样适用：
`general.architecture` 为 `glm-dsa`，`block_count` 为 79（78 层主干 + 1 个
NextN），256 个路由专家 top-8 外加 1 个共享专家，带 lightning indexer 的 MLA，
`rope.freq_base` 8e6，`context_length` 1M——这个对外宣称的数字只是上限，实际会被
压到设备真正装得下的大小（见[上下文长度](#上下文长度)）。它不需要新代码路径，也
不需要新开关——就是 GLM-5.2 的加载器。沿用过来的是架构，而不是那些数字：上文每一处
实测都是在 GLM-5.2 的 checkpoint 上跑的；`--backend cpu` 那一节——那四处修复、
0.9567 的 prefill 余弦以及那张 tok/s 表——是 GLM-5.3-**Flash**（`glm5next`）的数字，
非 Flash 的 GLM-5.3 在托管路径上从来没有任何实测。

实际使用中有两点差异，均直接读自已发布的 GGUF：

- **仅文本。**[unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF)
  在任何量化下都没有发布 mmproj，因此没有视觉塔可供 `--mmproj` 指向。支持图像的
  是 GLM-5.3-**Flash**。
- **`--spec` 只在不带 `--tp` 时生效。**`blk.78` 上的 NextN 块是完整的
  （`nextn.eh_proj` / `enorm` / `hnorm` / `shared_head_norm`，外加一整层 MLA +
  256 专家 MoE），但它没有自己的 `nextn.shared_head_head.weight`，只能借用主干的
  LM head。在张量并行下该 head 是按列切分的，加载器宁可拒绝，也不会用某个 rank
  上的词表切片来 draft：

  ```
  [glm] the NextN block has no LM head of its own and the trunk head is
        column-parallel under --tp 8; serving standard decode
  ```

  因此投机解码是在**单设备或按层切分模式**下生效的（用 `--layer-split N`
  指定 N 张本地 GPU，不启用张量并行）。
  在相信某次 `--spec` 运行真的 draft 过之前，先看加载横幅——而且要看你实际跑的那个
  执行器打出来的那一条：在 GGML 后端上跑的是原生执行器，它的横幅是

  ```
  [glm] glm-dsa: 78 trunk layers +1 NextN/MTP draft block, n_embd=6144, ...
  ```

  若声明了 NextN 却没有加载，则写作
  `78 trunk layers (NextN block present but not loaded; --spec loads it)`。
  `NextN/MTP draft head ready (block 78, ...)` 那一行属于托管逐算子路径
  （`TS_GLM_NATIVE=0`），GPU 运行时不会出现。

`--tp N` 本身在 GLM-5.3 上同样被接受，约束与家族其它成员完全一致——仅本地单进程
——但它只是一个被接受的模式，而不是一个已验证的配置：GLM-5.3 的 checkpoint 上从未
跑过 `--tp N > 1`，唯一记录在案的算术是一次装不下——`--tp 8` 每个 rank 要 41.7 GiB，
而卡是 46 GB——原因就是每个 rank 都各自持有一份完整长度的 MLA 与 indexer 缓存。

UD-Q2_K_XL 量化下 checkpoint 为 7 个分片共 236.4 GiB，因此需要一台**合计**显存
能装下它并为 KV 缓存留出余量的机器——按权重算至少要 8 张 45 GiB A40 中的 6 张，
实际用满 8 张。

### 实测

8× A40 46 GB（无 NVLink，CUDA 12.8）、GLM-5.3 UD-Q2_K_XL、10,531 token 的提示与
300 个 decode token，三次重复取中位数（每次换一份新的提示正文），两个引擎都按整层
放置：

| 项目 | llama.cpp | TensorSharp |
|---|---:|---:|
| prefill tok/s | 未记录 | 251.6 t/s |
| decode tok/s | 20.28 t/s | **20.48 t/s** |
| 加载耗时 | 753 s | **264 s** |

**decode 打平**——20.48 对 20.28，差距在 1% 以内——而 TensorSharp 加载这个
236.4 GiB 的 checkpoint **快 2.9 倍**。prefill 是它落后的一项，而且真正的比较口径
是首 token 时延而非 tok/s：那次 llama.cpp 的运行发生在客户端尚未在流中请求 usage
之前，因此没有自己的提示 token 计数。同一条提示上 TensorSharp 的首 token 为
**41.9 s**（41.85 / 41.86 / 42.07），llama.cpp 为 **29.0 s**（29.01 / 29.05 /
31.23），约**慢 1.4 倍**。完整记录与方法见跨引擎报告
`docs/validation/cross-engine-2026-09/README.md`（本地验证记录，未提交到 Git）。

## GLM-5.3-Flash（`glm5next`）

GLM-5.3-Flash 是混合架构的后继者：320B 参数、288 个路由专家（top-8、1 个共享、
路由权重 ×2.5），46 个 block = 45 层主干 + 1 个 NextN。GGUF 架构 id 是
`glm5next`（别名 `glm5-next`）。它沿用 GLM-5.2 的 MLA 注意力与 sigmoid 门控 MoE，
并在其上叠加四处架构差异：

| 部件 | 形状（GLM-5.3-Flash） | 说明 |
|---|---|---|
| KDA 线性注意力 | 45 层主干中的 34 层；64 头 × 128 | `attention.head_count_kv` 是逐层数组：0 = KDA，1 = MLA。短卷积（核 4，逐序列持久尾部）、l2 归一的 q/k、乘法下界（−5）的逐通道衰减门、gated delta rule 递归 |
| MLA + DSA 层 | 45 层中的 11 层（第 3、7、…、43 层），**NoPE** | `rope.dimension_count` 为 0：整个文本塔没有 rope，512 宽 latent 即缓存行，softmax 缩放 1/√256 |
| 池化 indexer | 每个 MLA 层，4 格一池，top-k 2048 | 每格缓存 key + 压缩门（`[key\|gate]`）；对门做 softmax（加逐槽位位置嵌入）压缩每池；**对"池"取 top-k 再展开成员**，query 自己的尾池始终可见。缓存低于 `top_k + kpool − 1` = 2051 个 token 时等价于稠密 |
| Sinkhorn 超连接 | 每一层，×4 流 | DeepSeek-V4 的 mHC 配方（20 次 Sinkhorn 迭代），嵌入复制 ×4，头部是**无权重的流均值** |
| SwiGLU 截断 | 所有 FFN，上限 10 | 激活前 `up ∈ [−L, L]`、`gate ∈ (−∞, L]`——稠密层、共享专家、路由专家一视同仁 |
| 视觉 | `mmproj-BF16.gguf`（GLM-OCR ViT） | 见[视觉](#视觉) |

自 2026-12-15（[迁移设计](../design/glm53flash-unified.md)的 S10 阶段）起，`glm5next` 描述符构建
`Glm5NextRuntimeModel`——运行在共享解码运行时（[统一执行](../design/unified-execution.md)：图 IR 与张量执行器）
上的模型系列，在每个后端上使用共享运行时的服务契约：`cpu`、`ggml_cpu`、`ggml_metal`、`ggml_cuda`、
`ggml_vulkan`、`cuda`、该模型新增的 `mlx`，以及 `ggml_cuda` 上的多节点。这是 GLM-5.3-Flash 唯一的实现：S11 阶段
（2026-12-17）在切换时留在旧引擎上的三条通道全部解除之后删除了旧引擎（见[旧引擎](#旧引擎历史)）。GLM-5.2 与 GLM-5.3
（`glm-dsa`）不变：仍使用 `GlmDsaModel` 与上文描述的原生整模型执行器，两者都会拒绝 `glm5next` 文件。

### 运行时系列如何运行它

- **KDA** 在每个执行器上运行共享的 gated delta rule（`GatedDeltaNet`），衰减为逐通道向量：ggml 在
  CPU、CUDA、Metal 与 Vulkan 上接受 KDA 的向量门，MLX 有自己的向量门内核。每个序列的卷积尾部与
  delta-net 状态保存在其 slot 中。
- **NoPE MLA** 每个 MLA 层每个 token 存一行 512 宽 latent，同时作为 K 与 V 读取（吸收形式，缩放 1/16）。
- **池化 indexer** 是在选择时执行的共享运行时组件：4 格一池，top-k 2,048 格按 512 个池选取再展开，
  一行可见的缓存 token 不超过 2,051 个时为稠密。
- **Sinkhorn 超连接**（4 流、20 次迭代）是共享辅助组件；头部读取无权重的流均值。
- **MoE** 为带截断的 sigmoid 门控：288 个专家取 top-8，所有 FFN 的 SwiGLU 上限为 10。
- **提示**按运行时的逐后端流水分块执行（`ggml_cuda` 上：640 行以下不分块，3,072 行以内每块 512 行，
  之后每块 1,024 行），不使用 `TS_GLM_UBATCH` micro-batch。

### 放置方式

- 默认**单设备**；**`--layer-split N`** 把整层阶段放到 N 张 GPU 上。
- **`--tp N`** 运行按 rank 计算图：KDA head 按连续块切分（每个 rank 保留自己 head 的卷积与 delta-net
  状态），MLA query head 切分，路由专家以及稠密与共享 FFN 按宽度切分；池化 indexer、超连接混合、
  latent 行与 router 在每个 rank 上复制。它运行在 `ggml_cuda` 上，并新增支持 `--backend cuda`
  （旧的直连 CUDA 引擎只能整层放置）。
- **`--tp T --layer-split P`**（混合模式）在每个阶段的 T 张 GPU 上以按 rank 计算图运行该阶段的层。
  旧引擎拒绝一切混合模式。
- **主机专家**（`--n-cpu-moe N`、`--cpu-moe`）也可与 `--tp` 同用（由 rank 0 承担主机结果），并新增
  支持 `--backend cuda`。其线程池由 `--cpu-moe-threads` / `TS_CPU_MOE_THREADS` 决定。
- **加载**走共享加载器：每个 rank 的分片与专家堆栈一次调用从文件读取，嵌入从文件上传；运行用
  NextN 头起草时，其专家与主干专家一同加载。
- **跨节点**（`--tp-node-id` / `--tp-peers`，`ggml_cuda`）：见[跨节点](#跨节点)。

### 跨节点

自 2026-12-17（S10b 与 S10c 阶段）起，多节点层切分与张量并行运行在共享运行时上（[多节点指南](../multi-node-inference.md)）；此前它们
运行在旧引擎的分布式适配器上（[历史](#多节点-ggml_cuda)）。

- **层切分**（每个节点 `--layer-split P`）：每个节点把自己的层作为整层阶段的计算图运行，第一个阶段接收上一节点交来的行（所有
  超连接流，F32），最后一个阶段把行交给下一节点。长提示按分块在所有节点的阶段上流水线执行（与单进程相同的分块：3,072 行以下的
  提示为 512 行，以上为 1,024 行）：每个节点处理自己的分块，下一节点同时处理前一个分块；此前一个提示步先在一个节点上跑完，再在另一个
  节点上跑。每个节点在加载时上传自己各层的路由专家，直接从模型文件读取。
- **张量并行**（每个节点 `--tp T`，共 `T x 节点数` 个全局 rank）：每个节点的 rank 以按 rank 计算图运行自己的分片，每个局部结果先在
  节点内求和，再跨节点求和。
- **服务**走共享运行时的多节点 slot API：驱动节点把每个请求的 slot、各步与释放镜像到每个节点，每次变化后各节点对所持 slot 投票。

同一台主机上的两个本地节点，每个节点两张 A40（回环对等端；UD-Q3_K_XL；服务器；层切分两轮 ABBA，TP 一轮），对比旧引擎：

| 放置方式 | prefill ~512 | prefill ~2K | decode | 探针 NLL 比值 | 说明 |
|---|---:|---:|---:|---:|---|
| 每个节点 `--layer-split 2` | 541 对 550 tok/s（0.985 倍） | 1,140 对 970（1.18 倍） | 33.4 对 32.3（1.03 倍） | 1.0016 | 贪心流与单进程 `--layer-split 4` 一致；13 s 就绪，旧引擎 18 s；常驻集峰值 1.85 对 1.83 GB |
| 每个节点 `--tp 2` | 347 对 170（2.04 倍） | 394 对 180（2.18 倍） | 40.6 对 19.8（2.04 倍） | 0.986 | `MAX_CONTEXT=4096`：旧引擎在这些节点上以 20,480 上下文跑 `--tp` 会拒绝加载（每个 rank 40.1 GiB 权重） |

层切分下的首 token 时延（两轮 ABBA，请求之间间隔 400 ms，界限为旧引擎的 1.02 倍 + 5 ms）：约 512 token 提示为 957 对 982 ms
（0.97 倍），短提示为 250 对 245 ms（1.02 倍）。S10b 阶段结束时为 1.03 倍与 1.10 倍：每个节点要等每个阶段的设备工作完成才启动
下一个阶段，接收交接数据的节点要等数据到达后才追踪它的第一个阶段，而此时它的核心在另一节点计算期间已经空闲降频（S10c 阶段）。

### 共享运行时上的服务

每个请求在运行时的统一步中拥有一个 slot：任意批宽的 decode 行在一步内完成，新提示的分块与它们
并行。这是所有已切换后端上的连续批处理，包括 `cpu`（旧引擎在那里一次只服务一个请求）。C 个并发
请求的回答与各自单独运行相同（GPU 通道上近似平局处除外）。内存由运行时设置约束（`TS_SCHED_*`、
`MAX_CONTEXT`、`KV_CACHE_DTYPE`、设备内存预算）；`TS_GLM_PLAN_SLOTS` 与 `TS_GLM_SLOT_HEADROOM_MB`
不再适用。

KDA 状态无法按位置回退，因此前缀缓存把该系列视为递归型（R 类）：radix 树保留捐出的末尾状态与
**提示末尾检查点**（状态加提示最后一行 logits）。完全相同的重发，以及客户端丢弃了上一条回复思考内容的
轮次，都会复用上一个提示，而不再重新 prefill；旧引擎只复用完全相同的上一个会话状态。保存的前缀缓存
文件携带这些检查点（格式 5）。

### GLM-5.3-Flash 上的投机解码

两种草稿器都经由运行时的共享投机层运行：无权重的 n-gram 草稿器（`--spec --spec-type ngram`），
以及 checkpoint 自带的 NextN（MTP）头（`--spec`，配合 `--spec-type auto` 或 `draft-head`）。旧引擎
没有构建 NextN 头（llama.cpp 同样未实现）。

- **NextN 块只在运行用它起草时加载。** 它是一个 MLA + 288 专家层：权重内存多约 2-3%，每个 slot
  还多出它自己的 K = V latent 与 indexer 行（每 token KV +9.1%）。投机设置不使用逐 token 头的加载会
  跳过这些张量、不分配这些行，所以 `--spec` 要在模型加载前写在命令行上。
- **验证与拒绝。** 主干在一个批量步中验证 `[last, d1..dK]`。窗口保留各行的 KDA 输入，部分被拒时
  在活动状态上对保留行重新步进（保存输入的 KDA 提交），而不是给约 150 MB 的 KDA 状态拍快照：真实
  模型上每个投机 slot 39 MiB，在 C = 4、512 到 32K token 范围内与旧引擎内存相差 0.6-2.1%。
- **窗口**默认 3 行（运行时对带逐 token 草稿器的递归主干的规则）；`--spec-draft N` 可覆盖。
- **精确性。** 在每条 Mac 通道（`cpu`、`ggml_cpu`、`ggml_metal`、MLX；合成夹具）上，投机贪心与
  普通贪心逐 token 一致。在 `ggml_cuda` 上，多行验证与单行解码使用不同内核，贪心流可能在近似平局处
  分岔；这些流以同一通道上旧引擎第二套算术的冻结记录为准（设计决策 D33 与 D40）。
- **前缀复用。** 投机请求同样走前缀缓存：NextN 头的行属于 slot 及其检查点，重发的提示从末尾继续。

### 视觉

`--image`、多图提示与多轮图像会话把 `mmproj-BF16.gguf`（投影器类型 `glm5v`）中的 GLM-OCR ViT 作为
Qwen-VL 图视觉塔的变体（`QwenVLVisionTower.FromGlmOcr`）在每个执行器上运行，包括 `cpu`（旧引擎的
托管路径会丢弃图像）。投影后的行替换 `<|image|>` 占位行；文本塔是 NoPE，图像 token 不需要 MRoPE
记账。在四张 A40 上，运行时的图像回答与旧引擎一致（4/4）。

### MLX

`--backend mlx` 是该模型新增的通道（旧引擎拒绝它）。KDA 运行在 MLX 自有的向量门 gated delta 内核上。
该通道只由合成夹具覆盖：没有任何已发布 checkpoint 放得进 48 GB 的 Mac（UD-Q2_K_XL 为 101 GiB）。
M5 上 MLX 的 F32 乘积会舍入为 TF32，因此其合成门槛带有一项实测容差（设计 §6.1）。

### 旧引擎（历史）

S11 阶段（2026-12-17）删除了 GLM-5.3-Flash 的旧引擎：

- `GlmDsaModel` 中的托管 Flash 路径（KDA、Sinkhorn 超连接、NoPE MLA、KDA 快照、图像行）以及旧视觉编码器
  `GlmNextVisionEncoder`；
- 原生整模型执行器（`ggml_ops_glm_dsa.cpp`）中的 Flash 代码与导出：KDA、超连接、池化 indexer、分段张量并行及其
  NCCL 初始化、GLM 多节点流水线、KDA 快照区与图像行覆盖；
- 直连 CUDA 引擎（`GlmCudaEngine`、其内核与 PTX）；
- 保留列表，以及只测量该引擎的测试与验证工具。

原生执行器与 `GlmDsaModel` 继续服务 `glm-dsa`，两者都会拒绝 `glm5next` 文件。已没有任何选项、开关或环境变量能选择旧引擎；
只有它读取的四个变量现在会在启动时报错（见[环境变量](#环境变量)）。

切换时（S10 阶段，2026-12-15）有三条通道继续留在旧引擎上，直到共享运行时通过其剩余检查；三条都在 S11 之前解除：

- **`--backend cuda`**：留在直连 CUDA 引擎上，直到其最后一项检查——冷加载——在 S6c 阶段通过（D72：为旧引擎的 1.038 倍，
  16.63 s 对 16.02 s，在 1.05 倍范围内，首个请求也更快）。
- **`--backend ggml_vulkan`**：因贪心流留在原生整模型执行器上：与旧引擎自身记录相比，最宽的首次分岔为 0.5724 nat，
  记录为 0.448，起因是第 19-23 层 router top-8 的近似平局（间隔低至 5e-5；设计 D48、D69）。2026-12-16 用户豁免了这一差异，
  该通道解除保留。它的其他检查此前都已通过：质量（NLL 比值 0.99934）、decode、2K 与 8K 的 prefill、四个并发请求、加载时间与
  显存，以及首 token 时延（约 512 token 时为旧引擎的 0.955 倍，短提示 1.000 倍）。
- **多节点 `ggml_cuda`**（`--tp-node-id` / `--tp-peers`，层切分与张量并行）：直到它在运行时上运行过（设计 D56、D81）。首次运行时
  层切分的提示速度只有旧引擎的 0.78-0.90 倍：一个提示步先在一个节点上跑完，再在另一个节点上跑。S10b 阶段让提示在各节点的阶段上
  流水线执行，并让每个节点在加载时上传自己的专家；S10c 阶段让一个步骤的主机工作不再等待每个阶段的设备工作，并让接收节点在交接数据
  到达前就构建好它的第一个阶段。其检查（包括跨节点的首 token 时延）于 2026-12-17 通过（见[跨节点](#跨节点)）。

以下各小节记录该引擎当时的工作方式。

#### `ggml_vulkan` 上旧的原生执行器（历史）

2026-12-16 之前，`--backend ggml_vulkan` 上的 GLM-5.3-Flash 运行在原生整模型执行器（`ggml_ops_glm_dsa.cpp`）上；glm-dsa
仍在每个 GGML 后端上运行该执行器。它以 GLM-5.2 的机制运行 GLM-5.3-Flash：逐序列原生 slot、按形状索引的图缓存、
`--layer-split N`、`--n-cpu-moe`、由 `GlmNextVisionEncoder`（一张设备驻留 GGML 图）生成并写入 `<|image|>` 行的图像行，以及
**fused 批量 decode**：一张图为 2-16 个序列各解码一个 token，KDA 递归、indexer 打分与注意力按 token
进行，投影、超连接、router、专家与 LM head 在整批上只跑一次（用 `benchmarks/ParityHarness --batched`
以 3 个序列验证与串行 decode 逐 token 一致）。在 `--tp` 下批量图会拒绝，并发请求轮流解码。

其本地 `--tp N`（1-8 张 GPU）按列切分 KDA head（每个 rank 保留自己的卷积尾部与 delta-net 状态）与
MLA head（`attn_output` 按行并行），切分每个路由专家的隐藏行（router 复制），超连接、池化 indexer、
norm、稠密层、共享专家与 embedding 不切分；注意力局部结果在非线性 Sinkhorn 超连接之前归约。默认完整
切分、每张 GPU 一个 rank、不启用 CPU MoE 或 tracing 且具备原生超连接内核时，各 rank 以并发的分段计算图
运行（先归约路由 MoE，再由每个 rank 加上复制的共享专家）；启用 CPU MoE、tracing、部分切分掩码、rank 超额共享 GPU
或缺少原生超连接内核时，使用组合调度器回退路径，只在 rank 0 加入一次共享专家。S11 删除了这些分段计算图；
`glm-dsa` 的 `--tp` 一直运行在组合调度器上，不受影响。

#### 多节点 `ggml_cuda`

2026-12-17 之前，GLM-5.3-Flash 的多节点加载运行在旧引擎上（现在[跨节点](#跨节点)运行在共享运行时上）；glm-dsa 从未跨节点运行，
至今仍拒绝 `--tp-node-id` / `--tp-peers`。在该引擎上，`--tp-node-id` 与 `--tp-peers` 在 `ggml_cuda` 上把两种模式扩展到多节点。
路由专家切片使用全局 rank 数量，跨节点归约先于非线性超连接执行。分布式 TP 在每个 rank 上复制注意力及其缓存，保留完整的 head 几何，
避免注意力切片中观察到的数值漂移。每个 rank 计算图在分配前也会像 layer split 调度器那样运行 CUDA
后端的图优化，为融合的 MoE 加权求和、top-k router 与共享专家内核登记分配依赖；缺少这一步时分配器
可能让这些缓冲区重叠，融合在运行时被跳过，各 rank 的算术略有不同，再被 288 选 8 的路由在 42 层中放大。
在 UD-IQ3_XXS 权重、两节点各两张 A40 上，分布式 TP 与分布式 layer split 逐位一致：3,366 token 预填充、
512 token 分块预填充、256 次解码及 refill 的全部 521 个全词表向量相同。（`TS_GLM_TP_GRAPH_OPTIMIZE=0` 当时可关闭这一图优化
以作对比；该变量已在 S11 移除，见[环境变量](#环境变量)。）分布式 `--layer-split N` 把整层分配给各节点并在阶段间
传递 F32 超连接残差，KDA 与池化 DSA 缓存留在所属层。分布式服务使用单条镜像文本序列，不支持媒体、
投机解码与序列 slot；分布式 TP 拒绝组合调度器的配置（CPU MoE、部分切分掩码、tracing）。共享运行时没有这些限制，
见[多节点指南](../multi-node-inference.md)。

#### 旧的直连 CUDA 引擎（历史）

S6c 阶段之前，`--backend cuda` 上的 GLM-5.3-Flash 运行在 `GlmCudaEngine` 上：它不使用 ggml 推理运行 `glm5next`，
支持本地整层放置、序列 slot、批量解码、CUDA 图捕获与会话状态保留，所有路由专家留在显存中。S6c 之后已没有宿主加载它，
S11 阶段将它连同其内核（`tensorsharp_glm_kernels.cu` 及其 PTX）与测试套件一起删除。该测试套件定义了它的数值范围：
使用生产内核宽度的四层合成夹具，40 token 预填充与六行强制解码与 `ggml_cuda` 对比，要求 argmax 一致且归一化最大误差
不超过 2e-2。这些针对性约束不构成完整检查点一致性、质量或提速的验证。

#### 旧引擎上的投机解码与回退

旧引擎只用 n-gram 起草。验证之前，它把每个 KDA 层的卷积尾部与 delta-net 状态拷到设备快照区（约 150 MB，每个模型一块），
以逐 token 的算术验证 `[last, d1..dK]`（超过八行的窗口拆成有界计算图），部分被拒时恢复快照、回退 slot 并重跑已接受前缀。
托管 `cpu` 路径用主机数组做同样的事。捕获失败不改变活动状态；中途失败的恢复只把该 slot 标记为不可用，直到 checked reset
成功。运行时用保存输入的 KDA 提交取代了这些快照（见 [GLM-5.3-Flash 上的投机解码](#glm-53-flash-上的投机解码)）。

无法满足的回退仍会作为拒绝返回给调用方：`TryTruncateKVCache` 返回 false，引擎改为重新 prefill 而不是复用。
`glm-dsa` 的原生执行器拒绝超过 slot 当前位置的回退，运行时拒绝 GLM-5.3-Flash 回到 0 或当前位置之外的任何回退
（`GlmTruncateRefusalTests` 覆盖两者）。

该引擎的历史记录：合成回滚与快照边界测试（`Glm5NextSpeculativeRollbackTests`、
`Glm5NextNativeSnapshotBoundaryTests`）在单张 A40 上先后 22/22 与 26/26 通过、无跳过，
`docs/validation/qualification-2026-09-16/glm5next-cuda-r4/README.md`（本地验证记录，未提交到 Git）；S11 删除了快照边界测试，
并把回滚测试移植到运行时上。在 IQ1_S checkpoint 上，修正后的验证宽度使全部 72 个 teacher-forced logits 向量一致（含四次回滚；两张
RTX PRO 4000 Blackwell、29 层 CPU 专家），`--layer-split 2` 与 `--tp 2` 下 n-gram 与普通解码的文本与图像
回答一致（12/12 文本请求、6/6 图像场景）；匹配的 CLI 运行解码为按层切分 4.14 tok/s、TP 3.90（上下文 2048、
28 层 CPU 专家），`docs/validation/model-matrix-20260927/glm53/SUMMARY.md`（本地验证记录，未提交到 Git）。
这些针对性检查不构成通用质量或吞吐优势的证明。

### 实测

**共享运行时对比旧引擎（S3-S10 阶段，2026-12）。** 4x A40（每张 49,140 MiB，ECC 关闭，驱动 595.112.07，
CUDA 13.2），GLM-5.3-Flash UD-Q3_K_XL（137.4 GiB），ggml `bb877c0c` 未修改，两组在同一台机器上按 ABBA
顺序运行；旧引擎为 `main` 的 94e7ffdc。

质量为 4,608 token 分块上的成对 teacher-forced NLL；|t| < 2 且 |困惑度比 − 1| <= 0.3% 即通过：

| 通道 | 分块 | 运行时 | 旧引擎 | 比值 | t | 结果 |
|---|---:|---:|---:|---:|---:|---|
| `ggml_cuda --layer-split 4` | 20 | 8.5798 | 8.5751 | 1.00055 | 0.39 | 通过 |
| `ggml_cuda --tp 4` | 20 | 8.578640 | 8.588917 | 0.998804 | −1.12 | 通过 |
| `ggml_cuda --tp 4 --n-cpu-moe 4` | 10 | 9.065288 | 9.048034 | 1.0019 | 0.68 | 通过 |
| `cuda --layer-split 4` | 20 | 8.6009 | 8.5868 | 1.00165 | 0.97 | 通过 |
| `ggml_vulkan --layer-split 4` | 5 | 8.1451 | 8.1506 | 0.99934 | −0.85 | 通过（该通道的贪心流差异已由用户于 2026-12-16 豁免） |

`ggml_cuda --layer-split 4` 的速度：S10 通过随发布的服务器重新测量（`glm53flash-serving-bench.py`，一轮，先旧引擎后运行时），
在第二台 4x A40 机器上（每张 46,068 MiB，ECC 开启，驱动与 CUDA 相同），单位 tok/s，另注明者除外；S6 在第一台机器上的
ABBA x 3 结论相同（约 512 预填充 642 对 641，解码 36.45 对 35.28）：

| 测试 | 运行时 | 旧引擎 |
|---|---:|---:|
| 短提示解码 | 34.18 | 32.87 |
| 短提示首 token 延迟 | 263 ms | 261 ms |
| 约 512 / 2K / 4K / 16K token 预填充 | 591 / 1,149 / 1,441 / 1,595 | 604 / 758 / 750 / 649 |
| 约 512 / 2K / 4K / 16K 首 token 延迟 | 970 / 1,835 / 2,894 / 10,279 ms | 961 / 2,736 / 5,501 / 25,263 ms |
| 16K 提示后的解码 | 23.72 | 22.03 |
| 合计解码，C = 4 | 65.8 | 37.5 |
| n-gram（`--spec --spec-type ngram`），复述输入的提示 | 66.9（接受率 98.6%） | 38.6（接受率 98.6%） |
| NextN（`--spec`），自由文本 / 复述输入的提示 | 42.5（接受率 56.6%）/ 61.3（98.0%） | 无 NextN 头 |
| 图片答对（共 4 张），首 token 延迟 | 4，698 ms | 4，3,040 ms |
| 多轮复用，第 2、3 轮（缓存提供的 token） | 2,176 / 2,192，2,302 / 2,319 | 2,126 / 2,142，0 / 2,248 |
| 冷加载，就绪 | 17.4 s | 26.8 s |

张量并行下的速度（S8 记录），tok/s，运行时 / 旧引擎：

| 测试 | `--tp 4` | `--tp 4 --n-cpu-moe 4` |
|---|---:|---:|
| 解码 | 57.8 / 38.8 | 43.7 / 12.3 |
| 2K token 预填充 | 981 / 792 | 766 / 312 |
| 16K token 预填充 | 911 / 741 | 727 / 273 |
| 合计解码，C = 4 | 86.6 / 32.2 | 64.6 / 10.7 |
| 合计解码，C = 8 | 115.5 / 32.0 | 未记录 |
| 冷加载 | 28.8 s / 28.8 s | 未记录 |

主机内存：`--layer-split 4` 下加载时常驻集峰值 2.60 GiB，旧引擎 2.05（在运行时 1.5 GiB 固定开销容差内），
服务时 2.75 GiB；`--tp 4` 下服务时为 5.04 GiB，上限 5.20。未决事项：使用主机专家时服务常驻集为 14.6 GiB，
旧引擎 7.2，尚未归因（S6c 阶段）；多节点放置与 `--tp 2 --n-cpu-moe 24` 未运行。Mac 通道（`cpu`、
`ggml_cpu`、`ggml_metal`、MLX）只由合成夹具覆盖。

**旧引擎对比 llama.cpp（2026-09 记录）。** 2× RTX PRO 6000 Blackwell（96 GB），GLM-5.3-Flash-UD-Q2_K_XL
（101 GiB），层切分，flash attention 开启，两个引擎都用 `n_ubatch` 2048，同一会话背靠背测（llama.cpp
build 2e0e57f / PR #27754 用 `llama-bench`；TensorSharp 原生执行器用 parity harness 的 `--bench`）。
共享运行时尚未在这台机器上测量。

| 测试 | llama.cpp | TensorSharp（旧引擎） |
|---|---:|---:|
| pp2048 | **2070 t/s** | 2014 t/s |
| pp16384 | 1690 t/s | **1692 t/s** |
| pp32768 | **1483 t/s** | 1446 t/s |
| tg64 | 36.6 t/s | **73.5 t/s** |

解码为 **llama.cpp 的 2.0 倍**；prefill 双方相差几个百分点以内（GLM-5.2 的 MoE tile padding 经济学同样适用，
因此在该引擎上长 prompt 建议保持 `TS_GLM_UBATCH=2048`）。对 llama.cpp golden 的贪心重放中，2741 token 的
长上下文记录——正是池化稀疏选择路径——**逐 token 一致**；短记录会在 Q2 量化的近平手处翻转（翻转点上
llama.cpp 自己的 top-2 边距也只有约 0.13 logit，候选集完全相同）。

### 对话格式

GLM-5.3-Flash 的模板始终思考。系统前缀将 `reasoning_effort: "low"` 或 `"high"`
渲染为 `Reasoning Effort: Low` 或 `High`；省略或指定 `"medium"` 时使用 `Max`，
与发布的模板一致。生成提示总是以 `<think>` 开启，历史轮次保留思考内容
（`clear_thinking` 默认 false）。
由于提示无法关闭思考，`"think": false` 只决定客户端看到什么：回复在 `</think>` 之前
都按思考内容解析，之后的部分才是答案。流式客户端仍会在生成时收到这段思考
（`reasoning_content` / `thinking` 增量，与其他始终思考的系列一致）。由于思考块总是开启，
`"think": false` 时思考预算同样生效（`PromptAlwaysOpensThinking`）：达到 `max_tokens` 的 75% 时，
宿主写入交接句和 `</think>`，随后生成答案。2026-09-29 之前，若 `max_tokens` 全部耗在思考块内，
答案为空。以 JSON 开头且从不闭合思考块的回复
（即从第一个 token 起就受 `response_format` 语法约束的回复）本身就是答案。
`response_format` 配合 `"think": true` 时，JSON 语法在 `</think>` 之后才生效。
工具调用与 GLM-5.2 相同的 XML 元素形式。图像渲染为
`<|begin_of_image|><|image|><|end_of_image|>`，宿主把 `<|image|>` 展开为合并
patch 的 token 数。

## 基准矩阵

[`benchmark_config_glm53_qwen38.json`](../../benchmarks/engine_comparison/benchmark_config_glm53_qwen38.json)
把 `glm53` 与 `glm53-flash`（连同 Qwen3.8-Flash-Next）注册到固定的 Hugging Face
revision 上，并逐条记录了实测的分片大小以及上面这些模态 / MTP 事实。三个模型都跑在它的
`ggml_cuda_split` 后端列上：该列传 `--layer-split N`（那台机器上为 8）并固定使用同样数量的
GPU——整层放置是 236 GiB checkpoint 唯一装得下的放置方式，也是 GLM-5.3 的 NextN 块唯一会被加载的
放置方式。llama.cpp 那一列只
对 `glm53` 可用：那台机器上的
llama.cpp（ggml 0.23.0）架构表里有 `glm-dsa`，也有 `src/models/glm-dsa.cpp`，但
`glm5next` 这个字符串在它的源码里一处都找不到——在假定有参照列之前先确认这一点。
