# Qwen4-35B-A3B（`qwen4exp`）

[← 返回模型索引](README_zh-cn.md) | [English](qwen4.md)

TensorSharp 通过共享解码运行时 `Qwen4ExpRuntimeModel` 加载 Qwen4-35B-A3B 的
GGUF 或本地 Hugging Face safetensors 快照。正式版 Qwen4 与早期的 [Qwen3.8-Flash-Next 预览版](qwen38-flash-next_zh-cn.md)
都使用 `general.architecture = qwen4exp`，但权重、模型尺寸与伴随文件不同。
当前源码处理 Qwen4 的合并投影张量、`qwen4` 预分词器与紧凑的思考/模板格式。
下面的预设记录了指定检查点和配置在 Metal 与 CUDA 上的模型验证。

## 模型与下载

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 于
2026 年 12 月 4 日发布，采用 Apache-2.0 许可证。这是支持文本、图像与视频输入、
输出文本的多模态 MoE。发布方说明其主模型约 35B 参数、每 token 激活约 3.8B，
另有约 20.5B 的 PLE n-gram 参数。声明上下文为 1,048,576 token；这是模型元数据，
并非 TensorSharp 已测得的上下文长度。详见[官方配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)。
TensorAgent 默认按 **1,048,576 token 的逻辑窗口**加载，KV 缓存初始最多分配
**2,048** 个位置，随后按需增长；这不等于已完成满 1M token 的推理验证。

首选示例使用 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)，
revision 为 `3260a77d6f04ad2a5b227b1915b6a1d148140fad`。
下载 `UD-Q4_K_XL` 的两个分片，放在一起，并让 `--model` 指向第一片。
这个包内嵌了 NextN MTP 块：GGUF 声明 41 个块，`nextn_predict_layers = 1`，
即 40 个解码层与 1 个草稿层。用 `--spec` 启用内嵌头，无需独立 `--draft-model`。
这个 revision（2026 年 12 月 9 日）重新训练了草稿层：发布方测得每步平均接受 3.07 个草稿，
首发版本为 2.51 个。模型其余部分没有变化（文件头、抽样比较的张量和第二个分片都相同），
因此首发版本的文件仍可继续使用，无需重新下载。

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-*.gguf" \
  --local-dir models/qwen4-35b-a3b
```

图像或采样视频输入还需下载该 revision 下匹配的 `mmproj-F16.gguf`。
请使用 Qwen4 自己的伴随文件；Flash Next 的投影器和草稿头属于另一组产物。

另一套发行是 [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30)，
revision 为 `06c1bf24df22f0045948928730f4ac8169a81f30`。其 `Q2_K`、`Q4_K`、
`Q4_K_M`、`Q8_0` 主模型各有三个分片，投影器是
`mmproj-Qwen4-35B-A3B-Q8_0.gguf`。已检查的主模型头部包含 40 个块，没有内嵌
NextN；该仓库另发的 MTP 伴随文件走另一条加载路径。不要仅凭模型名称就把内嵌
MTP 的命令与验证结论移到另一套包上。

## Hugging Face safetensors

如需与 vLLM、SGLang 使用同一份权重，可下载
[RadixArk ModelOpt NVFP4 快照](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)。
TensorSharp 读取本地 `config.json`、根目录或 `tokenizer-compat/` 下的分词器，
以及 safetensors 索引和分片。`--model` 可以指向快照目录、索引或索引中的任一分片。

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/qwen4-nvfp4
MAX_CONTEXT=32768 TENSORSHARP_HF_CACHE="$PWD/models/tensorsharp-cache" \
  dotnet run --project TensorSharp.Server.Host -c Release -- \
  --model models/qwen4-nvfp4 --backend ggml_cuda
```

在 Linux Blackwell GPU 上进行并发文本服务时，可使用
[Blackwell NVFP4 预设](../../config/local/qwen4-35b-a3b-blackwell-nvfp4.json)，并将
`TENSORSHARP_QWEN4_SNAPSHOT` 指向本地 RadixArk 快照目录。这份预设也适用于
[TensorAgent 无界面启动器](../../TensorAgent/README.md#on-the-desktop-macos-and-windows)。

预设名称中的 NVFP4 指 ModelOpt 权重。Blackwell 预设和长上下文设置均使用 F16 KV 缓存。
TensorSharp 的 `q4_0` KV 选项使用 GGML 的另一种分块量化格式。

该快照首次加载会写入约 21 GB 的派生权重，官方 BF16 快照约需 46 GB。
后续加载会复用缓存。可以将
`TENSORSHARP_HF_CACHE` 指向有足够空间的可写目录，默认使用平台的本地应用数据目录下的
`TensorSharp/huggingface`。其余权重直接从原始 safetensors 映射，FP8 PLE 表在主机端按行读取。

在 `ggml_cuda` 上，路由专家在 CPU 执行、流式加载或分层驻留时仍会应用各自的 NVFP4 权重缩放系数。
`TS_Q4E_HC_Q8=1` 会在加载时将超连接的 BF16 down/up 矩阵转换一次为 Q8_0，
以减少解码时的显存读取量。该选项可能改变生成的 token。

在 Blackwell GPU 上使用单卡 `ggml_cuda` 加载 Hugging Face NVFP4 时，
`TS_Q4E_CUDA_NVFP4_DECODE=1` 为每请求一步一个 token 的 9 至 16 路解码启用 W4A4。
解码默认使用 W4A8，带循环状态快照的投机验证也使用 W4A8。`--nvfp4-prompt-activations q8` 会为这些解码批次请求 W4A8，
进程级 `GGML_CUDA_MMQ_PREC` 优先。启用 W4A4 后，同一步参与解码的请求数可能影响生成的 token。

`TS_GGML_CUDA_GDN_PACKED_DECODE=1` 将因果卷积与 SiLU 融合，并在批处理 CUDA
DeltaNet 扫描内计算 Q/K 归一化和门控。循环状态仍为 FP32。

单卡 CUDA Safetensors 路径可以启用以下解码选项。这些选项参考 SGLang 的 Qwen4
内核划分与流调度。

- `TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION=1` 在所有请求处于 QSA 稠密预算内时，每层用
  一次发射处理 2 至 16 个独立的 F16 KV 窗口。
- `TS_GGML_CUDA_HC_READ=1` 在 Blackwell 上用 BF16 张量核执行 9 至 16 路单 token
  解码的超连接读取。低秩投影的激活舍入到 BF16。
- `TS_Q4E_CUDA_MOE_OVERLAP=1` 在 Blackwell 上以 CUDA 图捕获执行 9 至 16 路单
  token 解码时，将 BF16 共享专家与路由专家安排在不同流上。此路径适用专家常驻显存的配置。
- `TS_GGML_CUDA_SHARED_EXPERT_GATE=1` 将共享专家的标量门控和路由输出的加法融合。
- `TS_GGML_CUDA_BATCHED_QSA_KEYS=1` 在 QSA 稠密预算内，为 2 至 16 路单 token 文本请求
  批量写入 F16 索引器缓存并聚合最近完整块。此路径适用于维度 128、聚合比率 4 的索引器。
- `TS_GGML_CUDA_BATCHED_DECODE_KV_STORES=1` 为每步 2 至 16 路、维度 256 的 F16 K/V 按索引批量写入缓存。
  这一路径可以独立于注意力内核使用。
- `TS_Q4E_CUDA_BATCHED_PLE_CONV=1` 批处理 CUDA 单 token 解码的 PLE 因果卷积、历史更新和残差。
  `TS_Q4E_CUDA_PLE_REFILL=1` 在回放时直接填充已有的 Safetensors PLE 输入缓冲区。
- `TS_GGML_CUDA_HC_PIPELINE=1` 在 `TS_GGML_CUDA_HC_READ=1` 生效时，将超连接的散射与下一次
  读取的归一化合并。`TS_GGML_CUDA_HC_ASYNC_TILES=1` 为该路径预取 BF16 投影块。
- `TS_GGML_CUDA_GDN_GATED_NORM=1` 融合批量解码中维度 128 的循环层输出归一化和门控。
- `TS_GGML_CUDA_GREEDY_REDUCE=1` 在 CUDA 上归约大词表的贪心 logits，并将选中的 ID 回传给主机。
  logits 相等时选择较小的 token ID。
- `TS_Q4E_CUDA_Q8_RECURRENT=1` 将单卡 CUDA Safetensors 模型中符合条件的 BF16 循环层投影先转换为
  Q8_0 再装入显存。此选项会改变投影精度，可能影响生成的 token。循环状态仍使用 FP32。
- `TS_Q4E_CUDA_PLE_UVA=1` 在 Linux 加载模型时页锁定受支持的 FP8 PLE Safetensors 映射。2 至 16 路
  单 token 解码只上传行 ID，由 GPU 查表。此选项使用页锁定的系统内存保存表；注册不可用时由主机查表。
- `TS_Q4E_CUDA_PLE_UVA_PREFILL=1` 在表注册成功时，也为总计不超过 1,024 行的多请求预填充启用映射查表。
- `TS_UNIFIED_GREEDY_PREFILL=1` 在单卡 CUDA 上为符合条件的贪心请求直接从最后一个多 token 提示块
  返回首 token ID。此路径在关闭前缀缓存和投机解码时生效。
- `TS_GGML_CUDA_PREFILL_JOIN=1` 让 CUDA 执行器一次完成各请求不等长提示行的拼接。
  `TS_GGML_CUDA_GDN_PREFILL=1` 批量执行 2 至 16 路的 FP32 GDN 扫描，每路最多 63 个提示 token。
  `TS_GGML_CUDA_GDN_PREFILL_NORM=1` 可进一步对整批分数一次归一化。
- `TS_GGML_CUDA_SPARSE_PREFILL=1` 让执行器在符合条件的单卡 F16 KV 预填充中直接读取选中的单元。
  此路径复用原图的 QSA 选取结果及因果尾块。（`ggml_cuda` 上的 prompt 步总是在设备上生成执行图仍会读取的
  因果掩码，并跳过无人读取的掩码。）
- `TS_GGML_CUDA_QSA_PREFILL_TOP_K=1` 在符合条件的稀疏预填充中融合精确 TopK512 选块与可见
  K/V 单元展开。触发条件为至少 256 个查询行、4,096 个分数列，且 FP32 分数矩阵达到 64 MiB。
  临界分数相同时优先保留列号较小的候选。
- `TS_GGML_CUDA_SPARSE_DECODE=1` 在符合条件的单流 F16 解码中，将选中的 KV 行索引交给 GGML CUDA。
  `TS_GGML_CUDA_QSA_DECODE_DIRECT_SCORE=1` 直接读取映射的 F16 池化键，索引得分仍使用 FP32。
- `TS_GGML_CUDA_PREFILL_INDEX_BF16=1` 为符合条件的四头、128 维 QSA 预填充开启 Tensor Core 打分。
  查询和索引键用 BF16，分数以 FP32 累加并交给 TopK。临界分数附近的选块可能随 BF16 舍入改变。
- `TS_GGML_CUDA_PREFILL_INDEX_PIPELINE=1` 在符合条件的 SM120 设备上为 BF16 打分预取下一块键，
  并行计算当前块。打分精度及 TopK 语义保持一致。Blackwell 长上下文预设默认开启此流水线。

在 32 GB 及以上显存的 Blackwell GPU 上处理最长 256K 的单流提示时，可在 NVFP4 快照预设后
再用一个 `--config` 加载[长上下文设置](../../config/local/qwen4-35b-a3b-blackwell-long-context.json)。
该预设使用 4,096-token 预填充分块，融合 GDN 提示卷积与 Q/K 归一化，并让相邻的一对
QSA 查询共享选中的 K/V 读取。该预设还开启 TopK512 选块与单元展开融合。符合条件的宽投影也会共享
BF16 激活转换。

SM12x 上的宽超连接预填充将同一行的流分组相邻调度，以复用缓存中的块输出；
`TS_GGML_CUDA_HC_PREFILL_ROW_ORDER=0` 保留原有的发射顺序。至少 2,048 个池化键的单行 QSA
解码连续读取每组四个键元素，并交错计算独立的索引头，同时保留 FP32 点积与归约顺序。
`TS_GGML_CUDA_QSA_DECODE_TILE=0` 可恢复原有内核。

GGML CUDA 可在写回残差流时准备下一次分组 F32 超连接归一化，适用于四个宽度为 2,048 的流和
128 至 4,096 个提示行。复用时会核对残差、gamma 和 epsilon。SM12x 上，每个 KV 头对应八个查询头的
稀疏预填充也会使用连续线程读取选中的 F16 单元。`TS_GGML_CUDA_HC_PREFILL_NORM=0` 和
`TS_GGML_CUDA_QSA_PREFILL_COALESCED_KV=0` 可分别关闭这两项优化。

使用 `--backend cuda` 时，如果 CUDA 图模块包含分块 QSA 打分内核，张量执行器会在满足条件的
提示步骤中启用它。要求至少 32 个查询行、512 个池化键、四个宽度为 128 的索引头，且每组池化键
对应四个单元。内核复用 FP32 查询和 F16 池化键，并保留 FP32 累加顺序和因果掩码。
在 SM12x 上，至少 256 个查询行和 4,096 个池化键的预填充使用 64 键分块，八线程组沿用同一
FP32 归约树。可用 `TS_CUDA_QSA_PREFILL_WIDE_TILES=0` 保留 32 键分块，或用
`TS_CUDA_QSA_PREFILL_TILED_SCORES=0` 切回原有打分内核。

使用支持 SM80 及以上架构的 Direct CUDA 图模块时，可以通过
`TS_CUDA_QSA_PREFILL_PAIR=1` 让两个提示行共享选中的 F16 K/V 读取，要求每个 KV 头对应八个查询头。
`TS_CUDA_QSA_PREFILL_TOP_K=1` 为每块四个单元、选取 512 块的稀疏预填充启用精确 TopK，
要求至少 256 行、4,096 列，且分数矩阵达到 64 MiB。这两个选项只作用于稀疏预填充。

Direct CUDA 在 SM12x 上用连续的线程读取选中的 F16 K/V 单元，适用于至少 32 行、每个 KV 头
对应八个查询头的独立查询。SM120 上，内核在计算 softmax 时预取选中的值，同时保留原有的浮点转换和归约顺序。
`TS_CUDA_QSA_PREFILL_COALESCED_KV=0` 可切回原有的读取方式。符合条件的 SM12x 提示步骤还可在分组 F32
归一化中复用前一次超连接的残差计算。`TS_CUDA_HC_PREFILL_NORM=0` 会独立执行两个操作。

Direct CUDA 在至少 32 行的步骤中复用专家路由的顺序以及 gate/up 投影共用的输入。在 Blackwell
上，符合条件的 NVFP4 专家投影会批量量化激活，并通过 TMA 分组发射。gate/up 投影在聚集行相同
时复用量化结果。符合条件的中等大小专家投影共享 split-K 发射，并保留各投影的归约顺序。连续存储的 F32
专家输出在一个内核中按原顺序完成下投影缩放、路由权重乘法和求和。`TS_CUDA_NVFP4_GROUPED_REUSE_INPUT=0`
和 `TS_CUDA_NVFP4_GROUPED_SHORT=0`
可分别关闭量化复用和 split-K 分组。`TS_CUDA_PREFILL_REUSE_EXPERT_ROUTES=0` 与
`TS_CUDA_NVFP4_GROUPED_EXPERTS=0` 分别控制路由复用和分组投影。

共享图执行器还会识别只供 `MoeWeightedReduce` 使用的私有专家投影。Direct CUDA 通过逆排列直接
读取按专家排序的投影，省去完整的行重排，并保留按 token 路由顺序的加权累加。普通读取、共享输出
或不支持的布局仍物化原有顺序。`TS_CUDA_MOE_SORTED_REDUCE=0` 可关闭此优化。该接口属于张量
执行器，其他输出相同图区域的模型可以直接复用。

对于常驻 NVFP4 权重的小批专家步骤，Direct CUDA 可直接读取设备上的路由 ID，并复用原有的 Q8
激活量化与 GEMV 运算，消除会中断 CUDA Graph 捕获的主机路由读回。只有最坏情况下的路由总数
仍处于原有 matvec 行数上限内才会启用；更宽的 Qwen4 解码批次保留原有调度。
`TS_CUDA_NVFP4_DEVICE_EXPERTS=0` 可恢复主机分组以便对照。

在 Apple Silicon 上，MLX 张量执行器可通过 Metal 计算 FP32 `LightningIndexer` 分数。
公开的 Qwen4 检查点在 Mac 上使用 `--backend ggml_metal` 来读取映射的 n-gram 表和专家权重。

GGML CUDA、MLX 与 GGML Metal 可读取共享运行时的结构化因果掩码描述，在设备上生成掩码。
`TS_MLX_STRUCTURAL_CAUSAL_MASKS=0` 或 `TS_GGML_METAL_STRUCTURAL_CAUSAL_MASKS=0` 可恢复主机
生成方式。公共权重加载器将只在主机查表的权重排除在 MLX 提前加载和 mmap 页锁定之外；这项内存
策略本身不代表 MLX 已支持生产 Qwen4。

对原先回到主机排序的大尺寸选择，共享 MLX 执行器改用设备稳定排序，并在设备上生成
选中单元的掩码。它保留主机对于并列分数、NaN、带符号零和无穷值的排序规则，现有窄路由
内核保持不变。`TS_MLX_DEVICE_TOPK=0` 可恢复原有大尺寸选择与掩码路径。真实 Qwen4
64K 诊断生成的 128 个 token ID 与原先主机选择路径完全一致；这些诊断不改变公开 MLX
加载入口的支持策略。

GGML Metal 的共享图执行器直接将兼容的 `TopKMask` 选择展开为键列表，省掉选中掩码的物化与扫描。
M5 级 GPU 上，[所有提示的注意力](#ggml_metal-上提示的注意力)都这样处理；没有 Metal 4 tensor API
的 GPU 上仍使用原有注意力内核及累加顺序，`TS_METAL_QSA_COMPACT_PICKS=0` 可恢复先生成掩码再压缩的路径。
新增原生代码均属于 TensorSharp，未修改拉取的 ggml 依赖。

MLX 执行器让参数布局相同的精确 F32 评分内核跨矩阵尺寸复用，避免上下文增长时反复编译专用版本。
`TS_MLX_TILED_EXACT_MATMUL=1` 可选择分块实现，让多个查询共享键读取；每个输出仍按 K 递增顺序
执行 FP32 融合乘加。两条路径均与顺序 FP32 FMA 比较，覆盖不完整分块。
两条实验路径仍需显式开启：`TS_MLX_SPARSE_QSA=1` 启用选中单元预填充；
`TS_MLX_SORTED_EXPERT_PREFILL=1` 将已驻留的量化专家路由分组，执行三次排序后的 MLX
量化矩阵乘法，再恢复原路由顺序与加权归并。两者均实现共享图区域，同样的图契约可供其他模型
复用，不支持的形状或格式保持原路径。索引式 MLX 解码需同时设置
`TS_MLX_SPARSE_QSA=1` 和 `TS_MLX_SPARSE_QSA_DECODE=1`，单独启用预填充不会将其开启。
关闭设备 TopK 或 LightningIndexer 路径时，也不会启用稀疏融合。这些实验开关不改变公开 Qwen4
MLX 加载入口的支持策略。

此路径支持 BF16 和 ModelOpt NVFP4 的 Qwen4 MoE 文本推理。图像与采样视频输入使用匹配的
外部 GGUF 投影器。官方 FP8 快照使用另一种文本权重格式，加载时会报告不支持。

### 实验性 CUDA 预填充路径

以下开关均默认关闭，实现位于共享张量图执行器，沿用快照权重和 KV 设置。分组专家与紧凑查表参考的固定版本分别是
SGLang `b69214f35e86050e9e7663fefb0836c2b630b323` 和 Strata
`f60fcb314f0e6e58f0609fbcd1b1e83eb263e800`。Strata 发布的 Balanced pack 使用不同的量化权重和单独的
PLE 表，属于另一套模型配置。 [SGLang 版本](https://github.com/sgl-project/sglang/commit/b69214f35e86050e9e7663fefb0836c2b630b323) · [Strata 版本](https://github.com/Niko1221/Strata/tree/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800) · [Strata 模型卡](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

- `TS_PACKED_BYTE_LOOKUP_PREFILL=1` 只传输本块需要的原始 FP8 PLE 行，GPU 使用已有的 256 项 FP32 表展开。
  共享 `ByteLookup` 算子也提供 CPU 参考。符合条件且至少 32 行的 CUDA 预填充，每个输入 token 的表行传输量由
  8 KiB 降为 2 KiB，另有每步的小查找表。此路径复用下一块预读，无需通过 UVA 注册整张表。较小的块、其他表类型，
  以及采用主机专家暂停或分 rank 执行的 GGML 计划沿用浮点输入。Direct CUDA 的设备查表需要相应的已编译内核。
- `TS_CUDA_NVFP4_DEVICE_PREFILL=1` 允许 Direct CUDA 对符合条件的常驻 NVFP4 专家直接按设备上的路由 ID 分组。
  gate/up 可复用路由计划和已聚集、量化的输入。执行器按专家分组大小调用原有的 Q8 矩阵向量、split-K 或 TMA 内核。
  输入布局、设备、激活量化设置或工作区超出适用范围时沿用原有调度。图保留专家外层缩放以及加权求和的原始路由顺序。
  常规适用范围为 32–4,096 行预填充。附加开关 `TS_CUDA_NVFP4_DEVICE_PREFILL_SHORT=1` 也默认关闭，并依赖主开关；
  仅当运行时确认输入行数多于序列数，且原有激活策略允许时，才扩展至 2–31 行。普通的每序列一行解码或缺少序列上下文时
  沿用原调度。预填充尾块与推测验证窗口都可能符合这些条件。此扩展仍按每个专家的分组大小采用原有的 8/16 行 Q8 阈值
  与 FP4 内核。本轮整模型验证禁用了推测解码，尚未评估多 token 推测验证。
  请使用配套的托管构建和 SM120/SM121 FP4 fatbin，或使用 nvcc 重新构建 CUDA 内核。启动器要求 FP4 模块 v10，
  加载 v9 时会拒绝该模块并采用可用的回退算子。

RTX PRO 4500 Blackwell 上的 40 项特性测试全部通过，覆盖共享图 schema、替换输入后的 `ByteLookup` 逐位校验、
Qwen4 PLE 预读与保留末 token 的前缀场景，以及 GGML CUDA GDN。Direct CUDA 使用更新后的字节输入和查找表进行
捕获与重放。其中 7 项使用通用图模块的便携 compute_75 PTX，并在禁用 CUDA JIT 缓存后确认了实际文件读取。
最初的 Direct CUDA 路由验证通过了 4 项定向测试以及包含它们的 16 项分组专家测试。随后扩展的测试集通过了
35 项，覆盖短多行路由、两种逐专家 GEMV 阈值、保持原调度的纯解码以及动态捕获重放，均无跳过。
扩展集包含早期用例，统计时不重复累加。

[合成路由投影诊断](../../eng/validation/CudaNvfp4PrefillProbe/README.md)分别在 1,024 和 4,096 行下进行 7 组配对测量，
逐位核对每个输出。计时范围是从路由器到单个专家投影及恢复行顺序的同步图执行。整模型吞吐和质量另行评估。
此前 24 GiB Blackwell 设备上的 Direct CUDA 基线需要使用主机专家，其执行路径拒绝了每专家 NVFP4 缩放。

## CLI、服务端与 TensorAgent

带 SHA-256 校验的预设会自动下载模型分片与匹配的 F16 投影器：

| 硬件 / 用途 | 预设 | 模型 |
|---|---|---|
| Apple Silicon，48 GB | [qwen4-35b-a3b.json](../../config/qwen4-35b-a3b.json) | `ggml_metal`，UD-Q4_K_XL，两分片共 36.2 GB |
| NVIDIA，24 GB GPU | [qwen4-35b-a3b-cuda.json](../../config/qwen4-35b-a3b-cuda.json) | `ggml_cuda`，UD-IQ4_XS，两分片共 32.0 GB，面向并发服务 |
| NVIDIA，并发文本 | [local/qwen4-35b-a3b-cuda-dflash2.json](../../config/local/qwen4-35b-a3b-cuda-dflash2.json) | 叠加在 NVIDIA 预设上的 DFlash2 配置 |
| Apple Silicon 上的技能与代码工具 | [agent-qwen4-35b-a3b.json](../../config/agent-qwen4-35b-a3b.json) | UD-Q4_K_XL，附智能体宿主配置 |

Apple Silicon、智能体预设及 NVIDIA DFlash2 叠加配置会下载可用的固定版本草稿。
两套模型包的第二分片都是 11.5 GB 的 PLE n-gram 表。TensorSharp 在主机上从文件
映射中读取需要的行，不把整张表绑定到 GPU，因此下载大小与加速器常驻权重大小不同。

设置 `TS_Q4E_PACKED_GGUF_PLE=1` 后，单设备 `ggml_metal` 或 `ggml_cuda` 对
至少 32 个 token 的预填充步骤使用原始块格式暂存所需的 IQ4_NL 行，再由共享图
的 `GetRows` 展开为 FP32。Qwen4-35B-A3B 每个 token 暂存 1,152 字节 PLE
数据及 4 字节索引，展开后则需暂存 8,192 字节。开关默认关闭，也支持下一块的预取。

完成常规的[原生后端配置](../getting_started_zh-cn.md)后，通过 Apple Silicon
预设运行文本提示：

```bash
echo "解释 n-gram 嵌入与 MoE 专家的区别。" > prompt.txt
dotnet run --project TensorSharp.Cli -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b.json --input prompt.txt --max-tokens 256
```

通过浏览器聊天和 OpenAI/Ollama 兼容 API 提供服务：

```bash
dotnet run --project TensorSharp.Server.Host -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b.json
```

NVIDIA 使用 `--config config/qwen4-35b-a3b-cuda.json`，从源码构建时需启用 CUDA。
若要启用 DFlash2，在该预设后追加 `--config config/local/qwen4-35b-a3b-cuda-dflash2.json`。
这个文本配置跳过视觉投影器，初始 KV 分配为 512 个 token。
持续批处理调度器根据 token 预算和显存容量接纳并发请求。
活动序列上限默认是 16 路，可通过 `TS_SCHED_MAX_RUNNING_SEQS` 调整。
同时使用视觉和 DFlash2 时，使用基础预设，并通过 `--draft-model` 指定草稿文件。
在不超过 24 GiB 的单卡 GGML CUDA 上使用 Qwen4 因果 DFlash2 时，视觉投影器在编码
媒体时上传权重，并在空闲时释放设备副本。运行时也会在显存紧张时回收可重建的图内存。
RTX PRO 4000 Blackwell 实测同时加载投影器和 DFlash2，完成了 16,407-token 输入请求
以及随后的两路同时活跃的请求。

因果 DFlash2 会按并发批次大小比较推测验证和每路只验证一个 token 的成本。
所有请求合计的验证预算是 6 行，因此三路及以上的 Qwen4 解码每步可以各验证一个草稿 token。
在配备 M5 级 GPU、专家常驻 GPU 内存的 Mac 上，预算是 64 行：四路以内每路最多验证 16 行，
八路各 8 行，十六路各 4 行，具体宽度由实测的每步成本在此范围内选定。
当测量结果表明每路只验证一个 token 更划算时，成本调控器会暂停该批次大小的草稿。

手动下载时，可用指向第一分片的 `--model`、所需的 `--backend` 与媒体输入匹配的
`--mmproj` 替换 `--config`。CLI 接受 `--image`；HTTP API 接受图像内容与采样成帧
的 `video_url`。该模型没有音频输入、图像生成或视频生成路径。

在单 GPU 的 `ggml_cuda` 上，下列三种单行解码布局默认开启。任一变量设为 `0` 即关闭；
其他后端与其他模型系列不受影响。在 Unsloth 的 UD GGUF 上只有第一种生效。

- `TS_Q4E_CUDA_PACKED_HC_DECODE` 将相邻的 Q8_0 超连接 down 和 inject 权重保留在同一个绑定中，
  单行解码时做一次矩阵乘。Unsloth 的 UD GGUF 把每对权重存放在一起：UD-Q4_K_M 绑定 80 对。
- `TS_Q4E_CUDA_PACKED_GDN_DECODE` 将 Gated DeltaNet 的相邻 Q5_K QKV/gate 矩阵和 Q8_0 beta/alpha
  矩阵分别合并为一次矩阵乘。只有文件按此顺序相邻存放每对权重时才生效；UD GGUF 按字母顺序排列张量，
  因此一对也不绑定。
- `TS_Q4E_CUDA_GDN_Q5_MATVEC` 让这两次打包矩阵乘共用一次 Q8_1 激活量化。该内核只服务 SM120（Blackwell）；
  其他架构上两次矩阵乘照旧执行。

两种合并均沿用原始量化字节，其他步骤形状从同一个绑定中读取各自的权重切片，分别执行矩阵乘。
使用 UD-Q4_K_M、全部专家常驻时，超连接打包使 RTX 4090（SM89）的解码从 134.2–134.8 提升到
138.5–138.6 tok/s，RTX A5000（SM86）从 97.1–98.3 提升到 98.7；prefill、14,475-token prompt、
4 个并发请求以及六个 512-token 回答的 greedy 文本均不变。这些默认值未在 Blackwell 上重新测量。

`TS_Q4E_CUDA_GDN_C1_BATCH=1` 让单个请求的 Gated DeltaNet 解码卷积与扫描各用一次调度完成，
与多请求的解码步骤相同。它保持手动开启：在 RTX 4090 上解码提升 5%（单独开启 140.9–142.1 tok/s，
与打包同时开启 145.1–145.6），但开启后 14,475-token prompt 的 prefill 慢 13%，4 个并发请求旁的步骤在
24 GB 显卡上被拒绝分配计算内存；开启时 6 次启动中各有 5 次出现，关闭时一次也没有。在 RTX A5000 上，
与打包同时开启时解码提升到 104.7–105.1，两次运行 4 个并发请求的启动均未被拒绝。设置 `TS_GGML_ROW_INVARIANT_DECODE=1` 时，
解码行改用 verify 窗口的内核，该选项不起作用。

`TS_GGML_CUDA_SHARED_EXPERT_OVERLAP=1` 让 Q8_0 共享专家与路由专家并行执行，
适用于单 GPU 专家常驻的单行解码步骤。该选项与下列选项仍需手动开启：它们在 Blackwell CUDA 配置上实测，
其中若干内核只服务 SM120。

`TS_Q4E_CUDA_THIN_Q6_HC_UP=1` 让 GGML CUDA 执行器在 SM120 单行解码中，
每个 warp 处理 Q6_K 超连接 up 投影的两个输出行，沿用原始 Q8_1 激活量化和 Q6_K 点积。
`TS_Q4E_CUDA_THIN_Q6_HC_UP_BATCHED=1` 为双行和四行解码选择跨行复用 Q6_K 权重的内核。
`TS_GGML_CUDA_FUSED_Q4_EXPERT_DOWN=1` 在 SM120 单行或双行解码时，将显存常驻的 Q4_K
路由专家下投影与有序加权归并融合，沿用原始 MMVQ 量化和专家求和顺序。

`TS_Q4E_CUDA_SHARE_GDN_ACTIVATION=1` 可让符合形状的 Q5_K QKV/gate 和 Q8_0 beta/alpha
两组打包投影共用一次 Q8_1 激活量化，但不使用 `TS_Q4E_CUDA_GDN_Q5_MATVEC`（默认开启）附带的专用 Q5_K matvec。
该独立选项需要启用循环投影打包，适用于 SM120 解码单行。
`TS_GGML_CUDA_CAPTURE_BATCHED_DECODE=1` 可为符合条件的每请求一个 token 的 CUDA 批次请求整步捕获。
捕获使用预热后的计划及其实际 KV 和循环状态绑定。该选项可独立于普通解码设置启用。

RTX PRO 4000 Blackwell 使用 UD-IQ4_XS 交叉对照时，同时启用共享专家和超连接两项使 87-token 输入的
单流解码提升 5.4%–5.7%，4,119-token 输入提升 4.9%。12 组定长输出逐组一致。
[普通解码设置](../../config/local/qwen4-35b-a3b-cuda-plain-decode.json)为 GGUF 推理开启共享专家并行、C1 批处理和按形状选择的内核；
它原先设置的投影打包现已默认开启。
此前的单行内核和打包优化在同一 GPU 使用 F16 KV、固定生成 512 token 的配对测试中，
将 4K 输入的解码从 105.9 提升到 116.3 tok/s，64K 输入从 102.3 提升到 110.4 tok/s。每组输出均逐字节一致。
使用 4K 输入、128 个输出 token 时，加入路由专家和批量 Q6_K 内核后，双路解码每路从 88.9 提升到 93.4 tok/s，
四路活跃时的单步解码中位耗时从 15.5 降到 14.9 毫秒。

以上数字来自 2026-12-24 之前的构建。此后预设本身的解码已经更快，单独叠加普通解码设置反而会让单个请求略慢；
与下文的 C1 设置一起使用时仍有提升。以下为 2026-12-24 在 RTX PRO 4000 Blackwell 上使用 UD-IQ4_XS 的实测：
短提示，贪心输出 384 个 token，三次运行取中位数，各行输出文本相同。

| 解码，tok/s | 散文 | 代码 |
|---|---|---|
| 预设 | 134.5 | 134.2 |
| 预设 + 普通解码设置 | 132.1 | 132.5 |
| 预设 + 普通解码设置 + C1 设置 | 140.4 | 142.8 |

该构建使用 CUDA 13.2：ggml 的内核可以在前一个内核收尾时就开始，而这两组设置自带的内核不会。
更长的提示、多个并发请求，以及[关闭这种启动方式](../../eng/validation/README-qwen-native-scales.md#programmatic-dependent-launch-pdl)的构建
都没有重新测量。各选项单独使用时是否仍有收益，留待后续测量。

```bash
dotnet run --project TensorSharp.Server.Host -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b-cuda.json \
  --config config/local/qwen4-35b-a3b-cuda-plain-decode.json --no-spec --mmproj none
```

在单张 SM120 GPU 上，单路贪心解码可在普通解码设置之后叠加
[C1 设置](../../config/local/qwen4-35b-a3b-cuda-plain-c1.json)。
它将符合条件的单 token 解码行的共享专家投影、Sigmoid、缩放和相加合并执行，同时开启精确的
Q6_K 输出筛选，后者额外占用约 217 MiB 权重显存。可能胜出的候选继续用原始 Q6_K 算术评分，
同分时取 token ID 较小的候选。CCCL 3.2.0 上，当 QSA 池化键数在 1,025–4,096 之间时，
同一个内核按 ggml 的 CUB 稳定顺序排序，并压紧选中的缓存行。请求需将温度设为零。

```bash
TS_SCHED_MAX_RUNNING_SEQS=1 dotnet run --project TensorSharp.Server.Host -c Release -p:TensorSharpSkipMlxNative=true -- \
  --config config/qwen4-35b-a3b-cuda.json \
  --config config/local/qwen4-35b-a3b-cuda-plain-decode.json \
  --config config/local/qwen4-35b-a3b-cuda-plain-c1.json \
  --no-spec --mmproj none --sampling-precedence request
```

在 RTX PRO 4000 Blackwell 上使用 UD-IQ4_XS 和 F16 KV，对三条 10,047–10,048 token
的提示各测两轮，关闭推测解码和前缀缓存。输出 64 和 256 token 时，解码中位数从上一版
调优构建的 151.96 和 153.61 提升到 154.13 和 155.09 tok/s。同条件下 Strata 0.2.28
为 152.39 和 150.80 tok/s。TensorSharp 两档首 token 延迟中位数均为 2.04 秒，Strata
为 2.89 秒。TensorSharp 的 14 组配对输出逐字节一致，包括两条自然结束的留出题，答对数
保持 14/14。两版 TensorSharp 的采样显存峰值均为 21,460 MiB。这些测量早于 2026-12-24 更快的预设，之后没有重测。

CUDA DFlash2 还可以单独启用以下执行优化。
`TS_Q4E_CUDA_RESERVE_VERIFY_WINDOW=1` 在首次验证分配循环状态时预留首选短窗口容量，
首次遇到五行验证时可继续使用同一组缓冲区，保留已录制的其他宽度的图。收益在 64K 单路解码测到，测试通过
`TS_SPEC_ADAPTIVE=0` 固定验证调度。使用自适应策略时，验证加速可能改变暂停推测的时机，
从而改变普通解码和验证内核的执行顺序。
`TS_Q4E_CUDA_PACKED_HC_VERIFY=1` 在双路、合计四至八行的验证步中合并相邻的 Q8_0
超连接 down 和 inject 投影。

`TS_Q4E_DFLASH_SUFFIX_DRAFT=1` 可在同一请求的历史中精确匹配 16 个 token 的后缀，
取出紧随其后的八个 token 作为草稿。该选项默认关闭，适用于单设备 GGML CUDA 或 Metal 上的单路贪心文本解码。
有完整候选时，目标模型验证九行。其余步骤按当前 DFlash2 草稿上限执行。
CUDA 上可以同时使用 `TS_Q4E_CUDA_REPLAY_VERIFY_PREFIX=1`，在提交时重放已接受的循环前缀以减少显存。

`TS_PACKED_PROMPT_EMBEDDING=1` 让符合条件的单设备 GGML 提示块按原始格式传入已选嵌入行，
在 decoder 计算图内将它们展开为 F32。CUDA 的 Q5_K 和 Metal 的 IQ4_NL 路径均使用原权重，
省去在设备端另驻留整张嵌入表。

TensorAgent 从 48 GB 内存档位提供 **Qwen4 35B-A3B**，使用 Mac 预设固定的模型
文件、可选图像投影器和可选 DFlash2 草稿。已有模型可以在模型列表中下载并加载草稿。
成功挂载草稿且启用投机解码时，应用使用 DFlash2。没有草稿时仍可使用 n-gram 投机解码。
与 Mac 预设一样，应用始终使用 F16 缓存（不受其 KV 缓存设置影响），草稿长度由引擎决定。
旧版应用安装的草稿模型可以继续使用，模型列表会提供较新的版本。
详见[应用指南](../../TensorAgent/README.md)。

在 48 GB Apple Silicon Mac 上提供并发文本服务时，可在模型预设后追加
`--config config/local/qwen4-35b-a3b-metal-concurrency.json --no-spec`。该实测配置使用 F16 KV、每请求 16K
上下文、最多 16 路同时运行，以及共享的 16K token 池，使实测的 16 条 534-token 提示无需分两批
准入。长上下文容量使用独立配置。TensorAgent 会通过已有后端自动使用共享 Metal 执行优化；
应用的内存与缓存偏好独立于此服务端配置。

架构注册了 `cpu`、`cuda`、`ggml_cpu`、`ggml_metal`、`ggml_cuda` 与
`ggml_vulkan`，拒绝 `mlx`。下文记录的 Qwen4 模型验证覆盖 GGML Metal、GGML CUDA 与 Direct CUDA，
不代表所有已注册后端都已验证。

### 显存小于模型的 GPU

路由专家放不进 GPU 时（例如 16 GB 显卡上以 262K 上下文运行 UD-Q4_K_M），一部分专家在主机 seam 上运行。
首次启动与之后的启动放置方式不同：

- **首次启动。** 还没有该模型的路由画像时，尽可能多的整层把专家留在 GPU 上，其余层的路由专家在主机上计算；
  提示步骤把每个主机层被路由的专家流式送到 GPU。运行时记录每个专家被路由的次数，存于
  `~/.cache/tensorsharp/moe-routing`（`TENSORSHARP_MOE_PROFILE_DIR`）。
- **之后的启动。** 画像覆盖模型后，每层把最常被路由的专家留在 GPU 槽位中（分层方案），解码时其余专家由主机计算。
  提示步骤中，槽位之外的路由也在 GPU 上计算：`ggml_cuda` 按实测速率逐层、逐步选择整层流式（被路由的专家从页锁定的主机内存拷贝）
  或提示传送带（每个需要的专家从文件读入固定暂存区再拷贝）。流式还必须此刻能与槽位一起放进显存，否则由传送带处理该步。
  `TS_HOST_MOE_PROMPT_COLD=device` 保持传送带，`TS_HOST_MOE_PROMPT_COLD=0` 让提示步骤不走槽位
  （见[环境变量矩阵](../env_var_feature_matrix_zh-cn.md)）。
- **加载时锁页。** 之后的启动会在加载期间、开始服务之前页锁定分层层的专家堆叠，使第一个请求即以全速流式。
  只锁定流式在服务分配之后仍放得下的层：加载时的空闲显存减去为步骤图和 KV 缓存增长预留的 3 GiB（与放置规划相同的预留），
  并以主机锁页预算（内存上限的 60%，`TS_HOST_MOE_PIN_MAX_MB`）为上限。其余层的提示步骤走传送带，除非某步运行时有空间流式。
  所测驱动会复制只读文件映射中被锁定的页（约 0.5 s/GiB），该模型 18.8 GiB 的堆叠（40 层中的 40 层）锁定用时 7.5–8.5 s，
  服务就绪因此晚 7–8 s。UD-Q4_K_XL 在 A40 上用 24 GB 分层方案时，8.8–9.0 s 锁定 19.9 GiB，就绪由 12–13 s 变为 22–23 s。
  `TS_HOST_MOE_PROMPT_COLD=device` 同时关闭该选择与锁页。

测量条件：RTX A5000 保留 15,400 MiB 空闲（占住其余显存以模拟 16 GB 显卡），`ggml_cuda`，UD-Q4_K_M，262,144 token 上下文，
8 个 CPU 上 `--cpu-moe-threads 7`，`--no-skills --no-multi-agent`。每个请求为 1,885 token 提示、512 个输出 token、温度 0。
“就绪”指从启动到开始监听的时间；“第一个请求”为启动后的第一个请求；预填充与解码为其后三个请求，共四次启动（整层方案为两次）：

| 启动 | 放置 | 就绪 | 第一个请求首 token | 预填充 tok/s | 解码 tok/s |
|---|---|---|---|---|---|
| 首次 | 整层 | 11–12 s | 10.2–10.5 s | 1,311–1,346 | 41.5–42.4 |
| 之后 | 分层，仅传送带（`TS_HOST_MOE_PROMPT_COLD=device`） | 11–13 s | 4.8–5.4 s | 478–534 | 51.9–54.0 |
| 之后 | 分层，逐层逐步选择（默认） | 19–20 s | 2.0–2.1 s | 1,238–1,328 | 53.2–54.9 |

仅传送带一行按引入该选择之前的默认行为测得（main 281aa0ed2）。启用选择后，流式从页锁定内存实测约 16 GB/s（每层端到端），
传送带约 5.4 GB/s：一层冷专家 22–28 ms 对 62–87 ms。用 `TS_HOST_MOE_TIMING=1` 统计，加载时锁定的层在运行时没有一层因空间不足而无法流式。
同一画像、使用完整 24 GB 时，之后的启动就绪 20 s（仅传送带 12 s），第一个请求首 token 2.1–2.2 s（2.6–2.7 s），
预填充 1,741–1,773 tok/s（仅传送带 1,292–1,504）。首次启动的整层方案则在第一个请求中锁定各主机层的堆叠，
因此该请求约需 10 s。

## 架构与执行

已检查的主模型头部包含：

| 组件 | Qwen4-35B-A3B |
|---|---|
| 解码器 | 40 层，隐藏宽度 2048 |
| 注意力 | 30 个 Gated DeltaNet 层，10 个 Qwen Sparse Attention 层，每第四层为 QSA |
| QSA | 16 个查询头、2 个 KV 头，头宽 256；索引器 top-k 为 2048，压缩比为 4 |
| 专家 | 256 个路由专家，每 token 选 8 个，另有一个共享专家；FFN 宽度 512 |
| 超连接 | 4 条残差流，低秩维度 256 |
| PLE | 第 1 层（从 0 计数），n-gram 大小 3，16 个宽度 128 的头，卷积核 4 |
| 位置编码 | RoPE 基数 10,000,000，64 个旋转维度，多模态分区 `[11, 11, 10, 0]` |

运行时从 GGUF 读取这些尺寸，不假定它拥有 Flash Next 的 48 层或 512 个专家。
每个解码层混合超连接流，运行 GDN 或门控 QSA，执行路由与共享专家，再写回各条流。
PLE 从映射的 GGUF 表中读取 n-gram 行，把门控投影和卷积结果加入流。
QSA 在缓存不超过 2051 个位置时使用稠密注意力，超出后选择完整块。

对于包含重复 n-gram 的提示，可用 `TS_Q4E_PLE_COALESCE_PREFILL=1` 测试主机侧 PLE 读取优化。
预填充块至少请求 1,024 行（本模型为 64 个 token），且至少八分之一的请求重复时，
每个不同行只读取一次。运行时在提交给执行器前恢复 token 和各头的原始行序。
该选项适用于 GGUF 和 Safetensors 的主机读取及下一块预取，默认关闭。
逐 token 解码和设备映射的 PLE 查表继续使用原执行路径。

共享运行时提供独立请求 slot、连续批处理、前缀复用与检查点、主机专家卸载及加速器
专家分层；还提供整层放置（`--layer-split`）、按 rank 的张量并行（`--tp`，在
`cuda` / `ggml_cuda` 上）及混合放置。内存与速度取决于量化、缓存长度、卸载和硬件；
Flash Next 的测量不能代表 Qwen4 性能。实现细节见[预览版卡片](qwen38-flash-next_zh-cn.md)、
[`Qwen4ExpArchitecture`](../../TensorSharp.Models/Models/Qwen4Exp/Qwen4ExpArchitecture.cs)
与 [`Qwen4ExpRuntimeModel`](../../TensorSharp.Models/Models/Qwen4Exp/Runtime/Qwen4ExpRuntimeModel.cs)。

思考和 Qwen XML/JSON 工具调用使用 `qwen4exp` 聊天协议；协议会区分 Qwen4 与
Flash Next 的模板。Qwen4 使用紧凑的 `<think>` / `<think></think>` 生成后缀，
把工具结果渲染为 `role: "tool"` 回合，并按模板约定保留此前的 assistant 思考。

模板用 Python 的 `str` 写出标量参数，所以模型会把布尔参数写成
`<parameter=recursive>` `True`。参数按工具声明的 schema 定型：这次调用到达客户端时是
`"recursive": true`，字符串参数则把 `2026`、`true` 这样的文本保留为字符串
（[规则](../../FEATURES_zh-cn.md#工具调用--函数调用)）。

在 `/v1/chat/completions` 上，`tool_choice` 设为 `"required"` 或指定函数时，
[XML 工具语法](../../TensorSharp.Server/ProtocolAdapters/OpenAIChatAdapter.QwenXmlTools.cs)限制模型只能调用请求声明的函数。
关闭思考时从首个 token 开始约束，开启时从 `</think>` 后开始。
`parallel_tool_calls: false` 将调用限制为一次。强制调用工具不能与 `response_format` 同用。
此约束根据 Qwen4 模板启用，共用架构标识的 Flash Next 不受影响。

默认的 `auto` 下，所有路由都会把模型自行开始的调用
[约束到结束标签](../structured_output_grammar.md#calls-the-model-opens-itself)。
此前 Qwen4 有时会在调用中途结束回合。若回复始终没有写出 `<tool_call>`，则不受约束：
语法不会启动，llama.cpp 的语法同样不会启动。

Qwen4 有时会用模板没有要求的形式写出调用：

```xml
<function_calls>
<invoke name="lookup_order">
<parameter name="order_id">ORD-162639</parameter>
</invoke>
</function_calls>
```

只要这个块完整，并且其中每个函数都由请求声明，解析器就把它读作这次调用，参数值同样按
schema 定型。流式输出时，调用在块结束后一次性送达，不会先给出调用名。块位于思考内容、
Markdown 代码块或行内代码中时仍是文本；缺少某一部分的块，以及以函数名为标签的内容
（`<lookup_order>`），也是文本。

API 接受 `low`、`medium`、`high` 与 `xhigh` 思考等级。对 Qwen4，`medium`
渲染为 `high`，`xhigh` 保持独立等级。若没有显式思考开关覆盖，`off` 或 `none`
请求会关闭思考。顶层 `reasoning_effort` 与
`chat_template_kwargs.reasoning_effort` 都可读取，顶层字段优先。既没有开关也没有
等级时，TensorSharp 端点默认关闭思考，与上游模板默认开启思考的行为不同。
仓库中的 [Qwen4 聊天协议测试](../../InferenceWeb.Tests/Qwen4ChatProtocolTests.cs)
对照 Hugging Face 参考渲染检查 GGUF 模板，并检查这一有意保留的默认值差异。

### M5 级 Mac 上的速度（`ggml_metal`）

在 GPU 支持 Metal 4 tensor API 的 Mac（M5 及更新）上，使用 F16 缓存、专家权重在 GPU 内存中时，
一步的计算几乎全部由 TensorSharp 自己的 kernel 完成（[设计](../design/unified-execution.md)）。
它们由共享运行时安排，其他模型也会用到其中适合自己的部分。

- **不超过 16 行的解码步与验证步。** 专家层连同共享专家、超连接的读或写、一个 delta-net 层、一层的注意力连同位置选择，
  以及草稿模型的注意力、卷积和候选选择，各为一个节点。一个节点处理该步中的所有请求。
  验证 8 行的一步为 26 ms（此前 35 ms），16 行为 34 ms（此前 56 ms），4 个请求各 8 行为 49 ms（此前 149 ms）。
- **两步之间。** delta-net 状态越过已接受各行的更新排在下一次起草之后执行；草稿模型只对
  [文本所在的那部分词表](../speculative_decoding.md#the-part-of-the-vocabulary-a-block-is-drafted-from)打分；
  一步的 n-gram 行在其第一层运行时读取。
- **提示步。** 路由专家以分块方式计算，共享专家同时进行；delta-net 递推每 16 行一块；超连接流分块处理，
  使数据留在 GPU 缓存中；注意力见[下文](#ggml_metal-上提示的注意力)。稀疏层对 cell 的选择是一个节点，n-gram 层也是一个节点。
  超连接流以半精度从一次写传到下一次读；从 512 行起，与文件中稠密 Q8_0 矩阵的乘积把各行舍入到 8 位（每 32 个输入一个缩放系数），路由专家仍使用 F16 行，
  生成回复的各步从不舍入。
  结束提示的那一步只为输出头读取的那一行计算最后一层的专家，之前的各步不计算它们。单个请求的前一部分 token 先行计算，
  同时从文件读取其余 token 的 n-gram 行。
- **同时到达的请求**共有的文本只计算一次。

`TS_METAL_STEP_KERNELS` 可分别开关各部分（[开关列表](../env_var_feature_matrix_zh-cn.md)）。`q8_0` 或 `q4_0` 缓存仍使用
ggml 的注意力 kernel：使用 `q8_0` 时解码慢 4–11%。

48 GB M5 Pro 上的 `UD-Q4_K_XL`，中位数，温度 0，关闭思考，2026 年 12 月 26 日和 27 日测量，各引擎单独运行。TensorSharp 使用各版本自己的
[Metal 预设](../../config/qwen4-35b-a3b.json)，两个版本的草稿模型不同（见[下文](#投机解码与验证限制)）；
Splash 使用精确模式、同一个 GGUF 文件和 incoai 的草稿模型：

|  | `0e0c7deee` | 当前版本 | Splash 1.9.1 |
| --- | ---: | ---: | ---: |
| 0.5K / 2K / 8K token 的提示（tok/s） | 1,472 / 1,913 / 2,014 | 2,626 / 3,265 / 3,331 | 2,805 / 3,378 / 3,453 |
| 短提示的首 token：代码 / 英文散文 / 中文（ms） | 141 / 134 / 165 | 85 / 71 / 65 | 63 / 61 / 54 |
| 解码：代码 / 英文散文 / 中文（tok/s） | 96 / 67 / 61 | 152 / 95 / 85 | 180 / 111 / 100 |
| 解码：照抄并改写输入（tok/s） | 189 | 345 | 293 |
| 解码：8K 文档之后（tok/s） | 74 | 117 | 152 |
| 4 / 8 / 16 个请求同时，总速度（tok/s） | 133 / 199 / 239 | 181 / 263 / 364 | 212 / 301 / 424 |
| 4 个 16K 提示同时：首 token 中位数（s） | 37.6 | 12.9 | 12.5 |
| 16 个不同类型的请求同时：单个请求用时的中位数（s） | 20.2 | 5.11 | 5.03 |
| 31 个智能体任务：单个任务用时的中位数（s） | 7.64 | 3.01 | 3.04 |

单个新的英文散文提示的首 token 时间（秒），2026 年 12 月 27 日测量，各运行一次：

| 提示 token 数 | `0e0c7deee` | 当前版本 | Splash 1.9.1 |
| ---: | ---: | ---: | ---: |
| 3,952 | 2.91 | 1.27 | 1.23 |
| 14,119 | 7.51 | 4.24 | 4.14 |
| 29,534 | 15.6 | 8.87 | 8.88 |
| 67,751 | 40.4 | 20.9 | 21.1 |
| 121,004 | 81.7 | 39.0 | 39.4 |

此后提示步的提升，单个请求，2026 年 12 月 30 日测量（tok/s）：

| 提示 token 数 | 上述版本 | `--prompt-products f16` | 默认（`int8`） |
| ---: | ---: | ---: | ---: |
| 1,820 | 2,598 | 2,737 | 2,913 |
| 7,575 | 3,151 | 3,362 | 3,655 |
| 28,455 | 3,198 | 3,411 | 3,737 |

稠密乘积的舍入没有可测的代价：在 2,303 token 的提示之后对 55,296 个 token 的真实文本计算，困惑度在 `int8` 下为 4.783，`f16` 下为 4.783，每次 8 行计算为 4.780；
概率最高的 token 相同的位置分别占 96.1% 和 96.8%。60 个问题（针对 8,000 token 的文档，以及最长 25,000 token 的对话）中，`int8` 答对 51 个，`f16` 答对 50 个。

这些 kernel 也更忠实于文件中的权重：ggml-metal 的矩阵 kernel 解码其 Q4_K 专家时误差为 0.30%（均方根），TensorSharp 的为 0.02%。
因此贪心回复的措辞可能与早期版本不同。99 道题（其中 50 道来自 GSM8K）逐个运行时答对 96 道，4 道同时运行时答对 94 道
（`0e0c7deee` 为 95 道和 95 道，Splash 为 94 道和 95 道）；73,728 个 token 真实文本上的困惑度为 6.164（之前为 6.166）。

### `ggml_metal` 上提示的注意力

在 GPU 支持 Metal 4 tensor API 的 Mac（M5 及更新）上，使用 F16 缓存时，提示各行的注意力由 TensorSharp
自己的节点（`tsg_prompt_attn`）计算。QSA 层读取全部位置，或只读取该层所选的位置，都由它处理，窗口宽度不限。
32 行（token，查询头）共用一个线程组以及其中任一行能看到的位置，所以每个键和值只需为这 32 行读取一次；
某一行看不到的位置在该行中没有权重。相邻 token 选择的块大多相同：在一段 11,000 token 的提示中，
四个相邻 token 所选位置的并集是单个 token 的 1.1–1.7 倍。节点直接从选择结果生成列表，不再写出选中掩码。

48 GB M5 Pro 上使用 [Metal 预设](../../config/qwen4-35b-a3b.json)运行 `UD-Q4_K_XL` 的首 token 时间
（一次一个请求，只比较注意力这一项改动）：

| 提示 token 数 | ggml 的 flash attention 或此前的内核 | 本节点 |
| ---: | ---: | ---: |
| 2,489 | 878 ms | 847 ms |
| 4,281 | 1,553 ms | 1,456 ms |
| 6,743 | 2,405 ms | 2,147 ms |
| 11,375 | 4,301 ms | 3,649 ms |

它把 softmax 权重取为半精度，因此每一行与精确结果的差约为其典型大小的 1e-3 以内（在分数差异极大的测试中为 5e-3）。在英文与中文文档和代码的
73,728 个计分 token 上（窗口为 4K 与 12K），使用它时困惑度为 6.1620，不使用时为 6.1661，只用 ggml 的内核时为 6.1655。
共享运行时的其他模型也用它处理因果掩码和滑动窗口掩码：在同一台 Mac 上，它们的提示处理快了 0–5%。
`q8_0` 与 `q4_0` 缓存仍使用 ggml 的 flash attention，`TS_METAL_STEP_KERNELS` 去掉 `128` 部分时也是如此。

## 投机解码与验证限制

Unsloth 目标模型内嵌 NextN MTP 草稿块。直接加载目标模型时，可传入 `--spec` 使用
内嵌草稿，或传入 `--draft-model /path/to/Qwen4-35B-A3B-DFlash2-Q8_0.gguf` 使用预设中的
[DFlash2 伴随 GGUF](https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF/tree/7be07e1b0043b6de7365249638ff8444041f6c9c)。
传入 `--no-spec` 可关闭投机解码并跳过预设的草稿下载。DFlash2 草稿图在块内使用
因果注意力，并读取目标模型从零开始计数的第 20、24、28、32、36 层混合器输入。
共享运行时用目标模型验证草稿 token。该草稿模型每步最多提出七个 token，运行时根据
[在本机测量一次的步骤耗时](../speculative_decoding.md#windows-and-drafts-from-measured-cost)
选择每一步的长度。可用 `--spec-draft N` 按负载设置草稿上限。`--spec-pmin` 会关闭这种选择，
此时草稿模型按给定的置信度阈值每步最多提出四个 token。批量验证时，
贪婪解码的文本可能变化。单设备加载选择此草稿头时会跳过目标模型内嵌的 MTP 块。
在显存不超过 24 GiB 的单张 `ggml_cuda` GPU 上，该草稿头默认将单请求的预填充块
限制在 2,048 个 token 以内。

预设使用 [incoai 的草稿模型](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)，它在
[RadixArk 的草稿模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)基础上用长上下文继续训练。
2026 年 12 月 25 日之前预设使用的是
[RadixArk 的版本](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF)，其文件仍可加载。
在 M5 Pro（`ggml_metal`，UD-Q4_K_XL）上以相同上下文重放 218 轮智能体对话记录，新草稿模型每个验证步
产出 5.62 个 token，旧版为 5.12 个，解码速度分别为 216 与 202 tok/s；短提示上两者速度相同。
llama.cpp 转换工具为这类草稿模型写入的文件会注明草稿模型读取目标层的哪个状态
（`dflash.target_feature_tap`）。TensorSharp 会读取这个键，并拒绝目标模型无法提供其所需状态的草稿模型。

**使用内嵌 MTP 头时显式传入 `--spec`。** 直接加载 Unsloth 权重或仅用 CUDA 基础预设时，默认采用普通解码。
Metal 和智能体预设已配置外部 DFlash2 草稿模型，可用时自动启用。
在低温度的单路解码中、且 GPU 有余量容纳草稿头时，建议加上 `--spec`。测量条件：24 GB RTX A5000，
`ggml_cuda`，Unsloth `UD-Q4_K_M` 包（修订版 `3260a77d6f04ad2a5b227b1915b6a1d148140fad`），
全部路由专家常驻显存，默认上下文，`--no-skills --no-multi-agent`；每个请求为 1,885 token
提示、512 个输出 token、温度 0；每次启动取三次的中位数，共两次启动。

| | 解码 tok/s | 预填充 tok/s |
| --- | --- | --- |
| `--spec` | 111.1（108.9–114.3）与 112.5（110.0–115.3） | 3,259–3,370 |
| 不开启 | 96.6–97.4 | 3,105–3,351 |

即解码约 +15%，预填充的差异在测量波动范围内。温度 1.0 的采样请求接受的草稿更少，
预计收益更小，但未测量。

草稿头是该包的第 40 块。在 `UD-Q4_K_M` 中其张量合计约 0.59 GB（其中 0.55 GB 为路由专家），
运行时还会占用自身的 KV 单元与验证缓冲区，但总显存占用未单独测量。另行发布的
`mtp-Qwen4-35B-A3B-Q8_0.gguf` 伴随文件是另一个更大的文件（2.0 GB）。以上测量只覆盖一种 GPU
型号和一种量化，并不改变默认设置。

DFlash2 的贪婪文本对照中，M5 Pro 的两组均通过 79/80 项，RTX PRO 4000 Blackwell
的两组均通过 80/80 项，各设备的逐项评分与普通解码一致。

此前在 2026 年 12 月 4 日使用普通解码或内嵌 MTP 进行了完整模型检查：

- [Metal UD-Q4_K_XL](../../config/qwen4-35b-a3b.json)，48 GB M5 Pro：文本与 MTP 测量覆盖 512、4K、16K token 提示；投影器正确回答了四个图像问题中的三个。
- [GGML CUDA UD-IQ4_XS](../../config/qwen4-35b-a3b-cuda.json)，24 GB RTX A5000：文本、并发服务与单流 MTP 测量；GSM8K 前 50 个测试问题中答对 49 个。
- [TensorAgent 目录条目](../../TensorAgent/src/TensorAgent.Core/Catalog/ModelCatalog.Qwen4.cs)：M5 Pro 上的 Debug Mac 应用通过了七个聊天场景，使用应用当时的 `q4_0` 缓存与投影器。这不代表 Windows 或物理 iOS 设备已经验证。

[验证工具](../../eng/validation/qwen4/README.md)提供可重复的吞吐、质量、多轮缓存
和工具循环探针。已有检查有具体的量化、设备、提示长度和配方边界；图像准确率并非
完美，也不能据此确认所有后端、多 GPU/卸载设置、视频输入或声明的 1M 上下文。
Flash Next 测量与合成运行时测试属于另一组证据。

随后进行的共享执行器验证使用 Qwen4-35B-A3B，覆盖 64K、128K、256K 输入，
并独立测量 C1/C4/C8/C16 并发服务：

- 32 GB RTX PRO 4500 Blackwell 上，`ggml_cuda` 与 Direct `cuda` 使用和 vLLM、
  SGLang 相同的 RadixArk NVFP4 Safetensors。llama.cpp 对照使用 UD-IQ4_XS GGUF，
  权重量化不同，限制了跨引擎质量结论。
- 48 GB M5 Pro 上，TensorSharp `ggml_metal` 与 llama.cpp 使用相同的 Qwen4
  UD-Q4_K_XL GGUF 和 F16 KV。TensorSharp 首次 256K 运行在闲置主缓存也按完整窗口分配时
  耗尽 Metal 内存。当前 [256K 容量覆盖配置](../../config/local/qwen4-35b-a3b-metal-256k.json)
  将初始主缓存设为 512 token，使用 1,024-token 预填充块、1 GB 未锁页的主机专家缓存和
  128-token 输出上限，已完成性能与长检索测试。每个请求仍按提示和输出预留容量，
  262,400-token 窗口上限不变。上面的独立并发配置使用实际 534-token 输入进行测量。
- MLX 改动通过 28 项原生执行器测试与真实 Qwen4 的统一运行时诊断进行检查。
  最新 64K/128K/256K 内部性能测试均完成 128 个输出 token，每档检索均找回三个代码；
  64K 检索仍未通过严格三行格式检查。这些测试不覆盖 HTTP 服务质量或并发能力。
  公开 Qwen4 MLX 加载入口仍禁用，这不是已支持的 MLX 服务配方。

这些检查不能证明普遍的质量等价，也不代表性能已经达到 SGLang。生成的报告、轨迹与
逐项结果保存在被忽略的 `docs/validation/`；可复用的对比渲染工具位于
`eng/validation/qwen4/`。原生验证使用未修改的上游 ggml
`bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4`。不可用或跳过的设备、模型场景不计为通过。
