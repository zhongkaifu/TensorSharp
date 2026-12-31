// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

using TensorSharp.Graph;
using TensorSharp.MLX;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// The Qwen-VL vision tower (mmproj projector types <c>qwen3vl_merger</c> / <c>qwen35</c>: Qwen 3.5 and its successors,
    /// Qwen 3.8 Flash Next, Qwen3-VL, and Qwen-Image-2.1's Qwen3-VL-8B companion) as graph programs on the executor of the
    /// model's allocator (GGML metal/cuda/cpu/vulkan, the managed CPU, MLX, direct CUDA; <see cref="NetworkGraph"/>). The
    /// network is llama.cpp's <c>tools/mtmd/models/qwen3vl.cpp</c> and HF transformers' <c>Qwen3VLVisionModel</c>:
    /// <list type="number">
    /// <item>the patch embedding: a conv3d of kernel (2, P, P) over a temporal patch of two frames, as a product with the
    /// host's im2col rows (a still image meets both temporal slices summed; a video pair's rows hold both frames side by side
    /// against the slices side by side), plus <c>v.patch_embd.bias</c>, then the learned position grid bilinearly resampled to
    /// the image's grid (host-side, per geometry); every row is in spatial-merge block order, the four patches of each
    /// 2 x 2 block consecutive, so the mergers below are reshapes;</item>
    /// <item>the pre-LN blocks: LayerNorm (with bias), the fused biased [q | k | v] projection, ggml's VISION rotary on q and
    /// k (pairs (i, i + d/2), the first quarter of the head turned by the patch's row, the second by its column, each with
    /// its own frequencies), attention over every patch of the image, the biased output product, residual; LayerNorm, the
    /// GELU MLP (tanh form; erf on the Qwen-Image companion), residual;</item>
    /// <item>where the projector has DeepStack mergers (Qwen3-VL), after block i of each <c>v.deepstack.i</c>: the 2 x 2
    /// blocks' four rows concatenated, LayerNorm at that width, fc1, GELU, fc2;</item>
    /// <item><c>v.post_ln</c>, then the final merger: each block's four rows concatenated, <c>mm.0</c>, GELU, <c>mm.2</c>
    /// (the mergers' GELU is the tanh form for Qwen 3.5, erf for Qwen3-VL and the Qwen-Image companion).</item>
    /// </list>
    /// Several same-sized video pairs run as one program (their rows stacked; attention stays within a pair). A large image
    /// runs as several programs over consecutive block ranges when the caller can yield between them. Calls are serialized
    /// per instance. GLM-5.3 Flash's GLM-OCR tower is this program with its differences as flags
    /// (<see cref="FromGlmOcr(string, IAllocator, BackendType)"/>, QwenVLVisionTower.GlmOcr.cs).
    /// </summary>
    public sealed partial class QwenVLVisionTower : IDisposable
    {
        private const string PatchKernel = "v.patch_embd.weight";
        private const string PatchKernel1 = "v.patch_embd.weight.1";
        private const string PatchBias = "v.patch_embd.bias";
        private const string PositionTable = "v.position_embd.weight";
        private const string StillKernel = "v.patch_embd.still";
        private const string PairKernel = "v.patch_embd.pair";

        /// <summary>Bytes the executors whose attention holds every score at once (the managed CPU, direct CUDA) may hold for one
        /// piece of query rows' scores.</summary>
        private const long AttentionScoreBudget = 256L << 20;

        /// <summary>The products' precision requests (<see cref="NetworkBuilder.MatMul(NetValue, NetValue, int, int)"/>: the
        /// accumulator's and the smallest the activations may be rounded to; 0 the backend's default). See the constructor.</summary>
        private readonly int _productAccumulation, _productOperands;

        /// <summary>The patch embedding's source precision (its kernels are F32 on every backend): half operands on direct
        /// CUDA, as the products'.</summary>
        private readonly int _patchOperands;
        private readonly bool _waitsPerBlock;

        /// <summary>Most geometries whose host tables are kept (the position rows of a 16K-patch image are 75 MB).</summary>
        private const int MaxCachedGeometries = 6;

        private readonly bool _materializesAttention;
        private readonly bool _packsViews;
        private readonly bool _blockGeluErf;
        private readonly bool _mergerGeluErf;
        private readonly float[] _positionTable;
        private readonly int[] _deepStackBlocks;
        private readonly bool _hasPatchBias;
        private readonly Dictionary<long, Geometry> _geometries = new();
        private readonly LinkedList<long> _geometryOrder = new();
        private readonly object _sync = new();
        private float[] _patchStaging;
        private IDisposable _stagingPin;
        private readonly object _residencyLock = new();
        private bool _disposed;

        private ModelBase _hostModel;
        private Qwen4ExpRuntimeModel _coldCudaTowerOwner;
        private int _mediaPreparations;
        private bool _madeRoomForMedia;

        /// <summary>Load the tower of the mmproj at <paramref name="mmProjPath"/> onto <paramref name="allocator"/> (the model's;
        /// <paramref name="backend"/> is its backend, which decides the weights' formats).</summary>
        /// <param name="mergerGeluErf">The mergers' GELU is the exact (erf) form (Qwen3-VL); otherwise the tanh form, as the
        /// blocks' (Qwen 3.5).</param>
        /// <param name="qwenImage21">The Qwen-Image-2.1 companion: validated as one, and erf GELU in the blocks and the
        /// mergers.</param>
        public QwenVLVisionTower(string mmProjPath, IAllocator allocator, BackendType backend, bool mergerGeluErf = false,
            bool qwenImage21 = false)
            : this(mmProjPath, allocator, backend, mergerGeluErf || qwenImage21, blockGeluErf: qwenImage21, qwenImage21Companion: qwenImage21,
                executor: null)
        {
        }

        /// <summary>The tower with its activations named: <paramref name="blockGeluErf"/> the blocks' exact GELU (the Qwen-Image
        /// companion's), <paramref name="mergerGeluErf"/> the mergers'; <paramref name="qwenImage21Companion"/> validates the
        /// mmproj as Qwen-Image-2.1's companion. The programs run on <paramref name="executor"/> where given (null: the one
        /// registered for the allocator).</summary>
        internal QwenVLVisionTower(string mmProjPath, IAllocator allocator, BackendType backend, bool mergerGeluErf, bool blockGeluErf,
            bool qwenImage21Companion, IGraphExecutor executor)
            : this(OpenMmproj(mmProjPath), ownsFile: true, miniMaxH3: false, glmOcr: null, allocator, backend, mergerGeluErf, blockGeluErf,
                qwenImage21Companion, executor)
        {
        }

        /// <summary>
        /// MiniMax-H3's tower: the Qwen3-VL-32B vision tower inside H3's text-encoder GGUF (<c>qwen3vl_32b_minimax_h3-*.gguf</c>),
        /// under its Hugging Face names (<c>visual.*</c>) and with no metadata: the hyperparameters come from the tensors' shapes
        /// and Qwen3-VL's fixed values (16 heads, merge 2, rope base 10000, the DeepStack taps after blocks 8 / 16 / 24 of 27).
        /// The mergers' GELU is the exact form, the blocks' the tanh form. <paramref name="gguf"/> stays the caller's.
        /// </summary>
        public static QwenVLVisionTower FromMiniMaxH3(GgufFile gguf, IAllocator allocator, BackendType backend)
            => FromMiniMaxH3(gguf, allocator, backend, executor: null);

        internal static QwenVLVisionTower FromMiniMaxH3(GgufFile gguf, IAllocator allocator, BackendType backend, IGraphExecutor executor)
        {
            ArgumentNullException.ThrowIfNull(gguf);
            return new QwenVLVisionTower(gguf, ownsFile: false, miniMaxH3: true, glmOcr: null, allocator, backend, mergerGeluErf: true,
                blockGeluErf: false, qwenImage21Companion: false, executor);
        }

        /// <summary>Qwen 3.5's tower from a file under the names of its projector's that is not one by itself (Sophon-Realtime v2 ships its picture
        /// encoder in safetensors): <paramref name="gguf"/> becomes the tower's to close.</summary>
        internal static QwenVLVisionTower FromView(GgufFile gguf, IAllocator allocator, BackendType backend, IGraphExecutor executor = null)
            => new(gguf, ownsFile: true, miniMaxH3: false, glmOcr: null, allocator, backend, mergerGeluErf: false, blockGeluErf: false,
                qwenImage21Companion: false, executor);

        private static GgufFile OpenMmproj(string mmProjPath)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmProjPath);
            return new GgufFile(mmProjPath);
        }

        private QwenVLVisionTower(GgufFile gguf, bool ownsFile, bool miniMaxH3, GlmOcrPolicy glmOcr, IAllocator allocator, BackendType backend,
            bool mergerGeluErf, bool blockGeluErf, bool qwenImage21Companion, IGraphExecutor executor)
        {
            _blockGeluErf = blockGeluErf;
            _mergerGeluErf = mergerGeluErf;
            _glmOcr = glmOcr != null;
            _glmOcrPolicy = glmOcr;
            try
            {
                ArgumentNullException.ThrowIfNull(allocator);
                if (qwenImage21Companion) QwenImage.QwenImage21CompanionValidation.ValidateVision(gguf);
                if (_glmOcr) ReadGlmOcrHyperparameters(gguf);
                else if (miniMaxH3) ReadMiniMaxH3Hyperparameters(gguf);
                else ReadHyperparameters(gguf);
                // GLM-OCR has no learned position grid (its patches are placed by the 2-D rotary alone).
                _positionTable = _glmOcr ? null : ReadPositionTable(gguf, miniMaxH3 ? MiniMaxH3Prefix + "pos_embed.weight" : PositionTable);
                IGraphExecutor runs = executor ?? GraphExecutors.For(allocator);
                // F32 weights where the executor multiplies them faster or nearer F32 than their F16 / BF16 file format, as the
                // per-op tower held them on every backend: the managed CPU executor's packed GEMM (1,198 ms where its F16 kernel
                // took 1,965 over a Qwen3.5-0.8B tower's 4096-patch encode on an M5 Pro), ggml-cpu, which rounds an F16
                // weight's activations to F16 whatever is asked (F32 weights gave the per-op tower's rows exactly, at its speed;
                // F16 weights were 13% faster at 1.1-1.2x its distance from the F32 tower), and ggml-vulkan (no device here to
                // measure its F16 kernels' rounding on).
                Weights = new NetworkWeights(allocator, backend)
                {
                    // Direct CUDA: F32 weights on half-operand GEMMs (below), as the per-op tower held them.
                    FloatProductsAsF32 = runs is ManagedGraphExecutor || backend is BackendType.GgmlCpu or BackendType.GgmlVulkan or BackendType.Cuda,
                    // The blocks' down projection reads 4304 values a row (not whole 32-value groups): held F16 on the CUDA
                    // backends, where it runs on the tensor cores like the other three (as an F32 copy it took a quarter of a
                    // direct-CUDA encode on SGEMM, and on ggml_cuda it missed TensorSharp's tensor-core linear), and on ggml_metal,
                    // whose matrix units read half the bytes so and round the activations alone.
                    FloatProductWidthMultiple = backend is BackendType.Cuda or BackendType.GgmlCuda ? 8 : backend is BackendType.GgmlMetal ? 16 : 32,
                    // A BF16 projector (Qwen3.8's) as F16 on ggml_cuda, where its BF16 products missed TensorSharp's F16 linear
                    // (Qwen3.8-27B's tower 370 ms on a 1792 x 1344 image where the per-op tower took 293; 280 as F16, the same rows),
                    // and on MLX, at its BF16 speed and nearer the F32 tower (Qwen3.8 Flash Next's on that image: 4.1e-3 relative
                    // L2 where BF16 gave 4.9e-3, M5 Pro). ggml-metal's BF16 products measured the same as F16. On direct CUDA, as
                    // BF16 weights, the products had rounded the activations to BF16 (1.5e-2 from the F32 tower, where the per-op
                    // tower's F32 copies gave 2.8e-3); the F32 copies there avoid that too.
                    BFloat16ProductsAsF16 = backend is BackendType.GgmlCuda or BackendType.Mlx,
                    ReadsFirst = name => name is PatchKernel or PatchKernel1,   // (AddPatchKernels)
                };
                if (miniMaxH3)
                {
                    // MiniMax-H3's BF16 tensors stay in its text encoder's mapping (the caller keeps that file open), as the per-op
                    // tower read them, where the backend multiplies BF16 as it stands: ggml_metal, ggml_cuda, MLX, the managed CPU
                    // executor and direct CUDA (its F32 products over BF16, below). F32 copies on ggml_cpu (ggml-cpu's BF16
                    // products round the activations to BF16: the per-op tower read 2-4e-2 from transformers' F32 tower there)
                    // and ggml_vulkan. Measured on 1,584 / 4,096 / 9,408 patches: on ggml_cuda (A40) BF16 encodes in 122 / 271 /
                    // 560 ms at 3.3e-3 / 2.7e-3 / 5.4e-3 from transformers' F32 tower (the per-op tower: 134 / 346 / 813 ms at
                    // 3.0e-2 / 2.0e-2 / 3.9e-2); F16 copies saved 44-73 ms an encode and took 1.5 s to make each time a
                    // diffusion conditioner opened the tower. F32 copies on MLX held 3.8-4.2 GB more for the same rows, F16 copies
                    // there 0.5 GB more and no closer.
                    Weights.MapFileBlocks = true;
                    Weights.BFloat16ProductsAsF16 = false;
                    Weights.FloatProductsAsF32 = backend is BackendType.GgmlCpu or BackendType.GgmlVulkan;
                    _waitsPerBlock = true;
                }
                if (_glmOcr) ApplyGlmOcrWeightPolicy(backend);
                if (miniMaxH3) LoadMiniMaxH3Weights(gguf);
                else if (_glmOcr) LoadGlmOcrWeights(gguf);
                else
                {
                    // (A projector file has the patch kernel's two temporal slices, a checkpoint the whole.)
                    bool wholeKernel = gguf.Tensors.TryGetValue(PatchKernel, out GgufTensorInfo kernel) && kernel.Shape.Length == 5;
                    Weights.LoadGguf(gguf, n => (n.StartsWith("v.", StringComparison.Ordinal) && n != PositionTable && !(wholeKernel && n == PatchKernel))
                        || n.StartsWith("mm.", StringComparison.Ordinal));
                    if (wholeKernel) AddPatchSlices(gguf, PatchKernel);
                }
                _deepStackBlocks = _glmOcr ? ValidateGlmOcrWeights(out _hasPatchBias) : ValidateWeights(out _hasPatchBias);
                AddPatchKernels();
                // Layer norms in one pass on the tensor executors (their norm kernel with the weight and bias): composed, they
                // were five passes over the rows each, twice a block.
                // Whole-image products on the managed executor (its packed GEMM and full attention); the other executors'
                // wide routes are the diffusion transformers' and were not measured for the tower.
                Graph = new NetworkGraph(Weights, executor, "qwen-vl vision tower")
                {
                    RowNormRegions = true,
                    WideTokenProducts = runs is ManagedGraphExecutor,
                };
                // GGML: no cached programs. A GGML program keeps its compute memory while cached, and replays measured no faster
                // than compiling per image (ggml_cpu and ggml_metal, M5 Pro); the per-op tower freed its graph after each image
                // too. The tensor executors' programs hold no memory between runs: two kept spare a compile (2-6 ms an image on
                // direct CUDA).
                Graph.MaxCachedPlans = Graph.Executor is TensorGraphExecutor ? 2 : 0;
                // The tensor executors' attention and rotary read packed rows; GGML's kernels read the strided q / k / v views
                // of the fused projection where they lie.
                _packsViews = Graph.Executor is TensorGraphExecutor;
                // Each GGML backend's precision (the tensor executors compute their own way; their products and attention keep
                // F32 activations):
                //  - ggml_metal: F16 keys and values in the flash attention (as llama.cpp's mtmd). With the tensor API
                //    TensorSharp's kernels run it (tsg_metal_full_attn.h) and the products, which take the norms before them and
                //    the biases, residuals and GELUs after them along (tsg_metal_step.h). 4096-patch encodes on an M5 Pro:
                //    Qwen3.5-9B's tower 216 ms at 8.8e-3 relative L2 from the F32 tower on ggml_cpu, the 0.8B's 52 ms at 1.5e-2,
                //    where ggml-metal's kernels took 715 ms at 1.3e-2 and 117 ms at 1.6e-2. F32 activations in every block
                //    product had cut the distance 4x and cost more than ggml-metal's attention saved.
                //  - ggml_cuda: F16 operands accumulated in F32 (TensorSharp's tensor-core linear) and TensorSharp's tensor-core
                //    attention, the per-op tower's kernels: ggml-cuda accumulates an F16 weight's GEMM in F16 (cuBLAS 16F), and
                //    has only an F16-accumulating flash attention for 72-wide heads.
                //  - ggml_vulkan: the per-op tower's arithmetic, F32 weights and the attention as F32 products around the softmax.
                //  - ggml_cpu: F32 weights and keys (see above).
                if (_glmOcr) ApplyGlmOcrGraphPolicy(backend, ref _productAccumulation, ref _productOperands, ref _patchOperands);
                else switch (backend)
                {
                    case BackendType.GgmlMetal:
                        Graph.AttentionHalfKv = true;
                        break;
                    case BackendType.GgmlCuda:
                        _productAccumulation = NetworkBuilder.PrecisionF32Value;
                        _productOperands = NetworkBuilder.PrecisionF16Value;
                        Graph.AttentionPrecision = GraphAttentionPrecision.TensorCores;
                        Graph.AttentionHalfKv = false;
                        break;
                    case BackendType.Cuda when miniMaxH3:
                        // MiniMax-H3's products as its per-op tower ran them: F32 activations over the mapped BF16 weights on the
                        // retired direct engines' pedantic F32 GEMM (FloatProducts with WideTokenProducts: CudaMiniMaxH3Ops.TryLinear),
                        // with TensorSharp's tensor-core vision attention. 1.2-1.6e-3 from transformers' F32 tower where the per-op
                        // tower read 1.1-1.7e-3, in 161 / 417 / 984 ms on 1,584 / 4,096 / 9,408 patches where it took 215 / 526 /
                        // 3,294 (A40). The Qwen towers' F16 operands read 2.9e-3 to 1.5e-2; F32 copies held 1.4 GB more of host and
                        // device memory for the same rows; the F32 vision attention (ExactF32) read 5e-5 in 216 / 613 / 2,021 ms.
                        Graph.AttentionPrecision = GraphAttentionPrecision.TensorCores;
                        Graph.AttentionHalfKv = false;
                        Graph.FloatProducts = true;
                        Graph.WideTokenProducts = true;
                        break;
                    case BackendType.Cuda:
                        // TensorSharp's tensor-core vision attention (TryVisionAttention), as the per-op tower ran it.
                        Graph.AttentionPrecision = GraphAttentionPrecision.TensorCores;
                        _productAccumulation = NetworkBuilder.PrecisionF32Value;
                        _productOperands = NetworkBuilder.PrecisionF16Value;
                        _patchOperands = NetworkBuilder.PrecisionF16Value;
                        Graph.AttentionHalfKv = false;
                        break;
                    case BackendType.GgmlVulkan:
                        Graph.AttentionByProducts = true;
                        Graph.AttentionHalfKv = false;
                        break;
                    default:
                        Graph.AttentionHalfKv = false;
                        break;
                }
                // MiniMax-H3's patch product with F32 operands on ggml_cuda (TensorSharp's exact F32 product; ggml-cuda multiplies
                // F32 weights at TF32), ggml_metal (its F32 matrix kernels; its matrix-matrix kernel rounds F32 to F16) and MLX
                // (M5's GEMM truncates F32 operands to TF32): a 576 x 704 photograph read 1.5e-2, 1.1e-2 and 1.1e-2 from
                // transformers' F32 tower with them rounded (the per-op tower 3.0e-2, 1.2e-2 and 1.1e-2), 3.9e-3, 6.6e-3 and
                // 5.9e-3 without, in the same time.
                if (miniMaxH3 && backend is BackendType.GgmlCuda or BackendType.GgmlMetal or BackendType.Mlx)
                    _patchOperands = NetworkBuilder.PrecisionF32Value;
                // The attention holds every score of its query rows at once on ggml_vulkan (as products) and on a tensor executor
                // without a kernel that streams the keys; GGML's flash attention, MLX's fused one, the managed executor's (packed
                // GEMMs over 64-query slabs) and direct CUDA's vision attention (where it has one for the head width) do not.
                _materializesAttention = Graph.AttentionByProducts || (Graph.Executor is TensorGraphExecutor
                    && Graph.Executor is not (MlxGraphExecutor or ManagedGraphExecutor)
                    && !(Graph.Executor is TensorSharp.Cuda.CudaGraphExecutor && TensorSharp.Cuda.CudaFusedOps.HasVisionAttention(allocator, HeadDim)));
            }
            catch
            {
                Graph?.Dispose();
                Weights?.Dispose();
                throw;
            }
            finally
            {
                if (ownsFile) gguf?.Dispose();
            }
            Console.WriteLine($"Qwen-VL vision tower{(miniMaxH3 ? " (MiniMax-H3)" : _glmOcr ? $" (GLM-OCR; {_glmOcrPolicy})" : "")}: patch {PatchSize}, width {EmbeddingLength}, ff {FeedForwardLength}, {HeadCount} heads, " +
                $"{BlockCount} blocks, projection {ProjectionDim}, merge {SpatialMergeSize}, grid {GridPerSide}, rope base {RopeTheta}, " +
                $"{_deepStackBlocks.Length} DeepStack mergers, on {Graph.Executor.GetType().Name}");
        }

        /// <summary>The tower's weights (v.* without the position grid, and the mergers mm.*).</summary>
        public NetworkWeights Weights { get; }

        /// <summary>The graph runner.</summary>
        public NetworkGraph Graph { get; }

        public int EmbeddingLength { get; private set; }
        public int FeedForwardLength { get; private set; }
        public int HeadCount { get; private set; }
        public int HeadDim => EmbeddingLength / HeadCount;
        public int BlockCount { get; private set; }
        public int PatchSize { get; private set; }
        public int SpatialMergeSize { get; private set; }
        public int ProjectionDim { get; private set; }
        public float NormEps { get; private set; }
        public float RopeTheta { get; private set; }

        /// <summary>The learned position grid's side (<c>image_size / patch_size</c>).</summary>
        public int GridPerSide { get; private set; }

        /// <summary>
        /// Frames the patch embedding merges into one temporal patch: 2 when the projector ships the second conv slice
        /// (<c>v.patch_embd.weight.1</c>), as every Qwen-VL tower does, else 1. A still image fills both slices with itself; a
        /// video pair fills them with consecutive frames (<see cref="Encode(float[], float[], int, int)"/>).
        /// </summary>
        public int TemporalPatchSize { get; private set; }

        /// <summary>DeepStack mergers in the projector (0 for Qwen 3.5's tower, 3 for Qwen3-VL's).</summary>
        public int DeepStackCount => _deepStackBlocks.Length;

        /// <summary>
        /// When set, the encodes return [tokens, ProjectionDim * (1 + DeepStackCount)]: each row the final merger's values, then
        /// each DeepStack merger's in block order (the layout llama.cpp's qwen3vl_merger projector produces). A model whose layers
        /// take the taps (Qwen3-VL) sets it; off, the encodes return the final merger's rows only.
        /// </summary>
        public bool ConcatenateDeepStack { get; set; }

        /// <summary>
        /// Patches of work per program when the caller can yield between programs (<see cref="SetHostModel"/>'s GPU-lock
        /// yield): an image of more patches runs as ceil(patches / this) programs over consecutive block ranges (at most
        /// <see cref="MaxParts"/>), the activations passing between them in F32, so concurrent requests step between the parts
        /// of a large image. 0 never splits.
        /// </summary>
        public int YieldPatches { get; set; } = 16384;

        /// <summary>Most programs a split image runs as (<see cref="YieldPatches"/>).</summary>
        public const int MaxParts = 4;

        /// <summary>Patches stacked per program when several video pairs encode together (<see cref="EncodeVideoPairs"/>): pairs
        /// of 448 patches run 18 a program, pairs that already fill the device (2,880 patches) one or two. TS_QWEN_VISION_BATCH_PATCHES
        /// sets the default (0: one pair a program).</summary>
        public int VideoBatchPatches { get; set; } = s_videoBatchPatches;

        private static readonly int s_videoBatchPatches =
            int.TryParse(Environment.GetEnvironmentVariable("TS_QWEN_VISION_BATCH_PATCHES"), out int batchPatches) && batchPatches >= 0
                ? batchPatches : 8192;

        // Validation aid: TS_QWEN_VISION_DUMP=<dir> writes each image's (each pair's) projected rows as an int32 element count
        // then the float32 values, the format eng/validation/compare-vision-embeddings.py reads.
        private static readonly string s_projectionDumpDir = Environment.GetEnvironmentVariable("TS_QWEN_VISION_DUMP");
        private static int s_projectionDumpIndex;

        /// <summary>
        /// Query rows per attention piece on the executors whose attention holds every score at once (the managed CPU and
        /// direct CUDA): 0 sizes the pieces to keep each piece's scores under 256 MiB; a positive value forces that size (tests).
        /// GGML (flash attention) and MLX (fused attention) run one piece.
        /// </summary>
        public int AttentionChunkRows { get; set; }

        /// <summary>The last encode's wall time and programs (for the probes).</summary>
        internal double LastEncodeMs { get; private set; }

        internal int LastParts { get; private set; }

        // ================================================================ loading

        private void ReadHyperparameters(GgufFile gguf)
        {
            int imageSize = (int)gguf.GetUint32("clip.vision.image_size", 768);
            PatchSize = (int)gguf.GetUint32("clip.vision.patch_size", 16);
            EmbeddingLength = (int)gguf.GetUint32("clip.vision.embedding_length", 1152);
            FeedForwardLength = (int)gguf.GetUint32("clip.vision.feed_forward_length", 4304);
            HeadCount = (int)gguf.GetUint32("clip.vision.attention.head_count", 16);
            BlockCount = (int)gguf.GetUint32("clip.vision.block_count", 27);
            NormEps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
            ProjectionDim = (int)gguf.GetUint32("clip.vision.projection_dim", 4096);
            SpatialMergeSize = (int)gguf.GetUint32("clip.vision.spatial_merge_size", 2);
            RopeTheta = gguf.GetFloat32("clip.vision.rope.freq_base", 10000f);
            GridPerSide = PatchSize > 0 ? imageSize / PatchSize : 0;
            if (PatchSize < 1 || EmbeddingLength < 1 || HeadCount < 1 || EmbeddingLength % HeadCount != 0 || BlockCount < 1
                || ProjectionDim < 1 || SpatialMergeSize < 1 || GridPerSide < 1)
                throw new NotSupportedException($"qwen-vl vision: patch {PatchSize}, width {EmbeddingLength}, {HeadCount} heads, " +
                    $"{BlockCount} blocks, projection {ProjectionDim}, merge {SpatialMergeSize}, grid {GridPerSide}");
            if (HeadDim % 4 != 0)
                throw new NotSupportedException($"qwen-vl vision: a {HeadDim}-wide head (the 2-D rotary turns quarters of each head)");
        }

        private float[] ReadPositionTable(GgufFile gguf, string name)
        {
            if (!gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.Shape.Length != 2 || (int)info.Shape[0] != EmbeddingLength
                || (long)info.Shape[1] != (long)GridPerSide * GridPerSide)
                throw new NotSupportedException($"qwen-vl vision: the GGUF has no [{EmbeddingLength}, {GridPerSide * GridPerSide}] '{name}'");
            var values = new float[info.NumElements];
            if (info.Type == GgmlTensorType.F32)
                gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
            else
                NativeDequant.DequantizeToFloat32((int)info.Type, gguf.ReadTensorData(info), 0, values, 0, values.LongLength);
            return values;
        }

        // ================================================================ MiniMax-H3's layout

        private const string MiniMaxH3Prefix = "visual.";

        /// <summary>MiniMax-H3's tower's hyperparameters: its GGUF has no metadata, so the widths come from the tensors' shapes and
        /// the rest are Qwen3-VL's (the head count is not stored).</summary>
        private void ReadMiniMaxH3Hyperparameters(GgufFile gguf)
        {
            const string p = MiniMaxH3Prefix;
            GgufTensorInfo Tensor(string name) => gguf.Tensors.TryGetValue(p + name, out GgufTensorInfo info) ? info
                : throw new NotSupportedException($"MiniMax-H3 vision: the text-encoder GGUF has no '{p + name}' (it carries no vision tower)");
            GgufTensorInfo patch = Tensor("patch_embed.proj.weight");   // [P, P, T, 3 C] (ggml extents)
            PatchSize = (int)patch.Shape[0];
            EmbeddingLength = (int)Tensor("blocks.0.norm1.weight").Shape[0];
            FeedForwardLength = (int)Tensor("blocks.0.mlp.linear_fc1.weight").Shape[1];
            HeadCount = 16;
            int blocks = 0;
            while (gguf.Tensors.ContainsKey($"{p}blocks.{blocks}.norm1.weight")) blocks++;
            BlockCount = blocks;
            NormEps = 1e-6f;
            ProjectionDim = (int)Tensor("merger.linear_fc2.weight").Shape[1];
            SpatialMergeSize = 2;
            RopeTheta = 10000f;
            long positions = (long)Tensor("pos_embed.weight").Shape[1];
            GridPerSide = (int)Math.Round(Math.Sqrt(positions));
            if (patch.Shape.Length != 4 || (int)patch.Shape[1] != PatchSize || (int)patch.Shape[2] != 2
                || (long)patch.Shape[3] != 3L * EmbeddingLength || (long)GridPerSide * GridPerSide != positions
                || EmbeddingLength % HeadCount != 0 || HeadDim % 4 != 0 || BlockCount < 1)
                throw new NotSupportedException($"MiniMax-H3 vision: patch [{string.Join(", ", patch.Shape)}], width {EmbeddingLength}, " +
                    $"{BlockCount} blocks, {positions} positions");
        }

        /// <summary>The blocks after which Qwen3-VL taps its DeepStack mergers (not stored: they follow the depth).</summary>
        internal static int[] MiniMaxH3DeepStackBlocks(int blocks) => blocks switch
        {
            27 => new[] { 8, 16, 24 },
            24 => new[] { 5, 11, 17 },
            _ => throw new NotSupportedException($"MiniMax-H3 vision: DeepStack taps are defined for 24 or 27 blocks, not {blocks}"),
        };

        /// <summary>
        /// MiniMax-H3's tensors under the names the program reads (llama.cpp's Qwen3-VL mmproj names): the blocks
        /// (<c>norm1/2</c> -&gt; <c>ln1/2</c>, <c>attn.qkv</c> -&gt; <c>attn_qkv</c>, <c>attn.proj</c> -&gt; <c>attn_out</c>,
        /// <c>mlp.linear_fc1/2</c> -&gt; <c>ffn_up/down</c>), the final merger (<c>merger.norm</c> -&gt; <c>v.post_ln</c>, its
        /// products -&gt; <c>mm.0</c> / <c>mm.2</c>), the DeepStack mergers at their blocks, and the Conv3d patch kernel
        /// ([C_out, C_in, T, P, P]) as its two temporal slices.
        /// </summary>
        private void LoadMiniMaxH3Weights(GgufFile gguf)
        {
            const string p = MiniMaxH3Prefix;
            void Load(string from, string to) => Weights.LoadTensor(gguf, p + from, to);
            for (int l = 0; l < BlockCount; l++)
            {
                string h = $"blocks.{l}.", v = $"v.blk.{l}.";
                foreach (string end in new[] { "weight", "bias" })
                {
                    Load(h + "norm1." + end, v + "ln1." + end);
                    Load(h + "norm2." + end, v + "ln2." + end);
                    Load(h + "attn.qkv." + end, v + "attn_qkv." + end);
                    Load(h + "attn.proj." + end, v + "attn_out." + end);
                    Load(h + "mlp.linear_fc1." + end, v + "ffn_up." + end);
                    Load(h + "mlp.linear_fc2." + end, v + "ffn_down." + end);
                }
            }
            foreach (string end in new[] { "weight", "bias" })
            {
                Load("merger.norm." + end, "v.post_ln." + end);
                Load("merger.linear_fc1." + end, "mm.0." + end);
                Load("merger.linear_fc2." + end, "mm.2." + end);
            }
            int[] taps = MiniMaxH3DeepStackBlocks(BlockCount);
            for (int i = 0; i < taps.Length; i++)
                foreach (string end in new[] { "weight", "bias" })
                {
                    string h = $"deepstack_merger_list.{i}.", v = $"v.deepstack.{taps[i]}.";
                    Load(h + "norm." + end, v + "norm." + end);
                    Load(h + "linear_fc1." + end, v + "fc1." + end);
                    Load(h + "linear_fc2." + end, v + "fc2." + end);
                }
            Load("patch_embed.proj.bias", PatchBias);
            AddPatchSlices(gguf, p + "patch_embed.proj.weight");
        }

        /// <summary>The Conv3d patch kernel <paramref name="name"/> as its two temporal slices: [C_out][C_in][T][P][P] -> slice t's
        /// [C_out][C_in][P][P].</summary>
        private void AddPatchSlices(GgufFile gguf, string name)
        {
            GgufTensorInfo kernel = gguf.Tensors[name];
            if (kernel.NumElements != 2L * 3 * PatchSize * PatchSize * EmbeddingLength)
                throw new NotSupportedException($"qwen-vl vision: '{name}' is [{string.Join(", ", kernel.Shape)}], not a kernel over two frames of {PatchSize} x {PatchSize}");
            var conv = new float[kernel.NumElements];
            if (kernel.Type == GgmlTensorType.F32) gguf.ReadTensorDataToFloat32(kernel, conv, conv.LongLength);
            else NativeDequant.DequantizeToFloat32((int)kernel.Type, gguf.ReadTensorData(kernel), 0, conv, 0, conv.LongLength);
            int pp = PatchSize * PatchSize, planes = 3 * EmbeddingLength;
            var slice0 = new float[(long)planes * pp];
            var slice1 = new float[(long)planes * pp];
            for (long plane = 0; plane < planes; plane++)
            {
                Array.Copy(conv, (plane * 2) * pp, slice0, plane * pp, pp);
                Array.Copy(conv, (plane * 2 + 1) * pp, slice1, plane * pp, pp);
            }
            Weights.AddF32(PatchKernel, slice0, PatchSize, PatchSize, 3, EmbeddingLength);
            Weights.AddF32(PatchKernel1, slice1, PatchSize, PatchSize, 3, EmbeddingLength);
        }

        private int[] ValidateWeights(out bool patchBias)
        {
            Require(PatchKernel, -1);
            foreach (string n in new[] { "v.post_ln.weight", "v.post_ln.bias", "mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias" })
                Require(n, -1);
            string[] block = { "ln1.weight", "ln1.bias", "attn_qkv.weight", "attn_qkv.bias", "attn_out.weight", "attn_out.bias",
                "ln2.weight", "ln2.bias", "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias" };
            for (int l = 0; l < BlockCount; l++)
                foreach (string n in block) Require($"v.blk.{l}.{n}", l);
            long patchValues = 3L * PatchSize * PatchSize;
            if (Weights.Get(PatchKernel).Elements != patchValues * EmbeddingLength)
                throw new NotSupportedException($"qwen-vl vision: {PatchKernel} has {Weights.Get(PatchKernel).Elements} values, not {patchValues} x {EmbeddingLength}");
            if (Weights.Contains(PatchKernel1) && Weights.Get(PatchKernel1).Elements != patchValues * EmbeddingLength)
                throw new NotSupportedException($"qwen-vl vision: {PatchKernel1} does not match {PatchKernel}");
            if (Weights.Get("mm.0.weight").RowWidth != (long)EmbeddingLength * SpatialMergeSize * SpatialMergeSize)
                throw new NotSupportedException($"qwen-vl vision: mm.0 reads {Weights.Get("mm.0.weight").RowWidth} values, not the " +
                    $"{SpatialMergeSize}x{SpatialMergeSize} merge of {EmbeddingLength}");
            if (Weights.Get("mm.2.weight").Rows != ProjectionDim)
                throw new NotSupportedException($"qwen-vl vision: mm.2 has {Weights.Get("mm.2.weight").Rows} rows, projection_dim is {ProjectionDim}");
            patchBias = Weights.Contains(PatchBias);
            TemporalPatchSize = Weights.Contains(PatchKernel1) ? 2 : 1;
            var taps = new List<int>();
            for (int l = 0; l < BlockCount; l++)
            {
                string p = $"v.deepstack.{l}.";
                if (!Weights.Contains(p + "norm.weight")) continue;
                foreach (string n in new[] { "norm.weight", "norm.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias" })
                    Require(p + n, l);
                if (Weights.Get(p + "fc2.weight").Rows != ProjectionDim)
                    throw new NotSupportedException($"qwen-vl vision: DeepStack merger {l} projects to {Weights.Get(p + "fc2.weight").Rows}, not {ProjectionDim}");
                taps.Add(l);
            }
            return taps.ToArray();

            void Require(string name, int layer)
            {
                if (!Weights.Contains(name))
                    throw new NotSupportedException(layer < 0
                        ? $"qwen-vl vision: the mmproj lacks '{name}'"
                        : $"qwen-vl vision: block {layer} lacks '{name}'");
            }
        }

        /// <summary>The patch kernels as products: a still image's (both temporal slices summed, as a still image fills both
        /// with itself) and, on a video-capable tower, a frame pair's (the slices side by side, each output channel's row
        /// [slice 0 | slice 1], against im2col rows [frame 0 | frame 1]).</summary>
        private void AddPatchKernels()
        {
            int values = 3 * PatchSize * PatchSize, c = EmbeddingLength;
            float[] w0 = Weights.ReadF32(PatchKernel);
            if (TemporalPatchSize == 1)
            {
                Weights.AddF32(StillKernel, w0, values, c);
                return;
            }
            float[] w1 = Weights.ReadF32(PatchKernel1);
            var still = new float[w0.Length];
            var pair = new float[2L * w0.Length];
            for (int o = 0; o < c; o++)
            {
                long src = (long)o * values, dst = 2L * o * values;
                for (int i = 0; i < values; i++) still[src + i] = w0[src + i] + w1[src + i];
                Array.Copy(w0, src, pair, dst, values);
                Array.Copy(w1, src, pair, dst + values, values);
            }
            Weights.AddF32(StillKernel, still, values, c);
            Weights.AddF32(PairKernel, pair, 2L * values, c);
        }

        // ================================================================ the host model

        /// <summary>
        /// The language model beside the tower: the tower yields its GPU lock between programs, and drops its device copies
        /// after a request's media where that model serves routed experts from the host (its tiers page experts through the
        /// memory the copies would hold) or where it is Qwen 3.8 Flash Next with DFlash taps on a single CUDA device of at most
        /// 24 GiB (the copies would leave too little for its prompt steps after mixed-length requests).
        /// </summary>
        public void SetHostModel(ModelBase model)
        {
            _hostModel = model;
            _coldCudaTowerOwner = model is Qwen4ExpRuntimeModel { DFlashSettings.MixerInputTaps: true } qwen4
                && qwen4.Mesh.IsSingleDevice && Weights.Allocator is TensorSharp.GGML.GgmlAllocator { Context.BackendType: TensorSharp.GGML.GgmlBackendType.Cuda }
                && TensorSharp.GGML.GgmlBasicOps.TryGetDeviceMemoryInfo(out _, out long total)
                && total is > 0 and <= (24L << 30) ? qwen4 : null;
        }

        /// <summary>Tests: stands in for the host model's GPU-lock yield between (and after) an image's programs.</summary>
        internal Action YieldForTests { get; set; }

        /// <summary>Tests: stands in for the host model's <see cref="ModelBase.ServesExpertsFromHost"/>.</summary>
        internal bool? ServesExpertsFromHostForTests { get; set; }

        private bool HostModelServesExpertsFromHost => ServesExpertsFromHostForTests ?? _hostModel?.ServesExpertsFromHost ?? false;

        private bool ReleasesIdleDeviceCopies => HostModelServesExpertsFromHost || _coldCudaTowerOwner != null;

        /// <summary>
        /// Drops the device copies the backend keeps of the tower's weights (bound by their host address: the GGML backends),
        /// and any compiled program's compute memory; the next encode binds them again. Returns how many weights it released.
        /// The weights' host bytes stay.
        /// </summary>
        public int ReleaseDeviceCopies()
        {
            if (_disposed) return 0;
            Graph.ClearCache();
            return Weights.ReleaseHostBoundCopies();
        }

        // Preparations can interleave when an encode yields the GPU lock. Keep the copies until the last one finishes.
        internal void BeginMediaPreparation()
        {
            lock (_residencyLock)
                _mediaPreparations++;
        }

        /// <summary>Before an encode that is not cached: beside Flash Next on a small CUDA device, the language model's idle graph
        /// memory is handed back first (once per request's media).</summary>
        internal void MakeRoomForUncachedMedia()
        {
            Qwen4ExpRuntimeModel owner = _coldCudaTowerOwner;
            if (owner == null) return;
            lock (owner.GpuComputeLock)
            lock (_residencyLock)
            {
                if (_madeRoomForMedia) return;
                owner.ReclaimCudaGraphMemoryForVision();
                _madeRoomForMedia = true;
            }
        }

        internal void EndMediaPreparation()
        {
            lock (_residencyLock)
            {
                if (--_mediaPreparations != 0) return;
                _madeRoomForMedia = false;
                if (ReleasesIdleDeviceCopies)
                    ReleaseDeviceCopies();
            }
        }

        /// <summary>
        /// Encode one small blank frame (a frame pair on a video-capable tower) so the first real request does not pay the
        /// tower's one-time device setup (the weights' upload, the backend's kernels). GGML GPU backends, direct CUDA and MLX
        /// only; towers that release their idle device copies skip it (the copies would outlive it).
        /// </summary>
        public void WarmUp()
        {
            if (ReleasesIdleDeviceCopies || Weights.Backend is BackendType.Cpu or BackendType.GgmlCpu
                || Environment.GetEnvironmentVariable("TS_QWEN_VISION_WARMUP") == "0")
                return;
            int side = 4 * PatchSize * SpatialMergeSize;
            var frame = new float[3 * side * side];
            using Tensor warm = TemporalPatchSize == 2 ? Encode(frame, frame, side, side) : Encode(frame, side, side);
        }

        // ================================================================ encoding

        /// <summary>
        /// Encode an image: channel-first [3, <paramref name="resizedH"/>, <paramref name="resizedW"/>] normalized pixels (sides
        /// multiples of patch * merge) into [tokens, ProjectionDim] rows (with the DeepStack mergers' beside them where
        /// <see cref="ConcatenateDeepStack"/>), in raster order over the merged blocks, on the tower's allocator (the caller owns
        /// them).
        /// </summary>
        public Tensor Encode(float[] pixelValues, int resizedH, int resizedW)
        {
            ArgumentNullException.ThrowIfNull(pixelValues);
            return EncodeImages(new[] { pixelValues }, null, resizedH, resizedW, ConcatenateDeepStack && DeepStackCount > 0, separateTaps: false)[0];
        }

        /// <summary>
        /// Encode one temporal patch of a video: two consecutive sampled frames, both channel-first at the same resized size,
        /// merged by the patch embedding's two temporal conv slices as the Qwen-VL processor stacks them (the first frame meets
        /// <c>v.patch_embd.weight</c>, the second <c>v.patch_embd.weight.1</c>). Everything after the patch embedding is the
        /// still-image path: the tower attends within one temporal patch. Returns as many rows as one still frame.
        /// </summary>
        public Tensor Encode(float[] firstFrame, float[] secondFrame, int resizedH, int resizedW)
        {
            ArgumentNullException.ThrowIfNull(firstFrame);
            ArgumentNullException.ThrowIfNull(secondFrame);
            RequirePairs();
            if (firstFrame.Length != secondFrame.Length)
                throw new ArgumentException("Both frames of a temporal patch must have the same resized size.");
            return EncodeImages(new[] { firstFrame }, new[] { secondFrame }, resizedH, resizedW,
                ConcatenateDeepStack && DeepStackCount > 0, separateTaps: false)[0];
        }

        /// <summary>
        /// Encode the temporal patches of one clip: pair i is (<paramref name="firstFrames"/>[i], <paramref name="secondFrames"/>[i]),
        /// every frame channel-first at the same resized size. Returns one tensor per pair, each what
        /// <see cref="Encode(float[], float[], int, int)"/> returns for it; several pairs run as one program
        /// (<see cref="VideoBatchPatches"/>), their attention kept within each pair.
        /// </summary>
        public Tensor[] EncodeVideoPairs(IReadOnlyList<float[]> firstFrames, IReadOnlyList<float[]> secondFrames, int resizedH, int resizedW)
        {
            ArgumentNullException.ThrowIfNull(firstFrames);
            ArgumentNullException.ThrowIfNull(secondFrames);
            if (firstFrames.Count != secondFrames.Count)
                throw new ArgumentException("Every temporal patch needs a first and a second frame.");
            RequirePairs();
            int count = firstFrames.Count;
            var results = new Tensor[count];
            try
            {
                int patches = checked((resizedH / PatchSize) * (resizedW / PatchSize));
                int perCall = patches > 0 ? Math.Max(1, VideoBatchPatches / patches) : 1;
                bool taps = ConcatenateDeepStack && DeepStackCount > 0;
                for (int i = 0; i < count; i += perCall)
                {
                    int take = Math.Min(perCall, count - i);
                    var first = new float[take][];
                    var second = new float[take][];
                    for (int k = 0; k < take; k++)
                    {
                        first[k] = firstFrames[i + k] ?? throw new ArgumentNullException(nameof(firstFrames));
                        second[k] = secondFrames[i + k] ?? throw new ArgumentNullException(nameof(secondFrames));
                    }
                    Tensor[] encoded = EncodeImages(first, second, resizedH, resizedW, taps, separateTaps: false);
                    Array.Copy(encoded, 0, results, i, take);
                }
                return results;
            }
            catch
            {
                foreach (Tensor t in results) t?.Dispose();
                throw;
            }
        }

        /// <summary>The Qwen-Image-2.1 conditioner's form: [main, tap 0, tap 1, ...], each [tokens, ProjectionDim] (the
        /// projector's DeepStack mergers feed the text encoder's first blocks).</summary>
        internal Tensor[] EncodeWithDeepStack(float[] pixels, int height, int width) => EncodeWithDeepStack(pixels, null, height, width);

        /// <summary><see cref="EncodeWithDeepStack(float[], int, int)"/> of one temporal patch: <paramref name="secondFrame"/> the
        /// patch's second frame (MiniMax-H3's video blocks), or null for a still image.</summary>
        internal Tensor[] EncodeWithDeepStack(float[] pixels, float[] secondFrame, int height, int width)
        {
            ArgumentNullException.ThrowIfNull(pixels);
            if (secondFrame != null)
            {
                RequirePairs();
                if (secondFrame.Length != pixels.Length)
                    throw new ArgumentException("Both frames of a temporal patch must have the same resized size.");
            }
            return EncodeImages(new[] { pixels }, secondFrame == null ? null : new[] { secondFrame }, height, width,
                withTaps: DeepStackCount > 0, separateTaps: true);
        }

        private void RequirePairs()
        {
            if (TemporalPatchSize != 2)
                throw new NotSupportedException(
                    "This vision projector has no second temporal patch slice (v.patch_embd.weight.1), " +
                    "so it cannot merge a pair of video frames.");
        }

        /// <summary>
        /// Encode same-sized images (or frame pairs, <paramref name="second"/> non-null) as one program, or several over block
        /// ranges for one large image. Returns one tensor per image; with <paramref name="separateTaps"/> (one image), the main
        /// rows then each DeepStack merger's.
        /// </summary>
        private Tensor[] EncodeImages(float[][] first, float[][] second, int resizedH, int resizedW, bool withTaps, bool separateTaps)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int factor = checked(PatchSize * SpatialMergeSize);
            if (resizedH <= 0 || resizedW <= 0 || resizedH % factor != 0 || resizedW % factor != 0)
                throw new ArgumentException($"Vision dimensions must be positive multiples of {factor}.");
            long expected = checked(3L * resizedH * resizedW);
            for (int i = 0; i < first.Length; i++)
                if (first[i].LongLength != expected || (second != null && second[i]?.LongLength != expected))
                    throw new ArgumentException("Each frame must contain exactly 3 * height * width channel-first values.");

            long start = Stopwatch.GetTimestamp();
            int gw = resizedW / PatchSize, gh = resizedH / PatchSize;
            Geometry geo = GeometryOf(gw, gh);
            int images = first.Length, n = geo.Patches;
            int values = 3 * PatchSize * PatchSize * (second != null ? 2 : 1);
            Action betweenParts = YieldForTests ?? (_hostModel != null ? _hostModel.YieldGpuComputeLock : null);
            int parts = images == 1 ? PartsFor(n, betweenParts != null) : 1;
            int width = ProjectionDim * (withTaps && !separateTaps ? 1 + DeepStackCount : 1);
            int outputs = withTaps && separateTaps ? 1 + DeepStackCount : 1;
            Tensor[] rows;
            long patchTicks;
            lock (_sync)
            {
                float[] patches = Patchify(first, second, resizedW, resizedH, geo);
                patchTicks = Stopwatch.GetTimestamp() - start;
                using Tensor patchTensor = PatchTensor(patches, values, (long)images * n);
                NetValue PatchInput(NetworkBuilder b, long count)
                    => patchTensor != null ? b.Input(patchTensor, values, count) : b.Input(patches, values, count);
                if (parts == 1)
                {
                    rows = Graph.RunToTensors(b => EmitOutputs(b, EmitTower(b, PatchInput(b, (long)images * n), geo, images,
                        second != null, 0, BlockCount, stem: true, head: true, withTaps, separateTaps)));
                }
                else
                {
                    // A large image's blocks in ranges: the activations (and the DeepStack rows so far) pass between the programs.
                    float[] x = null;
                    var tapRows = new List<float[]>();
                    rows = null;
                    for (int part = 0; part < parts; part++)
                    {
                        int firstBlock = part * BlockCount / parts, lastBlock = (part + 1) * BlockCount / parts;
                        if (part > 0)
                        {
                            // (Only the first part reads the shared staging rows; the DeepStack rows so far are copies.)
                            x = SplitEncode.Pause(_sync, betweenParts, Graph, x);
                            ObjectDisposedException.ThrowIf(_disposed, this);
                        }
                        float[] input = x;
                        bool last = lastBlock == BlockCount;
                        if (last)
                        {
                            var priorTaps = tapRows.ToArray();
                            rows = Graph.RunToTensors(b => EmitOutputs(b, EmitTower(b, b.Input(input, EmbeddingLength, n), geo, 1, second != null,
                                firstBlock, lastBlock, stem: false, head: true, withTaps, separateTaps, priorTaps)));
                        }
                        else
                        {
                            float[][] run = Graph.Run(b => EmitOutputs(b, EmitTower(b, part == 0 ? PatchInput(b, n) : b.Input(input, EmbeddingLength, n),
                                geo, 1, second != null, firstBlock, lastBlock, stem: part == 0, head: false, withTaps, separateTaps)));
                            x = run[0];
                            for (int t = 1; t < run.Length; t++) tapRows.Add((float[])run[t].Clone());
                        }
                    }
                }
            }
            betweenParts?.Invoke();
            LastParts = parts;
            LastEncodeMs = (Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency;
            Console.WriteLine($"  Vision encode: {LastEncodeMs:F0} ms total (patchify {patchTicks * 1000.0 / Stopwatch.Frequency:F0} ms, " +
                $"{parts} program{(parts == 1 ? "" : "s")} on {Graph.Executor.GetType().Name}), " +
                $"{(images > 1 ? $"{images} {(second != null ? "pairs" : "images")} of " : "")}{gw}x{gh} patches ({n}) -> {geo.Tokens} tokens");
            Tensor[] shaped = Shape(rows, images, geo.Tokens, width, outputs);
            if (!string.IsNullOrEmpty(s_projectionDumpDir))
            {
                if (outputs == 1) foreach (Tensor t in shaped) DumpProjection(t);
                else DumpProjection(shaped);
            }
            return shaped;
        }

        private static void DumpProjection(Tensor projected)
        {
            int count = checked((int)projected.ElementCount());
            WriteProjectionDump(projected.GetElementsAsFloat(count));
        }

        /// <summary>Separate outputs (the main rows, then each DeepStack merger's, each [tokens, width]) dumped as the
        /// concatenated layout's rows: each token's main row, then its DeepStack rows.</summary>
        private static void DumpProjection(Tensor[] parts)
        {
            int tokens = checked((int)parts[0].Sizes[0]), width = checked((int)parts[0].Sizes[1]);
            var values = new float[(long)tokens * width * parts.Length];
            for (int p = 0; p < parts.Length; p++)
            {
                float[] part = parts[p].GetElementsAsFloat(tokens * width);
                for (int t = 0; t < tokens; t++)
                    Array.Copy(part, (long)t * width, values, ((long)t * parts.Length + p) * width, width);
            }
            WriteProjectionDump(values);
        }

        private static void WriteProjectionDump(float[] values)
        {
            int count = values.Length;
            Directory.CreateDirectory(s_projectionDumpDir);
            string path = Path.Combine(s_projectionDumpDir, $"vision-{Interlocked.Increment(ref s_projectionDumpIndex):D3}.f32");
            using var stream = File.Create(path);
            stream.Write(BitConverter.GetBytes(count));
            stream.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
        }

        /// <summary>The run's outputs as the callers take them: per image [tokens, width] (the stacked images' rows split), or
        /// the separate main and DeepStack outputs of one image, each [tokens, ProjectionDim].</summary>
        private Tensor[] Shape(Tensor[] rows, int images, int tokens, int width, int outputs)
        {
            try
            {
                if (outputs > 1)
                {
                    var separate = new Tensor[outputs];
                    for (int i = 0; i < outputs; i++)
                    {
                        separate[i] = rows[i].View(tokens, ProjectionDim);
                        rows[i].Dispose();
                        rows[i] = null;
                    }
                    return separate;
                }
                if (images == 1)
                {
                    Tensor one = rows[0].View(tokens, width);
                    rows[0].Dispose();
                    rows[0] = null;
                    return new[] { one };
                }
                var results = new Tensor[images];
                using Tensor all = rows[0].View((long)images * tokens, width);
                try
                {
                    for (int k = 0; k < images; k++)
                    {
                        using Tensor part = all.Narrow(0, (long)k * tokens, tokens);
                        results[k] = Ops.NewContiguous(part);
                    }
                }
                catch
                {
                    foreach (Tensor t in results) t?.Dispose();
                    throw;
                }
                return results;
            }
            finally
            {
                foreach (Tensor t in rows) t?.Dispose();
            }
        }

        /// <summary>Programs an image of <paramref name="patches"/> patches runs as (<see cref="YieldPatches"/>).</summary>
        internal int PartsFor(int patches, bool canYield)
            => !canYield || YieldPatches <= 0 || patches <= YieldPatches
                ? 1
                : Math.Min(Math.Min(MaxParts, BlockCount), (patches + YieldPatches - 1) / YieldPatches);

        /// <summary>The im2col rows of the images (or frame pairs), image-major, each image's rows in block order:
        /// [values, images * patches] with values = 3 P P (a pair: [frame 0 | frame 1]).</summary>
        private unsafe float[] Patchify(float[][] first, float[][] second, int width, int height, Geometry geo)
        {
            int p = PatchSize, n = geo.Patches, frames = second != null ? 2 : 1;
            int patchValues = 3 * p * p, rowValues = frames * patchValues;
            // One staging array kept across images (encodes are serialized): a fresh 12-25 MB array an image cost page faults
            // in the copy here and again in the backend's upload. Programs read it only during the run.
            int total = checked(first.Length * n * rowValues);
            if (_patchStaging == null || _patchStaging.Length != total)
            {
                _stagingPin?.Dispose();
                _stagingPin = null;
                _patchStaging = GC.AllocateUninitializedArray<float>(total, pinned: true);
                // Page-locked where the allocator's device copies need it for the link's speed (direct CUDA): the patch rows of
                // a 4096-patch image went up at 1.9 GB/s pageable, 6.7 ms of an A40 encode before its first kernel.
                if (Graph.Executor is TensorGraphExecutor && Weights.Allocator is IHostRangePinner pinner)
                {
                    try
                    {
                        _stagingPin = pinner.PinHostRanges(new[] { (StagingAddress(_patchStaging), (long)total * sizeof(float)) }, 0,
                            System.Threading.CancellationToken.None);
                    }
                    catch (Exception e) when (e is not OutOfMemoryException)
                    {
                        _stagingPin = null;   // left pageable
                    }
                }
            }
            float[] rows = _patchStaging;
            int[] order = geo.Order;
            int gw = geo.GridW;
            for (int image = 0; image < first.Length; image++)
            {
                float[] f0 = first[image], f1 = second?[image];
                long imageBase = (long)image * n * rowValues;
                Parallel.For(0, geo.GridH, brow =>
                {
                    for (int col = 0; col < gw; col++)
                    {
                        int dest = brow * gw + col;
                        int raster = order[dest];
                        int py = raster / gw, px = raster - py * gw;
                        long outRow = imageBase + (long)dest * rowValues;
                        for (int f = 0; f < frames; f++)
                        {
                            float[] src = f == 0 ? f0 : f1;
                            long frameRow = outRow + (long)f * patchValues;
                            for (int c = 0; c < 3; c++)
                            {
                                long channel = (long)c * height * width;
                                for (int ky = 0; ky < p; ky++)
                                    Array.Copy(src, channel + (long)(py * p + ky) * width + px * p, rows, frameRow + (long)c * p * p + ky * p, p);
                            }
                        }
                    }
                });
            }
            return rows;
        }

        private static unsafe IntPtr StagingAddress(float[] pinnedArray)
        {
            fixed (float* p = pinnedArray) return (IntPtr)p;   // a pinned-heap array never moves
        }

        /// <summary>
        /// The patch rows as the program's input. GGML binds the host array where it lies. The tensor executors take a device
        /// tensor uploaded here straight from the staging array: their host input path copies a large input into a fresh array
        /// and uploads that pageable on first use. The caller disposes what this returns (null on GGML) after the run.
        /// </summary>
        private Tensor PatchTensor(float[] patches, int values, long rows)
        {
            if (Graph.Executor is not TensorGraphExecutor) return null;
            var t = new Tensor(Weights.Allocator, DType.Float32, rows, values);
            try
            {
                if (t.Storage is TensorSharp.Cuda.CudaStorage cuda)
                    cuda.CopyToDevice(t.StorageOffset, StagingAddress(patches), rows * values * sizeof(float));
                else
                    t.SetElementsAsFloat(patches);
                return t;
            }
            catch
            {
                t.Dispose();
                throw;
            }
        }

        // ================================================================ geometry

        /// <summary>Everything that depends only on the patch grid, host-side: the block order, the resampled position rows in
        /// that order, and the rotary's (row, column) positions.</summary>
        internal sealed class Geometry
        {
            public int GridW, GridH, Patches, Tokens;

            /// <summary>Block-order row i holds raster patch Order[i] (2 x 2 blocks in raster order, (mh, mw) inside each).</summary>
            public int[] Order;

            /// <summary>The network weight [EmbeddingLength, Patches] holding the position rows in block order: kept beside the
            /// tower's weights (on the device where the backend keeps them) while the geometry is cached, so an image of a
            /// size seen before uploads none.</summary>
            public string PositionWeight;

            /// <summary>Row and column of each block-order row.</summary>
            public int[] Rows, Columns;

            private readonly Dictionary<int, int[]> _rotary = new();

            /// <summary>The rotary's axis-major position table for <paramref name="images"/> stacked copies of the grid:
            /// [rows..., columns..., rows..., columns...] (ggml's VISION layout).</summary>
            public int[] RotaryTable(int images)
            {
                lock (_rotary)
                {
                    if (_rotary.TryGetValue(images, out int[] table)) return table;
                    int n = Patches, total = n * images;
                    table = new int[4 * total];
                    for (int k = 0; k < images; k++)
                    {
                        Rows.CopyTo(table, k * n);
                        Columns.CopyTo(table, total + k * n);
                        Rows.CopyTo(table, 2 * total + k * n);
                        Columns.CopyTo(table, 3 * total + k * n);
                    }
                    _rotary[images] = table;
                    return table;
                }
            }
        }

        internal Geometry GeometryOf(int gw, int gh)
        {
            long key = ((long)gh << 32) | (uint)gw;
            lock (_geometries)
            {
                if (_geometries.TryGetValue(key, out Geometry cached))
                {
                    _geometryOrder.Remove(key);
                    _geometryOrder.AddFirst(key);
                    return cached;
                }
            }
            Geometry g = MakeGeometry(gw, gh);
            lock (_geometries)
            {
                if (_geometries.TryAdd(key, g))
                {
                    _geometryOrder.AddFirst(key);
                    while (_geometryOrder.Count > MaxCachedGeometries)
                    {
                        if (_geometries.Remove(_geometryOrder.Last.Value, out Geometry old) && old.PositionWeight != null) Weights.Remove(old.PositionWeight);
                        _geometryOrder.RemoveLast();
                    }
                }
                else if (g.PositionWeight != null)
                {
                    Weights.Remove(g.PositionWeight);   // another caller made this geometry first
                }
                return _geometries[key];
            }
        }

        private Geometry MakeGeometry(int gw, int gh)
        {
            int merge = SpatialMergeSize;
            if (gw % merge != 0 || gh % merge != 0)
                throw new ArgumentException($"a {gw}x{gh} patch grid does not split into {merge}x{merge} blocks");
            int n = gw * gh;
            var order = new int[n];
            var rows = new int[n];
            var columns = new int[n];
            int idx = 0;
            for (int bh = 0; bh < gh; bh += merge)
                for (int bw = 0; bw < gw; bw += merge)
                    for (int mh = 0; mh < merge; mh++)
                        for (int mw = 0; mw < merge; mw++)
                        {
                            order[idx] = (bh + mh) * gw + bw + mw;
                            rows[idx] = bh + mh;
                            columns[idx] = bw + mw;
                            idx++;
                        }
            return new Geometry
            {
                GridW = gw,
                GridH = gh,
                Patches = n,
                Tokens = n / (merge * merge),
                Order = order,
                Rows = rows,
                Columns = columns,
                PositionWeight = _positionTable == null ? null : AddPositionWeight(gw, gh, order),
            };
        }

        private int _positionWeights;

        private string AddPositionWeight(int gw, int gh, int[] order)
        {
            string name = $"v.position_rows.{gw}x{gh}.{System.Threading.Interlocked.Increment(ref _positionWeights)}";
            Weights.AddF32(name, ResamplePositions(gw, gh, order), EmbeddingLength, (long)gw * gh);
            return name;
        }

        /// <summary>The learned position grid resampled to a <paramref name="gw"/> x <paramref name="gh"/> grid by bilinear
        /// interpolation (align-corners: grid cell h maps to h (side - 1) / (gh - 1)), in block order.</summary>
        private float[] ResamplePositions(int gw, int gh, int[] order)
        {
            int c = EmbeddingLength, side = GridPerSide, n = gw * gh;
            float stepH = gh > 1 ? (float)(side - 1) / (gh - 1) : 0f;
            float stepW = gw > 1 ? (float)(side - 1) / (gw - 1) : 0f;
            var dst = GC.AllocateUninitializedArray<float>(checked(n * c));
            float[] table = _positionTable;
            Parallel.For(0, n, i =>
            {
                int raster = order[i];
                int h = raster / gw, w = raster - h * gw;
                float y = h * stepH, x = w * stepW;
                int fy = (int)y, fx = (int)x;
                int cy = Math.Min(fy + 1, side - 1), cx = Math.Min(fx + 1, side - 1);
                float dy = y - fy, dx = x - fx;
                float w00 = (1 - dy) * (1 - dx), w01 = (1 - dy) * dx, w10 = dy * (1 - dx), w11 = dy * dx;
                ReadOnlySpan<float> p00 = table.AsSpan((fy * side + fx) * c, c), p01 = table.AsSpan((fy * side + cx) * c, c);
                ReadOnlySpan<float> p10 = table.AsSpan((cy * side + fx) * c, c), p11 = table.AsSpan((cy * side + cx) * c, c);
                Span<float> row = dst.AsSpan((long)i * c is var at ? (int)at : 0, c);
                for (int d = 0; d < c; d++)
                    row[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            });
            return dst;
        }

        // ================================================================ the network

        /// <summary>The outputs of one program: the residual rows (a part before the last), then the DeepStack rows it made;
        /// or the head's rows (with the taps concatenated, or as outputs of their own).</summary>
        private static void EmitOutputs(NetworkBuilder b, List<NetValue> values)
        {
            foreach (NetValue v in values) b.Output(v);
        }

        /// <summary>
        /// Blocks [<paramref name="firstBlock"/>, <paramref name="lastBlock"/>) over [width, images * patches] activations in block
        /// order: from the im2col rows when <paramref name="stem"/> (the patch product, its bias and the position rows first),
        /// with post_ln and the final merger after them when <paramref name="head"/>. Returns the values to output: without the
        /// head, the activations then the DeepStack rows of this range; with it, the merged rows ([ProjectionDim, tokens], the
        /// DeepStack rows (<paramref name="priorTaps"/> first) concatenated beside them unless <paramref name="separateTaps"/>,
        /// which outputs each on its own).
        /// </summary>
        internal List<NetValue> EmitTower(NetworkBuilder b, NetValue input, Geometry geo, int images, bool pair, int firstBlock, int lastBlock,
            bool stem, bool head, bool withTaps, bool separateTaps, float[][] priorTaps = null)
        {
            int c = EmbeddingLength, n = geo.Patches, d = HeadDim;
            long rows = (long)images * n;
            NetValue x = input;
            if (stem)
            {
                int values = 3 * PatchSize * PatchSize * (pair ? 2 : 1);
                x = b.MatMul(b.Weight(pair ? PairKernel : StillKernel, values, c), input, _patchOperands == 0 ? 0 : _productAccumulation,
                    _patchOperands);
                if (_hasPatchBias) x = b.Add(x, b.Vector(PatchBias, c));
                if (geo.PositionWeight != null)
                {
                    NetValue positions = b.Weight(geo.PositionWeight);
                    x = images == 1 ? b.Add(x, positions) : b.Reshape(b.Add(b.Reshape(x, c, n, images), b.Reshape(positions, c, n, 1)), c, rows);
                }
            }
            var taps = new List<NetValue>();
            if (priorTaps != null)
                foreach (float[] t in priorTaps) taps.Add(b.Input(t, ProjectionDim, rows / (SpatialMergeSize * SpatialMergeSize)));
            NetValue table = default;
            float scale = 1f / MathF.Sqrt(d);
            for (int l = firstBlock; l < lastBlock; l++)
            {
                string p = $"v.blk.{l}.";
                NetValue h = BlockNorm(b, x, p + "ln1");
                NetValue qkv = Linear(b, h, p + "attn_qkv.weight", p + "attn_qkv.bias");                       // [3c, rows]
                if (!table.Valid) table = b.InputI32(geo.RotaryTable(images));
                // q and k rotate from the projection's strided views (every executor's rotary packs what it turns); v is read
                // as it lies on GGML, packed for the tensor executors' attention. GLM-OCR norms each head of q and k first.
                NetValue q = b.Rope2D(HeadNorm(b, Head(b, qkv, 0, rows, pack: false), p + "attn_q_norm.weight"), table, RopeTheta);
                NetValue k = b.Rope2D(HeadNorm(b, Head(b, qkv, 1, rows, pack: false), p + "attn_k_norm.weight"), table, RopeTheta);
                NetValue v = Head(b, qkv, 2, rows, pack: _packsViews);
                NetValue attended = Attend(b, q, k, v, images, n, scale);                                  // [c, rows]
                x = b.Add(x, Linear(b, attended, p + "attn_out.weight", p + "attn_out.bias"));
                h = BlockNorm(b, x, p + "ln2");
                x = b.Add(x, _glmOcr ? GlmOcrFeedForward(b, h, p) : GeluFeedForward(b, h, p));
                // MiniMax-H3's tower block by block on MLX (the other executors ignore it): built ahead, its blocks' temporaries
                // held 0.4-1.5 GB more at the same speed (1,584 to 9,408 patches, M5 Pro).
                if (_waitsPerBlock) b.Boundary(x, wait: true);
                if (withTaps && Array.IndexOf(_deepStackBlocks, l) >= 0)
                    taps.Add(Merger(b, MergeBlocks(b, x, rows), $"v.deepstack.{l}.norm.weight", $"v.deepstack.{l}.norm.bias",
                        $"v.deepstack.{l}.fc1.weight", $"v.deepstack.{l}.fc1.bias", $"v.deepstack.{l}.fc2.weight", $"v.deepstack.{l}.fc2.bias"));
            }
            var result = new List<NetValue>();
            if (!head)
            {
                result.Add(x);
                result.AddRange(taps.GetRange(priorTaps?.Length ?? 0, taps.Count - (priorTaps?.Length ?? 0)));
                return result;
            }
            x = BlockNorm(b, x, "v.post_ln");
            NetValue main = _glmOcr ? GlmOcrMerger(b, MergeBlocks(b, x, rows))
                : Merger(b, MergeBlocks(b, x, rows), null, null, "mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias");
            if (!withTaps || taps.Count == 0)
            {
                result.Add(main);
                return result;
            }
            if (taps.Count != DeepStackCount)
                throw new InvalidOperationException($"the tower produced {taps.Count} DeepStack rows; its projector has {DeepStackCount}");
            if (separateTaps)
            {
                result.Add(main);
                result.AddRange(taps);
                return result;
            }
            NetValue all = main;
            foreach (NetValue t in taps) all = b.Concat(all, t, 0);
            result.Add(all);
            return result;
        }

        /// <summary>A block's norm (<paramref name="prefix"/>.weight / .bias): LayerNorm with its bias, RMS norm (no bias) on
        /// GLM-OCR.</summary>
        private NetValue BlockNorm(NetworkBuilder b, NetValue x, string prefix)
            => _glmOcr ? b.RmsNorm(x, prefix + ".weight", NormEps) : b.LayerNorm(x, prefix + ".weight", prefix + ".bias", NormEps);

        /// <summary>q or k as [d, heads, rows]: GLM-OCR's per-head RMS norm (one [d] weight shared by every head), before the
        /// rotary; as it is elsewhere.</summary>
        private NetValue HeadNorm(NetworkBuilder b, NetValue x, string weight)
            => _glmOcr ? b.RmsNorm(x, weight, NormEps) : x;

        /// <summary>The Qwen-VL blocks' MLP: up, GELU (tanh form; erf on the Qwen-Image companion), down.</summary>
        private NetValue GeluFeedForward(NetworkBuilder b, NetValue h, string p)
        {
            NetValue up = Linear(b, h, p + "ffn_up.weight", p + "ffn_up.bias");
            up = _blockGeluErf ? b.GeluErf(up) : b.Gelu(up);
            return Linear(b, up, p + "ffn_down.weight", p + "ffn_down.bias");
        }

        /// <summary>A biased linear with the backend's precision requests (see the constructor).</summary>
        private NetValue Linear(NetworkBuilder b, NetValue x, string weight, string bias)
        {
            if (_productAccumulation == 0 && _productOperands == 0) return b.Linear(x, weight, bias);
            NetValue w = b.Weight(weight);
            NetValue y = b.Scale(b.MatMul(w, x, _productAccumulation, _productOperands), b.WeightScale(weight));
            return bias == null ? y : b.Add(y, b.Vector(bias, w.Ne1));
        }

        /// <summary>Part <paramref name="index"/> (q 0, k 1, v 2) of the fused projection's rows [3c, rows] as [d, heads, rows]:
        /// a strided view, packed where <paramref name="pack"/>.</summary>
        private NetValue Head(NetworkBuilder b, NetValue qkv, int index, long rows, bool pack)
        {
            int c = EmbeddingLength, d = HeadDim;
            NetValue view = b.View(qkv, new long[] { d, HeadCount, rows }, new long[] { d * 4L, 3L * c * 4 }, (long)index * c * 4);
            return pack ? b.Cont(view) : view;
        }

        /// <summary>Each 2 x 2 block's four consecutive rows side by side: [c, rows] read as [4c, rows / 4].</summary>
        private NetValue MergeBlocks(NetworkBuilder b, NetValue x, long rows)
        {
            int unit = SpatialMergeSize * SpatialMergeSize;
            return b.Reshape(b.Cont(x), (long)EmbeddingLength * unit, rows / unit);
        }

        /// <summary>A patch merger over merged rows [4c, tokens]: LayerNorm at that width where named (the DeepStack mergers; the
        /// final merger's norm, post_ln, comes before the merge), fc1, GELU, fc2.</summary>
        private NetValue Merger(NetworkBuilder b, NetValue merged, string normWeight, string normBias, string fc1, string bias1, string fc2, string bias2)
        {
            NetValue x = normWeight != null ? b.LayerNorm(merged, normWeight, normBias, NormEps) : merged;
            x = Linear(b, x, fc1, bias1);
            x = _mergerGeluErf ? b.GeluErf(x) : b.Gelu(x);
            return Linear(b, x, fc2, bias2);
        }

        /// <summary>Attention of each image's rows over themselves (stacked images never see each other): [c, rows].</summary>
        private NetValue Attend(NetworkBuilder b, NetValue q, NetValue k, NetValue v, int images, int n, float scale)
        {
            if (images == 1) return AttendRows(b, q, k, v, scale);
            var pieces = new List<NetValue>(images);
            for (int i = 0; i < images; i++)
                pieces.Add(AttendRows(b, b.Slice(q, 2, (long)i * n, n), b.Slice(k, 2, (long)i * n, n), b.Slice(v, 2, (long)i * n, n), scale));
            return ConcatAll(b, pieces, 1);
        }

        /// <summary>Rows q over keys k and values v, in pieces of query rows where the executor holds every score at once.</summary>
        private NetValue AttendRows(NetworkBuilder b, NetValue q, NetValue k, NetValue v, float scale)
        {
            int length = (int)q.Ne2;
            int chunk = QueryChunk(length);
            if (chunk >= length) return b.Attention(q, k, v, scale);
            var pieces = new List<NetValue>();
            for (int at = 0; at < length; at += chunk)
                pieces.Add(b.Attention(b.Slice(q, 2, at, Math.Min(chunk, length - at)), k, v, scale));
            return ConcatAll(b, pieces, 1);
        }

        /// <summary>The values joined along <paramref name="axis"/> pairwise (each element is copied log2(count) times).</summary>
        private static NetValue ConcatAll(NetworkBuilder b, List<NetValue> pieces, int axis)
        {
            while (pieces.Count > 1)
            {
                var next = new List<NetValue>((pieces.Count + 1) / 2);
                for (int i = 0; i < pieces.Count; i += 2)
                    next.Add(i + 1 < pieces.Count ? b.Concat(pieces[i], pieces[i + 1], axis) : pieces[i]);
                pieces = next;
            }
            return pieces[0];
        }

        private int QueryChunk(int n)
        {
            if (AttentionChunkRows > 0) return AttentionChunkRows;
            if (!_materializesAttention) return n;
            long perRow = (long)HeadCount * n * sizeof(float);
            long rows = AttentionScoreBudget / perRow / 64 * 64;
            return rows >= n ? n : (int)Math.Max(64, rows);
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            lock (_sync)
            {
                _stagingPin?.Dispose();
                _stagingPin = null;
                _patchStaging = null;
            }
            Graph?.Dispose();
            Weights?.Dispose();
            lock (_geometries)
            {
                _geometries.Clear();
                _geometryOrder.Clear();
            }
        }
    }
}
