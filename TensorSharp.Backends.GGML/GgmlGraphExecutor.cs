// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

using TensorSharp.Graph;

namespace TensorSharp.GGML
{
    /// <summary>
    /// The GGML backends' graph executor plugin: a program becomes one ggml graph (the generic native
    /// builder), weights bind to their cached device copies, states update in place, and a replayable
    /// program keeps its graph and memory. Tensor parallelism runs each rank's program on its own device
    /// (<see cref="IRankedGraphExecutor"/>), the ranks' graphs together, reducing at their all-reduce nodes.
    /// </summary>
    public sealed class GgmlGraphExecutor : IRankedGraphExecutor, IHostStateGraphExecutor, IGraphStageHandoff
    {
        private static readonly Dictionary<GgmlBackendType, GgmlGraphExecutor> s_executors = new();

        // The module initializer only registers factories. Read serving options when the host creates the CUDA
        // executor, after the CLI or server has applied its configuration defaults.
        private bool _residentStateCopy;
        private readonly bool _deltaNetSteps;
        private readonly bool _batchDecodeKvStores;
        private readonly bool _batchDenseDecodeAttention;
        private readonly bool _sharedExpertOverlap;
        private readonly bool _legacySharedExpertOverlap;
        private readonly bool _hcRead;
        private readonly bool _hcPipeline;
        private readonly bool _hcPrefillNorm;
        private readonly bool _captureBatchedDecode;

        /// <inheritdoc cref="IGraphExecutor.BatchedTokenDecode"/>
        public bool BatchedTokenDecode { get; set; }

        /// <inheritdoc cref="IGraphExecutor.Drafting"/>
        /// <remarks>A graph compiled while it is set keeps ggml's own kernels for its steps of several rows
        /// (<see cref="GgmlGraph.MarkDrafting"/>).</remarks>
        public bool Drafting { get; set; }

        [System.Diagnostics.CodeAnalysis.SuppressMessage("Usage", "CA2255", Justification = "Registers the backend when its assembly loads.")]
        [ModuleInitializer]
        internal static void Register()
        {
            GraphExecutors.Register(typeof(GgmlAllocator), allocator => For(((GgmlAllocator)allocator).Context.BackendType));
            // The GGML backends keep device copies of host bytes by address, process-wide and on every rank (one host buffer
            // cache), and share the graph scratch between models: their owners hand them back through DeviceResidency (D02).
            DeviceResidency.RegisterHostCopyInvalidator(typeof(GgmlAllocator), (_, data) => GgmlBasicOps.InvalidateHostBuffer(data));
            DeviceResidency.RegisterHostRangeReleaser(typeof(GgmlAllocator), (_, ranges, keys) =>
            {
                int dropped = GgmlBasicOps.ReleaseHostRanges(ranges, keys);
                GgmlBasicOps.ResetSharedGraphCaches();
                return dropped;
            });
            DeviceResidency.RegisterScratchReleaser(typeof(GgmlAllocator), _ => GgmlBasicOps.ReleaseReuseComputeBuffers());
            // One executor serves every device of the context: a rank's copy goes with that rank active.
            DeviceResidency.RegisterRankInvalidator(typeof(GgmlGraphExecutor), (executor, rank, data) =>
            {
                int previous = GgmlBasicOps.GetActiveRank();
                try
                {
                    GgmlBasicOps.SetActiveRank(rank);
                    executor.Invalidate(data);
                }
                finally { GgmlBasicOps.SetActiveRank(previous); }
            });
        }

        /// <summary>Whether this backend runs a flash attention of queries [<paramref name="headDim"/>, <paramref name="qRows"/>,
        /// <paramref name="heads"/>] F32 over keys and values [<paramref name="headDim"/>, <paramref name="kvRows"/>, heads] of
        /// <paramref name="kvFormat"/> (a <see cref="GraphFormat"/>), with an F16 mask [<paramref name="maskCols"/>,
        /// <paramref name="maskRows"/>] (maskCols 0: none) at accumulation <paramref name="precision"/>: ggml's own
        /// supports_op on such a node, for an emitter that picks its attention form the way a native builder does.</summary>
        public bool SupportsFlashAttention(long headDim, long qRows, long kvRows, long heads, int kvFormat, long maskCols, long maskRows,
            int precision)
            => GgmlNative.TSGgml_FlashAttnSupported(headDim, qRows, kvRows, heads, kvFormat, maskCols, maskRows, precision) != 0;

        public static GgmlGraphExecutor For(GgmlBackendType backend)
        {
            lock (s_executors)
            {
                if (!s_executors.TryGetValue(backend, out GgmlGraphExecutor executor))
                    s_executors[backend] = executor = new GgmlGraphExecutor(backend);
                return executor;
            }
        }

        private GgmlGraphExecutor(GgmlBackendType backend)
        {
            Backend = backend;
            bool metal = backend == GgmlBackendType.Metal;
            // On a Mac, whichever way the process runs there: TensorAgent's app is a Mac Catalyst one, which .NET reports as iOS.
            bool macMetal = metal && (OperatingSystem.IsMacOS() || OperatingSystem.IsMacCatalyst());
            bool metalGreedyIds = macMetal && Environment.GetEnvironmentVariable("TS_GGML_METAL_GREEDY_IDS") != "0";
            bool deltaNetSteps = _deltaNetSteps = macMetal && MetalStepKernels(() => GgmlNative.TSGgml_MetalDeltaNetStepRuns(0));
            if (backend == GgmlBackendType.Cuda)
            {
                _residentStateCopy = Environment.GetEnvironmentVariable("TS_GGML_CUDA_RESIDENT_STATE_COMMIT") != "0";
                _batchDecodeKvStores = Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_DECODE_KV_STORES") == "1";
                _batchDenseDecodeAttention = Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION") == "1";
                _sharedExpertOverlap = Environment.GetEnvironmentVariable("TS_GGML_CUDA_SHARED_EXPERT_OVERLAP") == "1";
                _legacySharedExpertOverlap = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_MOE_OVERLAP") == "1";
                _hcRead = CudaFeatureEnabled("HC_READ");
                _hcPipeline = CudaFeatureEnabled("HC_PIPELINE");
                _hcPrefillNorm = Environment.GetEnvironmentVariable("TS_GGML_CUDA_HC_PREFILL_NORM") != "0";
                _captureBatchedDecode = Environment.GetEnvironmentVariable("TS_GGML_CUDA_CAPTURE_BATCHED_DECODE") == "1";
            }
            else if (macMetal)
            {
                // tsg_metal_decode_attn.mm: the per-sequence ops' values bit for bit, in three kernels a layer.
                _batchDecodeKvStores = Environment.GetEnvironmentVariable("TS_GGML_METAL_BATCHED_DECODE_KV_STORES") != "0";
                _batchDenseDecodeAttention = Environment.GetEnvironmentVariable("TS_GGML_METAL_BATCHED_DENSE_DECODE_ATTENTION") != "0";
            }
            Capabilities = new GraphCapabilities
            {
                // Metal and CUDA read row-contiguous strided views (the fused Qwen graphs rely on it).
                StridedViews = metal || backend == GgmlBackendType.Cuda,
                // A prompt chunk's packed products as one product and views (ggml-metal's and ggml-cuda's element-wise kernels,
                // norms, rotary and set_rows read row-contiguous strided rows): LFM3-1.7B Q4_K_M pp128 4,083 -> 4,320 tok/s,
                // pp512 +2.3% (M5 Pro); on an A40 pp512 +4.7%, pp4096 +4.1% (26 fewer products a 512-row step). ggml-vulkan
                // measured no gain (pp512 +0.8%, pp4096 -0.3%, decode -0.4..-0.9%), so it keeps the separate products.
                // ggml-cpu likewise (its norms, rotary, binary ops, set_rows, concat and flash attention read rows at any
                // strides), and it takes a prompt chunk's fresh K/V rows as their permuted views (FreshRowViews: written by
                // index, attended where they lie): no copies of every chunk's q, k and v, nor of its fresh K/V rows, and one
                // short-convolution in-projection product instead of three. The same bits (logits digests of LFM3-1.7B
                // Q4_K_M and Q8_0, Ministral-3 3B, Hunyuan-MT2 1.8B, Qwen3.5 0.8B). LFM3-1.7B Q4_K_M on an M5 Pro (18 threads,
                // interleaved): pp128 807 -> 953 tok/s, pp512 876 -> 953, pp2048 844 -> 877 in one session, within the
                // run-to-run spread in another (pp128 / pp512 910 -> 909 / 917 -> 933, 4 rounds); the other families' prompts
                // within their run-to-run spread (Qwen3.5 pp512 2,170 -> 2,313).
                PackedProductBlocks = metal || backend is GgmlBackendType.Cuda or GgmlBackendType.Cpu,
                // Qwen4-35B-A3B's prompts of 2.1K and 7.9K tokens took 2.9% and 2.2% less GPU time without the copies (M5 Pro).
                PromptBlocksInPlace = metal,
                FreshRowViews = backend == GgmlBackendType.Cpu,
                // ggml-metal finishes reading a head's recurrent state before writing it.
                InPlaceStateAlias = metal,
                // A delta-net layer's step as one kernel (tsg_metal_gdn_step.h), after which a verify window reads the recurrent state
                // once and saves its scan inputs; a state after each row had been 507 MB a request of Qwen4-35B-A3B at 8 rows.
                WindowStateInPlace = deltaNetSteps,
                WindowStateRows = 16,
                DeltaNetStepRows = deltaNetSteps ? 16 : 0,
                BranchingDeltaProducts = macMetal && MetalStepKernels(GgmlNative.TSGgml_MetalDeltaProductRuns),
                // The same of the attention (tsg_metal_step_attn.h): a verify of 16 requests' 4-row windows of Qwen4-35B-A3B took 81 ms with
                // the node and 89 ms with the ops, an 8-row window of one request about 0.8 ms less (M5 Pro).
                StepAttentionRows = macMetal && MetalStepKernels(() => GgmlNative.TSGgml_MetalStepAttentionRuns(0)) ? 16 : 0,
                StepExpertRows = macMetal && (GgmlMetalStepKernels.Parts & GgmlMetalStepKernels.Experts) != 0
                    && MetalStepKernels(GgmlNative.TSGgml_MetalStepKernelsRun) ? 16 : 0,
                // Metal's concurrency reorder (+8% decode on Qwen 3.5 A3B).
                ConcurrencyReorder = metal,
                // A kept step moves on within one window of the caches, and past its end each width that a drafter's windows take is traced
                // and built again (1.6 to 3.5 ms each on an M5 Pro): with 64 cells Mistral 5 lost 2% of its drafted speed on Metal, whose
                // attention passes over the keys that no row sees. Wider ones would gain half a percent more, but a slot's capacity, a
                // multiple of 256, would cut some of them off, and ggml-metal's kernels change with a window's size (at 1,024 cells, 2,048,
                // 4,096 and 16,384): the same position's logits would depend on the size of its slot.
                DecodeWindowRows = 256,
                // A chunk's program is built for it anyway.
                ChunkWindowRows = metal ? 64 : 0,
                // CUDA capture starts on the second call with identical graph properties.
                VerifyCaptureWarmupPasses = backend == GgmlBackendType.Cuda
                    && Environment.GetEnvironmentVariable("TS_SPEC_VERIFY_WARMUP_PASSES") == "2" ? 2 : 1,
                // (ggml-cuda's NVFP4 products keep eight-bit activations in a verify of any width: the model asks for them.)
                VerifyWindowRows = 64,
                // ggml-metal's tensor-API flash attention takes F16 K/V in windows of 64 only: a 1.8K prompt's
                // attention took 110 ms over F32 fresh rows of exact length, 51 ms over the padded cache window (M5 Pro).
                // ggml-cuda groups a KV head's queries only over K whose length is a multiple of 256: over exact-length
                // rows Qwen3.6-35B-A3B's 3.6K prompt spent 133.6 ms in flash attention, Qwen35Model's padded window 31.5
                // (A40, nsys).
                // (ggml-vulkan: a family opts in, StandardDecoderModel.PadsPromptWindowsOnVulkan.)
                PaddedCacheAttention = metal || backend == GgmlBackendType.Cuda,
                BindsHostPointers = true,
                // (ggml-cuda keeps recordings of a graph's launches; ggml-vulkan's graphs are untested.)
                RelocatesPlans = metal || backend == GgmlBackendType.Cpu,
                SeparateDeviceCopies = backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan,
                // ggml-vulkan's matrix-matrix kernels read F32 operands as F16 on every device with F16 arithmetic (their
                // F32 shaders are built for devices without it) and refuse an F32 operand request (supports_op); its
                // matrix-vector kernels, which take a one-row step's products, keep F32. A Raon-1 nano fixture's summed
                // streams (1.0e5 at its fifth layer) became infinite there in every product of a prompt chunk (A40).
                // TS_GGML_VULKAN_HALF_SAFE_ROWS=0 (an A/B switch, also read by the native builders' guard) leaves the rows as
                // they are.
                HalfOperandProducts = backend == GgmlBackendType.Vulkan && Environment.GetEnvironmentVariable("TS_GGML_VULKAN_HALF_SAFE_ROWS") != "0",
                DeviceByteLookup = backend == GgmlBackendType.Cuda,
                DeviceIq4NlLookup = metal || backend == GgmlBackendType.Cuda,
                QuantizedKvCache = true,
                // Routed experts in host memory run at a pause in the graph (ggml_ops_graph_builder.cpp).
                HostExperts = true,
                // Greedy heads end in each row's id on the GPUs (ggml_ops_graph_builder.cpp's GreedyHead: the device's top
                // candidates, the host's tie rule): a 64-sequence LFM3-1.7B step had read back 32 MB of logits and scanned
                // 8.2 M floats on the engine thread (B0 census, A40). On an M5 Pro a step of 16 requests spent 0.6 ms
                // (Qwen4-35B-A3B) to 0.9 ms (Gemma 4 E4B) copying and scanning 16 MB.
                GreedyIdOutputs = backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan || metalGreedyIds,
                GreedyIdsBesideHostExperts = backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan,
                DeviceDraftTopK = backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan,
                TokenInt8Products = GgmlGraph.TakesTokenInt8Products(backend),
                // Suppressed tokens (a reply-token policy) as a mask the greedy head adds (GreedyHead).
                GreedyIdSuppression = backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan || metalGreedyIds,
                // The same bits as the host's values, made where they are read (tsg_cuda_fill_graph_causal_mask_f16): a prompt
                // step's mask is as wide as its context, 33 MB for 512 rows at 32K keys and 134 MB at 128K, and the host had
                // filled it and uploaded it with the device idle at every step.
                StructuralCausalMasks = backend switch
                {
                    GgmlBackendType.Cuda => true,
                    GgmlBackendType.Metal => macMetal
                        && Environment.GetEnvironmentVariable("TS_GGML_METAL_STRUCTURAL_CAUSAL_MASKS") != "0"
                        && MetalCausalMasksSupported(),
                    _ => false,
                },
                // Inkling 2's attention as one TensorSharp kernel (tsg_cuda_inkling_fused.cu).
                RelativeBiasAttention = backend == GgmlBackendType.Cuda,
                // A delta-net layer's decode step over several sequences as two TensorSharp kernels on CUDA (tsg_cuda_gdn_batch.cu),
                // as one on Metal (DeltaNetStepRows): Qwen4-35B-A3B's 16-stream step ran 10,800 kernels on CUDA, most of them each
                // sequence's own; on Metal its graph held 28,328 nodes against 9,836 at 4 streams.
                BatchedDeltaNetDecode = backend == GgmlBackendType.Cuda || deltaNetSteps,
                BatchedDecodeSlidingWindows = metal,
                SequenceCacheRows = macMetal && Environment.GetEnvironmentVariable("TS_GGML_METAL_BATCHED_DECODE_KV_STORES") != "0",
                BatchedDeltaNetPrefill = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("GDN_PREFILL"),
                FlatDeltaNetPrefill = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("GDN_PREFILL_NORM"),
                PrefillCausalConvSilu = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("PREFILL_CAUSAL_CONV"),
                PrefillCausalConvL2Norm = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("PREFILL_CONV_L2_NORM"),
                PackedDeltaNetPrefillProjection = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("GDN_PACKED_PREFILL"),
                PackedRaggedDeltaNetPrefillProjection = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("GDN_PACKED_RAGGED_PREFILL"),
                SparsePrefillSelectedCells = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("SPARSE_PREFILL"),
                StridedPrefillIndexKeys = backend == GgmlBackendType.Cuda
                    && Environment.GetEnvironmentVariable("TS_GGML_CUDA_STRIDED_PREFILL_INDEX_KEYS") == "1",
                StridedVerifyIndexKeys = backend is GgmlBackendType.Cuda or GgmlBackendType.Metal
                    && Environment.GetEnvironmentVariable("TS_GGML_STRIDED_VERIFY_INDEX_KEYS") != "0",
                SparseDecodeSelectedCells = backend == GgmlBackendType.Cuda
                    && Environment.GetEnvironmentVariable("TS_GGML_CUDA_SPARSE_DECODE") == "1",
                PrefillRowJoin = backend == GgmlBackendType.Cuda && CudaFeatureEnabled("PREFILL_JOIN"),
                GreedyPromptIds = backend == GgmlBackendType.Cuda,
            };
        }

        private static bool CudaFeatureEnabled(string feature)
            => Environment.GetEnvironmentVariable($"TS_GGML_CUDA_{feature}") == "1";

        /// <summary>Whether some of TensorSharp's step kernels run on this Metal device and TS_METAL_STEP_KERNELS takes them, by the
        /// native library's own answer.</summary>
        private static bool MetalStepKernels(Func<int> answer)
        {
            try
            {
                // An executor may be made for a backend this process does not run (its capabilities read beside another's).
                GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
                return answer() != 0;
            }
            catch (Exception ex) when (ex is PlatformNotSupportedException or InvalidOperationException or EntryPointNotFoundException
                or DllNotFoundException or BadImageFormatException)
            {
                return false;
            }
        }

        private static bool MetalCausalMasksSupported()
        {
            try { return GgmlNative.TSGgml_GraphMetalCausalMasksSupported() != 0; }
            catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException or BadImageFormatException)
            {
                // Older native bridges recognize structural masks only on CUDA. Keep the host-created masks with them.
                return false;
            }
        }

        public GgmlBackendType Backend { get; }

        /// <summary>ggml-cuda and ggml-vulkan memset a device copy on its own device (ggml_backend_tensor_memset), however many
        /// devices the model spans (a layer split's stages).</summary>
        public bool TryZeroDeviceCopies(ReadOnlySpan<IntPtr> keys, ReadOnlySpan<long> lengths)
            => Backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan && GgmlBasicOps.TryZeroExistingDeviceCopies(keys, lengths, out _);

        public bool TryZeroOwnedHostStorage(Storage storage) => storage is GgmlStorage ggml && ggml.TryZeroHostPages();

        public bool CanCopyResidentF32State => _residentStateCopy;

        public bool TryCopyResidentF32State(ReadOnlySpan<ResidentF32StateCopy> copies)
        {
            if (!CanCopyResidentF32State || copies.IsEmpty) return false;
            Span<GgmlNative.ResidentF32Copy> native = copies.Length <= 128
                ? stackalloc GgmlNative.ResidentF32Copy[copies.Length] : new GgmlNative.ResidentF32Copy[copies.Length];
            if (!TakeResidentCopies(copies, native)) return false;
            try { return GgmlNative.TryCopyResidentF32State(native); }
            catch (EntryPointNotFoundException)
            {
                _residentStateCopy = false;
                return false;
            }
        }

        private long _deltaNetCommits;

        /// <summary>The commits that <see cref="TryCommitDeltaNetWindows"/> ran, each of any number of windows.</summary>
        public long DeltaNetCommits => Interlocked.Read(ref _deltaNetCommits);

        public bool CanCommitDeltaNetWindows => _deltaNetSteps;

        /// <summary>On Metal, behind the kernels that ran the windows (tsg_metal_gdn_step.h). A program for them is compiled for every
        /// sequence, width and kept count: 16 requests' commits were 16 graphs and 4.8 ms of the host's time a cycle.</summary>
        public bool TryCommitDeltaNetWindows(in DeltaNetShape shape, ReadOnlySpan<DeltaNetWindowCommit> windows,
            ReadOnlySpan<ResidentF32StateCopy> copies, bool wait)
        {
            if (!CanCommitDeltaNetWindows || windows.IsEmpty) return false;
            var native = new GgmlNative.DeltaNetWindow[windows.Length];
            for (int i = 0; i < windows.Length; i++)
            {
                ref readonly DeltaNetWindowCommit w = ref windows[i];
                native[i] = new(w.Window, w.State, w.SavedInputs, w.History, w.StateOffset, w.Rows, w.SavedRows, w.Kept);
            }
            var moves = new GgmlNative.ResidentF32Copy[copies.Length];
            if (!TakeResidentCopies(copies, moves) || !GgmlNative.TryCommitDeltaNetWindows(shape, native, moves, wait)) return false;
            Interlocked.Increment(ref _deltaNetCommits);
            return true;
        }

        private long _deltaProductCommits;

        /// <summary>The commits that <see cref="TryCommitDeltaProductWindows"/> ran, each of any number of windows.</summary>
        public long DeltaProductCommits => Interlocked.Read(ref _deltaProductCommits);

        public bool CanCommitDeltaProductWindows => Capabilities.BranchingDeltaProducts;

        /// <summary>On Metal, behind the kernels that ran the windows (tsg_delta_product.h), as <see cref="TryCommitDeltaNetWindows"/>.</summary>
        public bool TryCommitDeltaProductWindows(in DeltaProductShape shape, ReadOnlySpan<DeltaProductWindowCommit> windows, ReadOnlySpan<int> paths, bool wait)
        {
            if (!CanCommitDeltaProductWindows || windows.IsEmpty) return false;
            var native = new GgmlNative.DeltaNetWindow[windows.Length];
            for (int i = 0; i < windows.Length; i++)
            {
                ref readonly DeltaProductWindowCommit w = ref windows[i];
                native[i] = new(w.Window, w.State, w.SavedInputs, w.History, w.StateOffset, w.Rows, w.SavedRows, w.Kept, w.Path);
            }
            if (!GgmlNative.TryCommitDeltaProductWindows(shape, native, paths, wait)) return false;
            Interlocked.Increment(ref _deltaProductCommits);
            return true;
        }

        private static bool TakeResidentCopies(ReadOnlySpan<ResidentF32StateCopy> copies, Span<GgmlNative.ResidentF32Copy> native)
        {
            for (int i = 0; i < copies.Length; i++)
            {
                ref readonly ResidentF32StateCopy copy = ref copies[i];
                if (copy.Source.ElementType != DType.Float32 || copy.Target.ElementType != DType.Float32
                    || copy.Source.Storage is not GgmlStorage || copy.Target.Storage is not GgmlStorage)
                    return false;
                native[i] = new(TensorComputePrimitives.GetStoragePointer(copy.Source), TensorComputePrimitives.GetStoragePointer(copy.Target),
                    copy.SourceOffset, copy.TargetOffset, copy.RowBytes, copy.Rows, copy.SourceStride, copy.TargetStride);
            }
            return true;
        }

        public bool TakesBatchedDecodeKvStores(int sequences, int keyDim, int valueDim, int kvHeads, int kvFormat)
            => _batchDecodeKvStores && TakesDecodeCacheShape(sequences, keyDim, valueDim, kvHeads, kvFormat);

        public bool TakesStepAttention(int headDim, int heads, int kvHeads)
            => Capabilities.StepAttentionRows > 0 && GgmlNative.TSGgml_MetalStepAttentionTakes(headDim, heads, kvHeads) != 0;

        // The one shape that tsg_step_attn.metal's kernels are written for.
        public bool TakesStepSelection(int indexDim, int queries, int block)
            => Capabilities.StepAttentionRows > 0 && (indexDim, queries, block) == (128, 4, 4);

        public bool TakesBatchedDenseDecodeAttention(int sequences, int keyDim, int valueDim, int heads, int kvHeads, int kvFormat)
            => _batchDenseDecodeAttention && (Backend == GgmlBackendType.Metal ? heads % kvHeads == 0 : heads == 16)
                && TakesDecodeCacheShape(sequences, keyDim, valueDim, kvHeads, kvFormat);

        private bool TakesDecodeCacheShape(int sequences, int keyDim, int valueDim, int kvHeads, int kvFormat)
            => kvFormat == GraphFormat.F16 && valueDim == keyDim && Backend switch
            {
                GgmlBackendType.Cuda => sequences is >= 2 and <= 16 && keyDim == 256 && kvHeads == 2,
                // TSG_GDN_BATCH_MAX sequences, the widths ggml-metal's few-query kernel is built for (metal_decode_attn_takes).
                GgmlBackendType.Metal => sequences is >= 2 and <= 64 && keyDim is 32 or 64 or 96 or 128 or 192 or 256 or 512,
                _ => false,
            };

        private long _batchedDecodeKvStoresServed;
        private readonly long[] _regionsServed = new long[128];

        /// <summary>The regions of <paramref name="kind"/> the plans compiled so far run as kernels instead of their ops.</summary>
        public long RegionsServed(GraphFusion kind) => Interlocked.Read(ref _regionsServed[(int)kind]);

        /// <summary>Compiled cache-store regions served by the batched kernel.</summary>
        public long BatchedDecodeKvStoresServed => Interlocked.Read(ref _batchedDecodeKvStoresServed);

        private long _hostOutputFloatsSkipped;

        /// <summary>F32 values of compiled outputs that stay on the device at every run (<see cref="GraphProgram.DeviceOutputs"/>), for
        /// which no host array was made.</summary>
        public long HostOutputFloatsSkipped => Interlocked.Read(ref _hostOutputFloatsSkipped);

        private long _deltaNetDecodeRegionsServed;
        private long _packedDeltaNetDecodeRegionsServed;
        private long _deltaNetPrefillRegionsServed;

        /// <summary>The batched delta-net decode regions (<see cref="GraphFusion.DeltaNetDecodeConvs"/>,
        /// <see cref="GraphFusion.DeltaNetDecodeScans"/>) the plans compiled so far run as kernels instead of their ops.</summary>
        public long DeltaNetDecodeRegionsServed => Interlocked.Read(ref _deltaNetDecodeRegionsServed);

        /// <summary>Decode regions that fuse SiLU or prepare Q/K and gates inside their kernels.</summary>
        public long PackedDeltaNetDecodeRegionsServed => Interlocked.Read(ref _packedDeltaNetDecodeRegionsServed);

        /// <summary>Short ragged prefill scan regions served by one kernel in compiled plans.</summary>
        public long DeltaNetPrefillRegionsServed => Interlocked.Read(ref _deltaNetPrefillRegionsServed);

        public GraphCapabilities Capabilities { get; }

        /// <summary>A prompt's one-shot steps return with their work queued, the host building the next meanwhile (see
        /// <see cref="IGraphExecutor.OverlapSteps"/>; TSGgml_GraphOverlapSteps): a 512-row LFM3-1.7B step at 4K on an A40 had
        /// left the device idle for ~5 ms of host work (the next step's embedding, trace and graph build, its inputs' upload)
        /// after its ~25 ms run; overlapped, pp4096 16,817 -> 18,216 tok/s and pp16384 15,460 -> 17,137 on ggml-cuda, pp4096
        /// 9,344 -> 10,092 on ggml-vulkan (interleaved, decode unchanged). On the discrete GPUs only, whose queued work writes no
        /// host buffer it does not download into (Metal's buffers are the host's: its own lazy sync has its own rules).</summary>
        public IDisposable OverlapSteps()
            => Backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan ? new OverlapScope() : null;

        private sealed class OverlapScope : IDisposable
        {
            private bool _open = true;

            public OverlapScope() => GgmlNative.TSGgml_GraphOverlapSteps(1);

            public void Dispose()
            {
                if (!_open) return;
                _open = false;
                GgmlNative.TSGgml_GraphOverlapSteps(0);
            }
        }

        public bool TakesSharedExpertDecodeOverlap(int rows, long hidden, long feedForward, bool legacyEligible)
            => TakesSharedExpertDecodeOverlap(rows, hidden, feedForward, legacyEligible, GraphFormat.BF16);

        public bool TakesSharedExpertDecodeOverlap(int rows, long hidden, long feedForward, bool legacyEligible, int weightFormat)
            => Backend == GgmlBackendType.Cuda && hidden == 2048 && feedForward == 512 && (weightFormat switch
            {
                GraphFormat.BF16 => rows is >= 9 and <= 16 && (_sharedExpertOverlap || (legacyEligible && _legacySharedExpertOverlap)),
                GraphFormat.Q8_0 => rows == 1 && _sharedExpertOverlap,
                _ => false,
            });

        public int KernelsLeftOut => Backend == GgmlBackendType.Metal ? GgmlNative.TSGgml_MetalKernelsLeftOut() : 0;

        public bool TakesDecodeHyperConnectionRead(int rows, int hidden, int streams, int lowRank)
            => lowRank == 256 && TakesDecodeHyperConnectionShape(rows, hidden, streams);

        public bool TakesPackedPromptEmbedding(int format, long width)
            => format switch
            {
                GraphFormat.IQ4_NL => Capabilities.DeviceIq4NlLookup && width % 256 == 0,
                GraphFormat.Q5_K => Backend == GgmlBackendType.Cuda && width % 256 == 0,
                GraphFormat.F16 or GraphFormat.BF16 or GraphFormat.Q8_0 => Backend == GgmlBackendType.Cuda,
                _ => false,
            };

        public bool TakesDecodeHyperConnectionScatter(int rows, int hidden, int streams)
            => _hcPipeline && TakesDecodeHyperConnectionShape(rows, hidden, streams);

        public bool TakesPrefillHyperConnectionNorm(int rows, int hidden, int streams)
            => Backend == GgmlBackendType.Cuda && _hcPrefillNorm && rows is >= 128 and <= 4096
                && hidden == 2048 && streams == 4;

        private bool TakesDecodeHyperConnectionShape(int rows, int hidden, int streams)
            => Backend == GgmlBackendType.Cuda && _hcRead && rows is >= 9 and <= 16 && hidden == 2048 && streams == 4;

        public IGraphPlan Compile(GraphProgram program) => Compile(program, ranked: false);

        public int DraftChainStateMinimumBytes(int embeddingFormat, long embeddingWidth)
            // Match retained-state admission in TSGgml_GraphBuild. These GET_ROWS kernels match host dequantization.
            => Backend == GgmlBackendType.Cuda && embeddingWidth % 256 == 0
                && embeddingFormat is GraphFormat.Q8_0 or GraphFormat.IQ4_NL or GraphFormat.Q5_K or GraphFormat.Q6_K
                ? 4096 : 0;

        private IGraphPlan Compile(GraphProgram program, bool ranked)
        {
            ArgumentNullException.ThrowIfNull(program);
            int maxNodes = Math.Max(1024, program.NodeCount + 64);
            bool wholeCudaReplay = _captureBatchedDecode && BatchedTokenDecode && program.Replayable && !ranked;
            var g = new GgmlGraph(maxNodes, program.Replayable, program.Reorder && Capabilities.ConcurrencyReorder, wholeCudaReplay);
            var outputs = new List<float[]>();
            var pins = new List<GCHandle>();
            int served = 0, lowered = 0;
            bool byteLookup = false, segmented = ranked || program.WideTokenProducts;
            try
            {
                // The program's width is its own; the routes at that width are this backend's policy for its profile (D07).
                if (GgmlWideTokenLowering.Lower(program) is { } routes) g.MarkWideTokenRoutes(routes);
                else if (program.WideTokenProducts) g.MarkWideTokenProducts();
                g.MarkQ8Fp4Activations(program.Q8Nvfp4Activations, program.Q8Mxfp4Activations);
                if (program.BackendFusions) g.MarkBackendFusions();
                if (Drafting) g.MarkDrafting();
                if (program.RowSteps) g.MarkRowSteps();
                if (ranked) g.MarkRanked();
                if (program.TokenInt8Activations) g.MarkTokenInt8Activations();
                if (program.PromptInt8Activations) g.MarkPromptInt8Activations();
                if (program.GroupedRowProducts) g.MarkGroupedRowProducts();
                foreach (GraphNode n in program.Entries)
                {
                    switch (n.Kind)
                    {
                        case GraphNodeKind.Leaf: g.Leaf((GgmlLeafRole)(int)n.Role, n.Format, n.Ne, n.Data, n.Bytes); break;
                        case GraphNodeKind.Op:
                            if (Backend == GgmlBackendType.Cuda)
                            {
                                byteLookup |= n.Op == GraphOp.ByteLookup;
                                segmented |= n.Op is GraphOp.MoeHostExperts or GraphOp.AllReduce;
                                if (byteLookup && segmented)
                                    throw new NotSupportedException("GGML CUDA ByteLookup requires the single-device fused graph runner.");
                            }
                            g.Op((GgmlGraphOp)(int)n.Op, n.Srcs, n.Ip, n.Fp);
                            break;
                        case GraphNodeKind.Effect: g.Effect(n.Node); break;
                        case GraphNodeKind.Alias: g.Alias(n.Node, n.Srcs[0], n.Bytes, n.Srcs[1]); break;
                        // A region the backend has a kernel for (Metal's prompt-width delta-net layers) is one node of
                        // the graph, a diffusion-transformer region of a wide program on CUDA the DiT offload's nodes;
                        // any other builds its ops.
                        case GraphNodeKind.Fused:
                            if (g.FusedBegin(n.Node, n.Srcs, n.Ip, n.Fp, out bool low))
                            {
                                served++;
                                if (n.Node == (int)GraphFusion.BatchedDecodeKvStores)
                                    Interlocked.Increment(ref _batchedDecodeKvStoresServed);
                                Interlocked.Increment(ref _regionsServed[n.Node]);
                                if (n.Node is (int)GraphFusion.DeltaNetDecodeConvs or (int)GraphFusion.DeltaNetDecodeScans
                                    or (int)GraphFusion.DeltaNetDecodeActivatedConvs or (int)GraphFusion.DeltaNetDecodePackedScans)
                                    Interlocked.Increment(ref _deltaNetDecodeRegionsServed);
                                if (n.Node is (int)GraphFusion.DeltaNetDecodeActivatedConvs or (int)GraphFusion.DeltaNetDecodePackedScans)
                                    Interlocked.Increment(ref _packedDeltaNetDecodeRegionsServed);
                                if (n.Node == (int)GraphFusion.DeltaNetPrefillScans)
                                    Interlocked.Increment(ref _deltaNetPrefillRegionsServed);
                            }
                            if (low) lowered++;
                            break;
                        case GraphNodeKind.FusedEnd: g.FusedEnd(n.Srcs); break;
                        case GraphNodeKind.Output:
                            if (program.DeviceOutputs is { } device && Array.IndexOf(device, outputs.Count) >= 0)
                            {
                                // Kept on the device at every run for the next stage: no host memory (the native graph reads nothing
                                // back into it). A ~512-row GLM-5.3 Flash stage's streams were a fresh 33.5 MB array a stage a step,
                                // zeroed, and about one gen2 collection a stage (D97).
                                outputs.Add(Array.Empty<float>());
                                g.Output(n.Node, IntPtr.Zero, 0);
                                Interlocked.Add(ref _hostOutputFloatsSkipped, n.Bytes);
                                break;
                            }
                            var values = new float[n.Bytes];
                            GCHandle pin = GCHandle.Alloc(values, GCHandleType.Pinned);
                            outputs.Add(values);
                            pins.Add(pin);
                            g.Output(n.Node, pin.AddrOfPinnedObject(), n.Bytes * sizeof(float));
                            break;
                    }
                }
                return new Plan(g, outputs.ToArray(), pins.ToArray(), served, lowered, program.OutputFloats, program.DeviceOutputs);
            }
            catch
            {
                g.Dispose();
                foreach (GCHandle pin in pins) pin.Free();
                throw;
            }
        }

        /// <summary>Per-rank graphs run where the native driver runs the ranks' plans together (tsg::tp_fused_available):
        /// ggml-cuda sums each partial on the devices (NCCL or its peer pipeline); ggml-vulkan's collective sums it through
        /// host memory (ggml-vulkan-comm's imported host buffers, or the driver's own host staging, tsg::tp_reduce_segment,
        /// without it), the transport legacy Muse-Glimmer's Vulkan --tp ran on. That is two host crossings a layer, where the
        /// per-op tensor-parallel path the runtime ran on Vulkan before crossed for every op (see <see cref="RanksSumOnHost"/>).
        /// A hybrid placement's stages are <paramref name="groups"/> groups of the context's devices, each a run of consecutive
        /// devices (TSGgml_GraphRunRanked takes the graphs of one); the context's collective spans all of its devices, so a
        /// stage's partials sum through host staging.</summary>
        public bool RunsRanks(int ranks, int groups = 1)
            => Backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan && ranks > 1 && groups >= 1
               && GgmlBasicOps.TensorParallelFusedAvailable(ranks * groups);

        /// <summary>Whether <paramref name="ranks"/> ranks of a loopback group run here (TSGgml_TensorParallelInitLoopback on
        /// ggml-cpu or ggml-metal: backend instances on the one device, sums through host memory). A caller that opts in
        /// checks a sharded program's numerics on one device; it says nothing about multi-device speed. The decoder runtime
        /// opts in for a group over a loopback context only (<see cref="GgmlContext.CreateLoopback"/>, which tests and tools
        /// build); a loopback fixture over any other group keeps the per-op tensor-parallel path.</summary>
        public bool RunsLoopbackRanks(int ranks)
            => Backend is GgmlBackendType.Cpu or GgmlBackendType.Metal && ranks > 1 && GgmlBasicOps.TensorParallelFusedAvailable(ranks);

        /// <summary>ggml-vulkan's collective (ggml-vulkan-comm) moves every partial through host memory: each device writes its
        /// share to an imported host buffer and its peers read it from there, a host thread or SYNC_FD semaphores ordering the
        /// two. Without a collective that passed its probe (tsg::tp_device_allreduce_usable) the native driver stages the sums
        /// through host RAM itself (tsg::tp_reduce_segment). Only ggml-cuda's NCCL or peer pipeline keeps them on the
        /// devices.</summary>
        public bool RanksSumOnHost(int ranks, int groups = 1)
            => RunsRanks(ranks, groups) && (groups > 1 || Backend == GgmlBackendType.Vulkan || !GgmlNative.TensorParallelHasDeviceAllReduce());

        /// <summary>A graph is built for the active rank's device: compile with rank <paramref name="rank"/> active.</summary>
        public IGraphPlan CompileForRank(GraphProgram program, int rank)
        {
            int previous = GgmlBasicOps.GetActiveRank();
            GgmlBasicOps.SetActiveRank(rank);
            try { return Compile(program, ranked: true); }
            finally { GgmlBasicOps.SetActiveRank(previous); }
        }

        /// <summary>The ranks' graphs segment by segment, each all-reduce partial summed between segments
        /// (ggml_ops_graph_builder.cpp's TSGgml_GraphRunRanked over tsg::tp_execute_plans). An exact sum of a partial wider
        /// than the transport's F32 limit runs in pieces of 32,764 floats (a 2048-row prompt chunk's: ~256 collectives).</summary>
        public bool RunRanked(IGraphPlan[] plans, GraphRunInputs[] inputs, bool exactSums, out string error)
            => RunRanked(plans, inputs, exactSums, null, out error);

        /// <summary>The ranked run of one node of a multi-node group (TSGgml_GraphRunRankedDistributed): each boundary's partial,
        /// summed over this node's ranks, then over the nodes by <paramref name="crossNode"/>.</summary>
        public bool RunRanked(IGraphPlan[] plans, GraphRunInputs[] inputs, bool exactSums, Action<float[], int> crossNode, out string error)
        {
            ArgumentNullException.ThrowIfNull(plans);
            ArgumentNullException.ThrowIfNull(inputs);
            if (inputs.Length != plans.Length) throw new ArgumentException("one input set per graph", nameof(inputs));
            var graphs = new GgmlGraph[plans.Length];
            for (int r = 0; r < plans.Length; r++)
            {
                graphs[r] = plans[r] is Plan p ? p.Graph : throw new ArgumentException("every plan must be this executor's", nameof(plans));
                p.PrepareRun();
                GraphRunInputs input = inputs[r];
                if (!graphs[r].SetCausalMasks(input.Nodes, input.Data, input.Bytes, input.Handles))
                {
                    error = GgmlBasicOps.LastNativeError();
                    return false;
                }
            }
            bool ok = GgmlGraph.RunRanked(graphs, Array.ConvertAll(inputs, i => i.Nodes), Array.ConvertAll(inputs, i => i.Data),
                Array.ConvertAll(inputs, i => i.Bytes), exactSums, crossNode, out Exception crossNodeFailure);
            error = ok ? null : crossNodeFailure != null ? $"the cross-node sum failed: {crossNodeFailure.Message}" : GgmlBasicOps.LastNativeError();
            return ok;
        }

        /// <summary>Every GGML context's ranks reduce across nodes through the host (tsg::tp_execute_plans' cross-node hook).</summary>
        public bool RunsRanksAcrossNodes => true;

        /// <summary>How many of <paramref name="plan"/>'s fused regions a device kernel computes instead of their ops (served
        /// when compiled; a region nested in a served one is part of it).</summary>
        public static int ServedRegions(IGraphPlan plan)
            => plan is Plan p ? p.ServedRegions : throw new ArgumentException("not a ggml graph plan", nameof(plan));

        /// <summary>How many of <paramref name="plan"/>'s fused regions the backend built as graph nodes of its own instead of
        /// their ops (GraphFusion.DitAttention: MiniMax-H3's attention nodes; a region nested in a served one is part of it).</summary>
        public static int LoweredRegions(IGraphPlan plan)
            => plan is Plan p ? p.LoweredRegions : throw new ArgumentException("not a ggml graph plan", nameof(plan));

        /// <summary>How <paramref name="plan"/>'s program was marked for its width when compiled: wide or not, and the routes
        /// handed to the native graph (<c>TSGgml_GraphWideTokenRoutes</c>; null where it was marked wide alone, with the
        /// offload's defaults, or not at all). The same on every GGML backend; ggml_cuda is the one that reads the routes.</summary>
        public static (bool Wide, GgmlWideTokenRoutes Routes) WideTokenLowering(IGraphPlan plan)
            => plan is Plan p
                ? (p.Graph.WideTokenProducts, p.Graph.WideTokenRoutes)
                : throw new ArgumentException("not a ggml graph plan", nameof(plan));

        /// <summary>Makes <paramref name="weights"/> resident on the device through MiniMax-H3's weight uploader (direct reads
        /// from a registered file mapping, else prefaulted parallel copies: ggml_h3_upload.h), into the device copies a weight
        /// leaf of the same host bytes binds, so the first program that reads them uploads nothing. A weight's host bytes are
        /// its <see cref="IGraphWeight.Data"/>, which must also be its cache key. Returns how many were copied now (0 where the
        /// device reads host memory in place or they were resident already).</summary>
        public int Preload(IReadOnlyList<IGraphWeight> weights, string tag) => Preload(weights, tag, wide: false, null);

        /// <inheritdoc cref="IGraphExecutor.PreloadWide"/>
        /// <remarks>Counts the weights made resident now: those copied as stored and those whose rotated INT8 rows were made
        /// (tsg_int8_rot.h; none of their stored bytes stay on the device).</remarks>
        public int PreloadWide(IReadOnlyList<IGraphWeight> weights, string tag, GraphWideTokenProfile profile)
            => Preload(weights, tag, wide: true, profile);

        /// <inheritdoc cref="IGraphExecutor.WideWeightBytes"/>
        public long WideWeightBytes(IGraphWeight weight, GraphWideTokenProfile profile)
        {
            ArgumentNullException.ThrowIfNull(weight);
            if (weight.Ne2 > 1 || weight.Data == IntPtr.Zero) return weight.Bytes;
            long form = GgmlNative.TSGgml_Int8RotFormBytes(weight.Data, weight.Format, weight.Ne0, weight.Ne1,
                GgmlWideTokenLowering.RoutesFor(profile)?.Flags ?? 0);
            return form > 0 ? form : weight.Bytes;
        }

        private int Preload(IReadOnlyList<IGraphWeight> weights, string tag, bool wide, GraphWideTokenProfile profile)
        {
            ArgumentNullException.ThrowIfNull(weights);
            var items = new GgmlPreloadWeight[weights.Count];
            for (int i = 0; i < items.Length; i++)
            {
                IGraphWeight w = weights[i] ?? throw new ArgumentException($"weight {i} is null", nameof(weights));
                if (w.Data == IntPtr.Zero || (w.CacheKey != IntPtr.Zero && w.CacheKey != w.Data))
                    throw new ArgumentException($"weight {i} is not keyed by its host bytes", nameof(weights));
                items[i].Data = w.Data;
                items[i].Bytes = w.Bytes;
                items[i].Type = w.Format;
                unsafe
                {
                    items[i].Ne[0] = w.Ne0;
                    items[i].Ne[1] = w.Ne1;
                    items[i].Ne[2] = w.Ne2;
                    items[i].Nd = w.Ne2 > 1 ? 3 : 2;
                }
            }
            unsafe
            {
                int uploaded = 0, rotated = 0;
                fixed (GgmlPreloadWeight* p = items)
                {
                    int ok = wide
                        ? GgmlNative.TSGgml_GraphPreloadWideWeights(p, items.Length, tag, GgmlWideTokenLowering.RoutesFor(profile)?.Flags ?? 0,
                            &uploaded, &rotated)
                        : GgmlNative.TSGgml_GraphPreloadWeights(p, items.Length, tag, &uploaded);
                    if (ok == 0) throw new InvalidOperationException("ggml weight preload failed: " + GgmlBasicOps.LastNativeError());
                }
                return uploaded + rotated;
            }
        }

        /// <summary>ggml_cuda hands a whole-layer stage's kept rows to another device's stage without the host (TSGgml_GraphHandOff):
        /// through one reused page-locked buffer a pair (never peer to peer: the peer self-test that chose it corrupted the
        /// process's first stage on virtualized pairs), ordered on the two devices' streams; the next stage's graph copies them
        /// into its input. ggml_vulkan (which copies between devices only through the host) reads them once into reused native
        /// host memory that the next stage's graph uploads: no managed array, clone or fresh host tensor a boundary.</summary>
        public bool HandsOffTo(IAllocator target) => Backend is GgmlBackendType.Cuda or GgmlBackendType.Vulkan && target is GgmlAllocator;

        public Tensor HandOff(Tensor rows, IAllocator target, out GraphHandOffPath path)
        {
            path = GraphHandOffPath.None;
            if (!HandsOffTo(target) || rows?.Storage is not GgmlKeptOutputStorage kept) return null;
            var allocator = (GgmlAllocator)target;
            IntPtr handle = kept.Graph.HandOff(kept.Output, allocator.DeviceId, out int how);
            if (handle == IntPtr.Zero) return null;
            long count = rows.ElementCount();
            var storage = new GgmlHandedRowsStorage(allocator, count, handle);
            try
            {
                path = how switch { 1 => GraphHandOffPath.SameDevice, 3 => GraphHandOffPath.HostStaged, _ => GraphHandOffPath.Peer };
                return new Tensor(rows.Sizes, rows.Strides, storage, 0);
            }
            finally
            {
                storage.Release();   // the tensor holds its own reference
            }
        }

        public void SyncToHost(IntPtr data, long bytes) => GgmlBasicOps.SyncHostBuffer(data, bytes);

        public void FinishQueuedWork() => GgmlBasicOps.HostReadBarrier();

        public void Invalidate(IntPtr data) => GgmlBasicOps.InvalidateHostBuffer(data);

        private sealed class Plan : IRelocatableGraphPlan, IGraphPlanCensus, IGraphStageOutputs
        {
            private readonly GgmlGraph _graph;
            private readonly GCHandle[] _pins;

            /// <summary>Each output's F32 values (an output kept on the device has no host array), and the outputs every run keeps.</summary>
            private readonly long[] _outputFloats;
            private readonly int[] _deviceOnly;

            public Plan(GgmlGraph graph, float[][] outputs, GCHandle[] pins, int servedRegions, int loweredRegions, long[] outputFloats,
                int[] deviceOnly)
            {
                _graph = graph;
                Outputs = outputs;
                _pins = pins;
                _outputFloats = outputFloats;
                _deviceOnly = deviceOnly;
                ServedRegions = servedRegions;
                LoweredRegions = loweredRegions;
            }

            public int ServedRegions { get; }

            public int LoweredRegions { get; }

            public float[][] Outputs { get; }

            internal GgmlGraph Graph => _graph;

            public string LastError { get; private set; }

            /// <summary>The native graph's kept outputs for the next run (<see cref="DeviceOutputs"/>).</summary>
            internal void PrepareRun()
            {
                int[] kept = _deviceOutputs ?? Array.Empty<int>();
                if (_deviceOnly != null)
                    foreach (int o in _deviceOnly)
                        if (Array.IndexOf(kept, o) < 0)
                            throw new InvalidOperationException($"ggml plan output {o} was compiled to stay on the device, and this run reads it back.");
                if (!kept.AsSpan().SequenceEqual(_nativeKept))
                {
                    _graph.KeepOutputs(kept);
                    _nativeKept = (int[])kept.Clone();
                }
                _lastKept = _deviceOutputs;
            }

            public bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes)
                => Run(inputs, data, bytes, default);

            public bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes, ReadOnlySpan<object> handles)
            {
                PrepareRun();
                bool ran = _graph.SetCausalMasks(inputs, data, bytes, handles) && _graph.SetLateInputs(inputs, handles) && _graph.Run(inputs, data, bytes);
                if (!ran) LastError = GgmlBasicOps.LastNativeError();
                foreach (object handle in handles) GC.KeepAlive(handle);   // the reads outlive the run
                return ran;
            }

            /// <inheritdoc/>
            public bool RunQueued()
            {
                PrepareRun();
                bool ran = _graph.RunQueued();
                if (!ran) LastError = GgmlBasicOps.LastNativeError();
                return ran;
            }

            /// <inheritdoc/>
            public bool TryRelocate(IReadOnlyList<Tensor> states)
            {
                var data = new IntPtr[states.Count];
                var bytes = new long[states.Count];
                for (int i = 0; i < data.Length; i++)
                {
                    data[i] = TensorComputePrimitives.GetStoragePointer(states[i]);
                    bytes[i] = states[i].Storage.ByteLength;
                }
                if (_graph.TryRebindStates(data, bytes)) return true;
                LastError = GgmlBasicOps.LastNativeError();
                return false;
            }

            private int[] _deviceOutputs, _lastKept, _nativeKept = Array.Empty<int>();

            /// <summary>The outputs the next runs leave on the device (a stage's rows for the next stage; the others are read
            /// back as usual).</summary>
            public int[] DeviceOutputs
            {
                get => _deviceOutputs;
                set => _deviceOutputs = value;
            }

            /// <summary>Kept output <paramref name="index"/> of the last run: a name for it that <see cref="HandOff"/> copies to the
            /// next stage's device (it has no host values).</summary>
            public Tensor TakeOutput(int index)
            {
                if (_lastKept == null || Array.IndexOf(_lastKept, index) < 0)
                    throw new InvalidOperationException($"ggml plan output {index} was read back to the host, not kept on the device.");
                long count = _outputFloats[index];
                var storage = new GgmlKeptOutputStorage(null, _graph, index, count);
                try { return new Tensor(new[] { count }, new[] { 1L }, storage, 0); }
                finally { storage.Release(); }
            }

            public bool IsLeafResident(int node) => _graph.IsResident(node);

            private GraphPlanCensus? _census;

            /// <summary>The built ggml graph's census (TSGgml_GraphCensus), read once after its first run: a replayable graph
            /// is fixed from then on.</summary>
            public GraphPlanCensus? Census
            {
                get
                {
                    if (_census != null) return _census;
                    long[] v = _graph.Census();
                    if (v == null) return null;
                    _census = new GraphPlanCensus(v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
                    return _census;
                }
            }

            public void Dispose()
            {
                _graph.Dispose();
                foreach (GCHandle pin in _pins) if (pin.IsAllocated) pin.Free();
            }
        }
    }
}
