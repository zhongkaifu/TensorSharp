// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

using TensorSharp.Cuda.Interop;
using TensorSharp.Graph;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// The direct CUDA backend's executor plugin: programs run node by node on CUDA tensors, with the
    /// backend's quantized products (weights resident under their device cache keys).
    /// </summary>
    public sealed partial class CudaGraphExecutor : TensorGraphExecutor, IDisposable, IDecodeCaptureExecutor
    {
        [System.Diagnostics.CodeAnalysis.SuppressMessage("Usage", "CA2255", Justification = "Registers the backend when its assembly loads.")]
        [ModuleInitializer]
        internal static void Register()
        {
            GraphExecutors.Register(typeof(CudaAllocator), allocator => new CudaGraphExecutor(allocator));
            // The resident quantized weights live under their cache keys: their owners drop them through DeviceResidency (D02).
            DeviceResidency.RegisterWeightReleaser(typeof(CudaAllocator),
                (allocator, cacheKey) => CudaQuantizedOps.ReleaseQuantizedWeight((CudaAllocator)allocator, cacheKey));
            // What a stage hand-over returns to the device: the device's resident weights (and their arena), the pool's free
            // blocks (TrimPool waits for the stream first), the direct DiT routes' workspaces; and the stream's wait itself.
            DeviceResidency.RegisterWeightCacheClearer(typeof(CudaAllocator),
                allocator => CudaQuantizedOps.ClearDeviceCache((CudaAllocator)allocator));
            DeviceResidency.RegisterPoolTrimmer(typeof(CudaAllocator), allocator => ((CudaAllocator)allocator).TrimPool());
            DeviceResidency.RegisterSynchronizer(typeof(CudaAllocator), allocator => ((CudaAllocator)allocator).Synchronize());
            DeviceResidency.RegisterWorkspaceReleaser(typeof(CudaGraphExecutor),
                executor => ((CudaGraphExecutor)executor).ReleaseDirectWorkspaces());
        }

        public CudaGraphExecutor(IAllocator allocator) : base(allocator) { }

        /// <summary>The base executor's capabilities, and a decode row's recurrence updates its state in place (see
        /// <see cref="GatedDeltaNet"/>); decode steps replay their program a position on over windows padded to 256 rows,
        /// whose unwritten keys the attention stops before (<see cref="FlashAttention"/>), and record as one CUDA graph
        /// (<see cref="OpenDecodeCapture"/>). A prompt chunk's causal mask arrives as its pattern
        /// (<see cref="GraphCapabilities.StructuralCausalMasks"/>): the prompt kernels read only its keys and floor.</summary>
        public override GraphCapabilities Capabilities => Kernels is { TakesByteLookup: true }
            ? (StructuralMasksForTests ? s_byteLookupCapabilities : s_hostMaskByteLookupCapabilities)
            : (StructuralMasksForTests ? s_capabilities : s_hostMaskCapabilities);

        private readonly bool _hcPrefillNorm = Environment.GetEnvironmentVariable("TS_CUDA_HC_PREFILL_NORM") != "0";

        public override bool TakesPrefillHyperConnectionNorm(int rows, int hidden, int streams)
            => _hcPrefillNorm && rows is >= 128 and <= 4096 && hidden == 2048 && streams == 4 && Kernels is { TakesHcScatterNorm: true };

        private static readonly GraphCapabilities s_capabilities = new()
        {
            StridedViews = true, DecodeWindowRows = 256, Replays = true, IndexedCacheWrites = true, InPlaceStateAlias = true,
            WindowStateInPlace = true, WindowRegionsReadPackedRows = true, SequencePrepRegions = true, SlotBoundRecordings = true,
            HostExperts = true, RecordsHostExperts = true, RegionsAtAnyWidth = true, GreedyIdOutputs = true, DeviceDraftTopK = true,
            // A sliding-window layer's decode rows and verify windows list their band's cells on the device
            // (TrySparseDecodeAttention, the window rows' selection): their steps record past the window, where a band
            // classified on the host had kept every later step unrecorded (LFM3-1.7B Q4_K_M on an A40, interleaved: decode
            // at 4K 183.3 -> 241.0 tok/s, at 16K 182.1 -> 224.5).
            BandMasksOnDevice = true,
            StructuralCausalMasks = true,
        };

        private static readonly GraphCapabilities s_hostMaskCapabilities = s_capabilities with { StructuralCausalMasks = false };
        private static readonly GraphCapabilities s_byteLookupCapabilities = s_capabilities with { DeviceByteLookup = true };
        private static readonly GraphCapabilities s_hostMaskByteLookupCapabilities = s_hostMaskCapabilities with { DeviceByteLookup = true };

        /// <summary>Tests: false gives prompt chunks' causal masks as host values, as before they arrived as their pattern.</summary>
        internal bool StructuralMasksForTests { get; set; } = true;

        /// <summary>A recorded decode step reads its rotary positions from the device.</summary>
        protected override bool BroadcastsPositionsOnDevice => true;

        protected override bool ReusesExpertRoutePlans { get; } = Environment.GetEnvironmentVariable("TS_CUDA_PREFILL_REUSE_EXPERT_ROUTES") != "0";

        /// <summary>A step of several sequences keeps the NVFP4 matvec to <see cref="CudaFp4Kernels.MultiSequenceGemvRows"/> rows
        /// (<see cref="CudaAllocator.Nvfp4MatvecRows"/>); one sequence's step to <see cref="CudaFp4Kernels.GemvMaxRows"/>.</summary>
        public override int StepSequences
        {
            get => base.StepSequences;
            set
            {
                base.StepSequences = value;
                ((CudaAllocator)Allocator).Nvfp4MatvecRows = value > 1 ? CudaFp4Kernels.MultiSequenceGemvRows : CudaFp4Kernels.GemvMaxRows;
            }
        }

        /// <summary>The widest verify window the shared runtime runs (a block drafter's 16 rows, StandardDecoderModel.SmallChunkRows):
        /// a step of more rows is a prompt chunk, whose attention takes the prompt kernels; the windows keep theirs.</summary>
        private const int WidestVerifyWindow = 16;

        /// <summary>The bucket a decode window grows by (<see cref="GraphCapabilities.DecodeWindowRows"/>): the flash kernels split a
        /// length as the bucket window around it does, whatever window it is launched over.</summary>
        private int DecodeWindowBucket => Capabilities.DecodeWindowRows;

        /// <summary>
        /// An F16 or q8_0 cache's decode rows and verify windows on the flash kernels attend the written keys alone (the length read on
        /// the device when recorded), and split them as the bucket window around their length does
        /// (<see cref="CudaFlashPrefillKernels.BucketKeys"/>, on the device for a recorded step); a QSA region scores and selects
        /// only the blocks a row sees: a window padded to the slot's capacity computes what the bucket window computes, bit for
        /// bit. A decode step had recorded again at every 256 positions and every verify width: 25-100 ms steps, about 25 of
        /// them over four Qwen3.8 Flash Next MTP requests on an A40 (short-prompt decode 120.7 against the direct engine's 128
        /// tok/s, whose graphs read the length on the device and never record again).
        /// </summary>
        public override bool AttendsCapacityWindows(int headDim, int kvFormat)
            => ((CudaAllocator)Allocator).FlashPrefillKernels is { } flash
               && (kvFormat == GraphFormat.F16 ? flash.RunsAttention(headDim) : kvFormat == GraphFormat.Q8_0 && flash.RunsAttentionQ8(headDim));

        /// <summary>
        /// F32 and F16 caches, and q8_0 caches whose attention the flash kernels run (128 or 256 values a head, K as wide as V, the
        /// sm_80 _q8 kernels loaded) and whose rows this executor's kernels write (the prep region, set_rows and the row copies,
        /// with ggml's quantize_row_q8_0): a q8_0 cache reads half an F16 cache's bytes a step. Q4_0 stays off the graphs.
        /// </summary>
        public override bool TakesKvCacheFormat(int kvFormat, int keyDim, int valueDim)
            => kvFormat == GraphFormat.Q8_0
                ? keyDim == valueDim && ((CudaAllocator)Allocator).FlashPrefillKernels is { } flash && flash.RunsAttentionQ8(keyDim) && Kernels != null
                : base.TakesKvCacheFormat(kvFormat, keyDim, valueDim);

        public IDecodeCapture OpenDecodeCapture()
            => !DecodeCaptureDisabledForTests && Allocator is CudaAllocator cuda ? new RuntimeDecodeCapture(cuda) : null;

        /// <summary>Tests and diagnosis: decode steps run as their plans, never recorded.</summary>
        internal bool DecodeCaptureDisabledForTests { get; set; }

        /// <summary>A tensor-parallel decode step over <paramref name="ranks"/> (this executor rank 0, each a direct-CUDA executor
        /// on its own device) recorded as one graph over their devices (<see cref="RankedDecodeCapture"/>).</summary>
        public IRankedDecodeCapture OpenRankedDecodeCapture(IReadOnlyList<IDecodeCaptureExecutor> ranks)
        {
            if (ranks == null || ranks.Count < 2 || !ReferenceEquals(ranks[0], this)) return null;
            var allocators = new CudaAllocator[ranks.Count];
            var devices = new HashSet<int>();
            for (int r = 0; r < ranks.Count; r++)
            {
                if (ranks[r] is not CudaGraphExecutor { Allocator: CudaAllocator cuda } || !devices.Add(cuda.DeviceId)) return null;
                allocators[r] = cuda;
            }
            return new RankedDecodeCapture(Array.ConvertAll(allocators, a => new RuntimeDecodeCapture(a)));
        }

        /// <summary>A batched decode step records too: each sequence's attention and cache append read its own length and write
        /// row (<see cref="CudaDecodeDynParams"/>, the sequence named by the cache a launch reads or writes). Four Qwen3.8-27B
        /// conversations decoding together had run every step unrecorded: 93.4 tok/s each against the direct engine's 108.9,
        /// whose batched decode graphs replayed (one request alone: 5% faster than the engine).</summary>
        public int MaxRecordedSequences => CudaDecodeDynParams.MaxSequences;

        /// <summary>Device memory a new recording leaves free (with the pool's cached blocks): a speculating request records
        /// a step for each window and draft width, each keeping the blocks its kernels used, and Qwen3.8 Flash Next's ISTA
        /// pack with its MTP head on an A40 ran out of memory recording or launching one after a 4K prompt.</summary>
        private const long RecordingHeadroomBytes = 1L << 30;

        /// <summary>A Q6_K vocabulary head the model only multiplies: regrouped in place for the tiled int8 tensor-core
        /// product (<see cref="CudaQuantizedOps.TryTileQ6kHead"/>).</summary>
        public override bool KeepForProductsOnly(IntPtr weightKey)
            => Allocator is CudaAllocator cuda && Kernels is { } kernels && CudaQuantizedOps.TryTileQ6kHead(cuda, weightKey, kernels);

        /// <summary>Weights only a drafter reads (<see cref="MarkDrafterWeight"/>): their products take the drafter's kernels in
        /// every step (<see cref="QuantizedMatMul"/>).</summary>
        private readonly HashSet<IntPtr> _drafterWeights = new();

        public override bool MarkDrafterWeight(IGraphWeight weight)
        {
            // The key its products see (a QuantizedWeight's device cache key).
            IntPtr key = weight?.CacheKey ?? IntPtr.Zero;
            if (key == IntPtr.Zero) return false;
            _drafterWeights.Add(key);
            return true;
        }

        /// <summary>
        /// The weight's product at each row count over zeros, as a step's product of those rows runs (its route chosen by the
        /// rows, the weight's format and whether only a drafter reads it), the results discarded. A route through cuBLAS loads
        /// the kernel its heuristics pick for the shape at that kernel's first launch: the first Qwen3.8-27B DFlash2 prompt of
        /// 41 rows to write its drafter's ring waited 45 + 21 ms for the GEMM of its Q6_K V projections to launch (an RTX PRO
        /// 6000 slice; later prompts of 30-48 rows, none), inside four conversations' first tokens.
        /// </summary>
        public override bool WarmProducts(IGraphWeight weight, IReadOnlyList<int> rows)
        {
            if (weight == null || rows == null || rows.Count == 0 || Kernels == null || weight.Ne0 <= 0 || weight.Ne0 > int.MaxValue
                || weight.Ne2 > 1 || CudaGraphCapture.IsCapturing((CudaAllocator)Allocator))
                return false;
            return OnBackendThread(() =>
            {
                foreach (int count in rows)
                {
                    if (count < 1) continue;
                    using var x = new Tensor(Allocator, DType.Float32, count, weight.Ne0);
                    Ops.Fill(x, 0);
                    using Tensor product = QuantizedMatMul(weight, x);
                }
                ((CudaAllocator)Allocator).Stream.Synchronize();
                return true;
            });
        }

        public bool HasRoomToRecord()
        {
            if (Allocator is not CudaAllocator cuda) return false;
            try { return cuda.GetMemoryInfo().freeBytes + cuda.GetStats().CachedBytes >= RecordingHeadroomBytes; }
            catch (Exception) { return true; }
        }

        /// <summary>CUDA's binary kernels take same-shaped contiguous operands: a broadcast operand is gathered.</summary>
        protected override bool BroadcastsInKernels => false;

        /// <summary>
        /// Many short strided rows (a conv window's update: each channel's last width-1 columns, 6144 rows of 3 floats on
        /// Qwen3.5-0.8B) gather through the head-first kernel, a thread an element. The generic pitched copy runs a block a
        /// row: 124 us a layer, a third of that model's decode GPU time.
        /// </summary>
        protected override void CopyInto(Tensor dst, Tensor src)
        {
            if (dst.ElementType != src.ElementType && TryConvert(dst, src)) return;
            if (!TryGatherShortRows(dst, src)) base.CopyInto(dst, src);
        }

        /// <summary>The strided rotary (ts_graph_rope_ex_strided_f32): one launch where the copy out and the rotary in place took
        /// two, 36 ropes a Qwen3.8 Flash Next step.</summary>
        protected override Tensor RopeStrided(Tensor x, Tensor positions, int tokens, int heads, int d, int dims, int mode, int ctx, float[] fp)
        {
            if (Kernels == null || x.Storage is not CudaStorage || x.ElementType != DType.Float32 || positions?.Storage is not CudaStorage
                || positions.ElementType != DType.Int32 || !positions.IsContiguous() || positions.ElementCount() != (long)tokens * heads
                || fp == null || fp.Length < 6)
                return null;
            // [.., tokens, heads, d] with d contiguous; any outer dims of size one.
            int nd = x.DimensionCount;
            if (nd < 1 || x.Strides[nd - 1] != 1 || x.Sizes[nd - 1] != d) return null;
            long headStride = nd >= 2 ? x.Strides[nd - 2] : d, tokenStride = nd >= 3 ? x.Strides[nd - 3] : (long)heads * d;
            if ((nd >= 2 ? x.Sizes[nd - 2] : 1) != heads || (nd >= 3 ? x.Sizes[nd - 3] : 1) != tokens) return null;
            for (int i = 0; i < nd - 3; i++) if (x.Sizes[i] != 1) return null;
            var output = new Tensor(Allocator, DType.Float32, tokens, heads, d);
            Launch(new[] { x, positions }, output, (k, stream) => k.LaunchRopeExStrided(Ptr(x), tokenStride, headStride, heads, Ptr(positions),
                Ptr(output), tokens * heads, d, dims, mode, true, ctx, fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], stream));
            return output;
        }

        /// <summary>An F16 / F32 copy that converts (the CUDA copy op copies one type only): the source made contiguous in
        /// its own type first where it is a strided view; F32 rows into a q8_0 cache's rows (<see cref="TryRowsToQ8"/>).</summary>
        private bool TryConvert(Tensor dst, Tensor src)
        {
            if (dst.ElementType == DType.Q8_0 && src.ElementType == DType.Float32) return TryRowsToQ8(dst, src);
            bool toHalf = dst.ElementType == DType.Float16 && src.ElementType == DType.Float32;
            if (!(toHalf || (dst.ElementType == DType.Float32 && src.ElementType == DType.Float16)) || Kernels == null
                || dst.Storage is not CudaStorage || src.Storage is not CudaStorage || !dst.IsContiguous()
                || dst.ElementCount() != src.ElementCount())
                return false;
            Tensor from = src.IsContiguous() ? src : Ops.NewContiguous(src);
            try
            {
                Launch(new[] { from }, dst, (k, stream) => k.LaunchConvert(Ptr(from), Ptr(dst), dst.ElementCount(), toHalf, stream));
            }
            finally
            {
                if (!ReferenceEquals(from, src)) from.Dispose();
            }
            return true;
        }

        private static bool TryGatherShortRows(Tensor dst, Tensor src)
        {
            if (src.DimensionCount != 2 || src.ElementType != DType.Float32 || dst.ElementType != DType.Float32
                || !dst.IsContiguous() || dst.ElementCount() != src.ElementCount() || src.Strides[1] != 1
                || src.Storage is not CudaStorage from || dst.Storage is not CudaStorage to || from.DeviceId != to.DeviceId)
                return false;
            long rows = src.Sizes[0], width = src.Sizes[1], pitch = src.Strides[0];
            if (rows < 64 || width > 16 || pitch <= width || pitch > int.MaxValue)
                return false;
            long column = src.StorageOffset % pitch, start = src.StorageOffset - column;
            if (column + width > pitch || start + rows * pitch > src.Storage.ElementCount)
                return false;
            using var cache = new Tensor(new[] { rows, pitch, 1L }, new[] { pitch, 1L, 1L }, src.Storage, start);
            using Tensor result = dst.View(rows, width, 1);
            return CudaFusedOps.TryGatherCircularHeadFirst(result, cache, (int)column, (int)width, (int)pitch);
        }

        /// <summary>A verify window's recurrence writes its result into the request's verify buffer (<see cref="GatedDeltaNet"/>).</summary>
        protected override bool TakesAliasDestinations => true;

        /// <summary>The recurrence wrote its result into the leaf already (<see cref="GatedDeltaNet"/>): nothing to copy.</summary>
        protected override bool TryAlias(Tensor result, Tensor leaf, long offsetBytes)
            => ReferenceEquals(result.Storage, leaf.Storage)
               && result.StorageOffset * result.ElementType.Size() == leaf.StorageOffset * leaf.ElementType.Size() + offsetBytes;

        /// <summary>A prompt chunk's or a decode row's K/V rows into the head-first cache (F32 or F16) with the
        /// per-op path's kernel. A recorded step's write reads its first row from the step's parameters (the position) on
        /// every replay: it is taken modulo the cache's cells, which a ring needs (a sliding-window layer's 768 cells, its
        /// decode rows recorded past the first lap) and a linear cache never reaches.</summary>
        protected override bool TryWriteRows(Tensor dst, Tensor src, int first, int count)
        {
            bool circular = CudaDecodeDynParams.IsActive((CudaAllocator)Allocator);
            // Inside several sequences' attention region its sequences' writes are held and made in one launch before its
            // first attention reads a cache (FlushHeldWrites).
            if (_togetherWrites != null && TryHoldWrite(dst, src, first, count, circular)) return true;
            FlushHeldWrites();
            return WriteRows(dst, src, first, count, circular);
        }

        private sealed record HeldWrite(Tensor Src, Tensor Cache, int First, int Count, int Heads, int D, bool Circular, IntPtr Dyn);

        private List<HeldWrite> _togetherWrites;

        /// <summary>Cache writes of several sequences' attention regions made in one launch (tests check it engaged).</summary>
        internal long SequenceWriteLaunches { get; private set; }

        /// <summary>Tests: a region of several sequences' attentions writes each sequence's K and V rows on its own.</summary>
        internal bool SequenceWritesDisabledForTests { get; set; }

        /// <summary>F32 rows [heads, count, d] (unit-stride values, any head and row strides) into an F16 head-first cache, held for
        /// <see cref="FlushHeldWrites"/>; false (the write runs now) for anything else.</summary>
        private bool TryHoldWrite(Tensor dst, Tensor src, int first, int count, bool circular)
        {
            var cuda = (CudaAllocator)Allocator;
            if (SequenceWritesDisabledForTests || Kernels is not { TakesCacheRowsSequences: true } || dst.ElementType != DType.Float16
                || dst.DimensionCount is < 2 or > 3 || !dst.IsContiguous() || dst.Storage is not CudaStorage cacheStorage
                || src.Storage is not CudaStorage srcStorage || src.ElementType != DType.Float32 || src.DimensionCount < 3 || src.Strides[^1] != 1
                || count < 1)
                return false;
            for (int i = 0; i < src.DimensionCount - 3; i++)
                if (src.Sizes[i] != 1) return false;
            Tensor cache = HeadFirst(dst);
            int heads = (int)src.Sizes[^3], d = (int)src.Sizes[^1], cells = (int)cache.Sizes[1];
            if (src.Sizes[^2] != count || cache.Sizes[0] != heads || cache.Sizes[2] != d || (!circular && first + count > cells) || first < 0)
            {
                cache.Dispose();
                return false;
            }
            // Rows a host path wrote and has not uploaded go first (never inside a recording: the plain write refuses it there).
            if (cacheStorage.IsHostDirty)
            {
                if (CudaGraphCapture.IsCapturing(cuda))
                {
                    cache.Dispose();
                    return false;
                }
                cacheStorage.EnsureDeviceCurrent();
            }
            srcStorage.EnsureDeviceCurrent();
            IntPtr dyn = CudaDecodeDynParams.GetActiveDevicePtr(cuda, cacheStorage);
            _togetherWrites.Add(new HeldWrite(src.CopyRef(), cache, first, count, heads, d, circular, dyn));
            return true;
        }

        /// <summary>The held cache writes, every entry of a shape in one launch (ts_graph_cache_rows_seqs_f16); each cache row is the
        /// bits its own write makes. Four Qwen3.8-27B sequences' 8-row windows had taken four launches each an attention layer (the
        /// K and V rows packed, then each written), 0.32 of a verify step's 28 ms on an RTX PRO 4500.</summary>
        private void FlushHeldWrites()
        {
            List<HeldWrite> held = _togetherWrites;
            if (held == null || held.Count == 0) return;
            _togetherWrites = new List<HeldWrite>();
            var cuda = (CudaAllocator)Allocator;
            try
            {
                cuda.Context.MakeCurrent();
                var groups = new List<List<HeldWrite>>();
                foreach (HeldWrite w in held)
                {
                    List<HeldWrite> group = groups.Find(g => g[0].Heads == w.Heads && g[0].Count == w.Count && g[0].D == w.D
                        && g[0].Circular == w.Circular && g.Count < CudaGraphKernels.CacheRowsSequences);
                    if (group == null) groups.Add(group = new List<HeldWrite>());
                    group.Add(w);
                }
                foreach (List<HeldWrite> group in groups)
                {
                    var args = new CudaGraphKernels.CacheRowsSequencesArgs();
                    unsafe
                    {
                        for (int z = 0; z < group.Count; z++)
                        {
                            HeldWrite w = group[z];
                            args.Src[z] = (long)((CudaStorage)w.Src.Storage).DevicePtrAtElement(w.Src.StorageOffset);
                            args.Cache[z] = (long)((CudaStorage)w.Cache.Storage).DevicePtrAtElement(w.Cache.StorageOffset);
                            args.Dyn[z] = (long)w.Dyn;
                            args.HeadStride[z] = w.Src.Strides[^3];
                            args.RowStride[z] = w.Src.Strides[^2];
                            args.First[z] = w.First;
                            args.Cells[z] = (int)w.Cache.Sizes[1];
                        }
                    }
                    HeldWrite first = group[0];
                    Kernels.LaunchCacheRowsSequences(args, group.Count, first.Heads, first.Count, first.D, first.Circular, cuda.Stream.Handle);
                }
                foreach (HeldWrite w in held) ((CudaStorage)w.Cache.Storage).MarkDeviceModified();
                SequenceWriteLaunches++;
            }
            finally
            {
                foreach (HeldWrite w in held)
                {
                    w.Src.Dispose();
                    w.Cache.Dispose();
                }
            }
        }

        /// <summary>A ring's rows past its last cell (a sliding-window layer's ring cache: an F16 one had no copy that converts
        /// a strided run) in the same kernel, its cells taken modulo the ring.</summary>
        protected override bool TryWriteRingRows(Tensor dst, Tensor src, int first, int count) => WriteRows(dst, src, first, count, circular: true);

        private bool WriteRows(Tensor dst, Tensor src, int first, int count, bool circular)
        {
            if (dst.DimensionCount is < 2 or > 3 || !dst.IsContiguous()) return false;
            // q8_0 rows are never taken modulo the cells: a run past the last cell is declined (copied a run at a time), and a
            // family with sliding-window rings keeps q8_0 off this executor's graphs (StandardDecoderModel.AttentionRoutesTakeQuantizedKv).
            if (dst.ElementType == DType.Q8_0) return TryWriteQ8Rows(dst, src, null, first, count);
            using Tensor cache = HeadFirst(dst);
            // A chunk's rows may come as their permuted view (the graph no longer copies K and V before an indexed write): the
            // cache-write kernel reads [heads, rows, d] packed, so such rows are packed here first (the copy the graph made).
            using Tensor contiguous = src.IsContiguous() ? src.CopyRef() : Ops.NewContiguous(src);
            using Tensor rows = contiguous.View(src.Sizes[^3], src.Sizes[^2], src.Sizes[^1]);
            return CudaFusedOps.TryCopyHeadFirstToCache(cache, rows, first, count, (int)cache.Sizes[1], circular);
        }

        /// <summary>A head-first cache or window [heads, cells, dim] as the kernels take it: a single head's binds as
        /// [cells, dim] (a leaf's trailing unit extents are dropped), so it is viewed with its head again.</summary>
        private static Tensor HeadFirst(Tensor t) => t.DimensionCount == 2 ? t.View(1, t.Sizes[0], t.Sizes[1]) : t.CopyRef();

        /// <summary>A prompt chunk's row blocks of a packed product stay views: the gated delta net's fused input region reads
        /// its q/k/v, alpha and beta blocks strided, where each block had been copied out first (6.5 GB a 2048-row step of
        /// Qwen3.8-27B; its 4K prompt 4-11% faster on an RTX PRO 6000 slice, the same tokens). Decode-size steps keep the
        /// copies (their own measured speed).</summary>
        protected override bool ProductRowBlocksAsViews(long rows) => rows > DenseDecodeRows;

        /// <summary>The generic attention's mask as one row added to every head's scores (the scores [heads, nq * nkv], the
        /// mask their row): the mask expanded over the heads has no kernel here and went through the element-by-element host
        /// fallback (a 64-request LFM3 burst's chunks over a sliding window's cells). The same sums.</summary>
        protected override void AddAttentionMask(Tensor scores, Tensor mask)
        {
            using Tensor rows = scores.View(scores.Sizes[0], scores.Sizes[1] * scores.Sizes[2]);
            using Tensor row = mask.View(scores.Sizes[1] * scores.Sizes[2]);
            if (!CudaKernelOps.TryBinaryRowBroadcast(rows, rows, row, CudaBinaryOp.Add))
                base.AddAttentionMask(scores, mask);
        }

        /// <summary>A sink attention, after the held cache writes it may read: over one shared K / V head with an explicit mask
        /// (DeepSeek V4.1's window and selection) on the listed keys (<see cref="TryListedSinkAttention"/>), else (a drafter's sink
        /// layers, several KV heads) on the generic products.</summary>
        protected override Tensor FlashAttentionWithSinks(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale, Tensor sinks)
        {
            FlushHeldWrites();
            if (TryListedSinkAttention(q, k, v, mask, scale, sinks, out Tensor listed)) return listed;
            return base.FlashAttentionWithSinks(q, k, v, mask, scale, sinks);
        }

        /// <summary>
        /// A sink attention whose rows keep a few of many keys of one shared K / V head (an explicit mask: DeepSeek V4.1's raw window
        /// and its selection of compressed rows): each row's kept keys listed on the device (ts_graph_mask_cells, in column order),
        /// then one block a head and row over its listed keys alone, each key's mask value added, the head's sink in the softmax,
        /// all in F32 (ts_graph_sink_attn_listed: the legacy DeepSeek engine's ts_dsv4_attention_f32 arithmetic, the exact F32
        /// attention V4.1 asks for). The generic products scored every query against every key of every head and joined the sink
        /// column in copies of the whole score matrix (64 heads x a 2,048-row chunk x ~6,400 keys a layer). Nothing is read back,
        /// so a recorded step replays it. False (the generic products run) for several KV heads, a value width other than the key's,
        /// a width that is not a multiple of 32 up to 512, a mask that is not an explicit F32 one, or a module without the kernel.
        /// </summary>
        private bool TryListedSinkAttention(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale, Tensor sinks, out Tensor output)
        {
            output = null;
            CudaGraphKernels kernels = Kernels;
            if (ListedSinkAttentionDisabledForTests || kernels is not { TakesSinkAttentionListed: true } || !mask.HasTensor
                || q.DimensionCount != 3 || k.DimensionCount != 3 || v.DimensionCount != 3 || k.Sizes[0] != 1 || v.Sizes[0] != 1)
                return false;
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2], nkv = (int)k.Sizes[1];
            if (d % 32 != 0 || d > 512 || k.Sizes[2] != d || v.Sizes[2] != d || v.Sizes[1] != nkv || nq < 1
                || nq > CudaGraphKernels.SinkAttentionListedMaxRows || nkv < 1 || q.ElementType != DType.Float32 || q.Strides[2] != 1
                || k.ElementType != v.ElementType || k.ElementType is not (DType.Float16 or DType.Float32) || k.Strides[2] != 1 || v.Strides[2] != 1
                || q.Storage is not CudaStorage || k.Storage is not CudaStorage || v.Storage is not CudaStorage
                || !AllF32OnDevice(sinks) || sinks.ElementCount() != heads)
                return false;
            bool half = k.ElementType == DType.Float16;
            long kPitch = k.Strides[1], vPitch = v.Strides[1];
            // The kernel reads a lane's dims of a 512-wide row in 16-byte loads.
            long align = half ? 8 : 4;
            if (d == 512 && (kPitch % align != 0 || vPitch % align != 0 || k.StorageOffset % align != 0 || v.StorageOffset % align != 0))
                return false;
            using Tensor m = Contiguous2(mask.Tensor, nq, nkv);
            if (m == null) return false;
            using Tensor sink = sinks.IsContiguous() ? sinks.CopyRef() : Ops.NewContiguous(sinks);
            using var cells = new Tensor(Allocator, DType.Int32, (long)nq * nkv);
            using var count = new Tensor(Allocator, DType.Int32, nq);
            var result = new Tensor(Allocator, DType.Float32, nq, heads, d);
            Launch(new[] { m, q, k, v, sink }, new[] { cells, count, result }, (kn, stream) =>
            {
                if (kn.TakesMaskCellsZero && !ListedMaskReadsForTests) kn.LaunchMaskCellsZero(Ptr(m), Ptr(cells), Ptr(count), nq, nkv, stream);
                else kn.LaunchMaskCells(Ptr(m), Ptr(cells), Ptr(count), nq, nkv, stream);
                kn.LaunchSinkAttentionListed(Ptr(q), Ptr(k), Ptr(v), Ptr(m), Ptr(cells), Ptr(count), Ptr(sink), Ptr(result), nq, heads, d, nkv,
                    q.Strides[1], q.Strides[0], kPitch, vPitch, scale, half, stream);
            });
            ListedSinkAttentions++;
            output = result;
            return true;
        }

        /// <summary>Sink attentions <see cref="TryListedSinkAttention"/> served (tests, probes).</summary>
        internal long ListedSinkAttentions { get; private set; }

        /// <summary>Tests: sink attentions run on the generic products (the reference the listed kernel is held to).</summary>
        internal bool ListedSinkAttentionDisabledForTests { get; set; }

        private readonly Dictionary<long, Tensor> _normOnes = new();

        /// <summary>
        /// A layer norm's rows ((x - mean) / sqrt(var + eps), unweighted) on the direct engine's layer-norm kernel (one pass,
        /// weight ones), where the interpreter's took a row sum, a scale, a subtraction and an RMS norm: four passes over a
        /// vision tower's [patches, width] rows, twice a block.
        /// </summary>
        protected override Tensor NormRows(Tensor x, float eps)
        {
            long cols = x.Sizes[1];
            if (x.ElementType == DType.Float32 && x.IsContiguous() && cols <= int.MaxValue && x.Storage is CudaStorage)
            {
                Tensor ones;
                lock (_normOnes)
                {
                    if (!_normOnes.TryGetValue(cols, out ones))
                    {
                        ones = new Tensor(Allocator, DType.Float32, cols);
                        Ops.Fill(ones, 1f);
                        _normOnes[cols] = ones;
                    }
                }
                var result = new Tensor(Allocator, DType.Float32, x.Sizes);
                if (CudaKernelOps.TryLayerNorm(result, x, ones, null, eps)) return result;
                result.Dispose();
            }
            return base.NormRows(x, eps);
        }

        /// <summary>
        /// ggml's VISION rotary (a vision tower's q and k) as the direct engine's in-place NeoX rotary over the rows with per-row
        /// cos / sin tables (CudaFusedOps.TryNeoxRopeFlat), which the per-op Qwen-VL tower ran: one copy and one launch, where the
        /// interpreter's took a concatenation and three elementwise passes. The tables are made once for a set of positions
        /// (VisionRotaryCache: every block turns by the same, and so does the next image of a size).
        /// </summary>
        protected override Tensor RopeVision(Tensor x, int[] pos, GraphNode n, RunState run, int positionsNode)
        {
            long[] ne = Ne(x);
            int d = (int)ne[0], heads = (int)ne[1], tokens = (int)ne[2], dims = (int)n.Ip[0];
            int Ip(int i) => n.Ip.Length > i ? (int)n.Ip[i] : 0;
            float freqBase = n.Fp[0], freqScale = n.Fp[1], extFactor = n.Fp[2], attnFactor = n.Fp[3];
            if (ne[3] != 1 || 2 * dims != d || extFactor != 0f || attnFactor != 1f || pos.Length < 4L * tokens || Ip(3) + Ip(4) + Ip(5) + Ip(6) <= 0)
                return base.RopeVision(x, pos, n, run, positionsNode);
            long sections = ((long)Ip(3) << 48) | ((long)Ip(4) << 32) | ((long)Ip(5) << 16) | (long)Ip(6);
            long factors = ((long)BitConverter.SingleToInt32Bits(freqBase) << 32) ^ BitConverter.SingleToInt32Bits(freqScale);
            // Its own shape key (negative): the interpreter's tables for the same positions are [tokens, 1, d].
            var tables = VisionRotaryCache.GetOrAdd(pos, tokens, -(d | (dims << 16)), sections, factors, run, () =>
            {
                float[] angles = VisionRotaryAngles(pos, tokens, dims, Ip(3), Ip(4), Ip(5), Ip(6), freqBase, freqScale);
                var cos = new float[angles.Length];
                var sin = new float[angles.Length];
                for (long i = 0; i < angles.Length; i++)
                {
                    cos[i] = MathF.Cos(angles[i]);
                    sin[i] = MathF.Sin(angles[i]);
                }
                var cosT = new Tensor(Allocator, DType.Float32, tokens, dims);
                cosT.SetElementsAsFloat(cos);
                var sinT = new Tensor(Allocator, DType.Float32, tokens, dims);
                sinT.SetElementsAsFloat(sin);
                return (cosT, sinT);
            });
            Tensor rows = Ops.NewContiguous(x);
            if (CudaFusedOps.TryNeoxRopeFlat(rows, tables.Cos, tables.Sin, heads, tokens, d, dims)) return rows;
            rows.Dispose();
            return base.RopeVision(x, pos, n, run, positionsNode);
        }

        /// <summary>
        /// Every row over every row of the same tensors with no mask (a vision tower's block): the direct engine's vision
        /// attention (CudaFusedOps.TryVisionAttention: tensor cores where it has them for the head width, else its F32 kernel,
        /// K and V streamed through shared memory), which the per-op Qwen-VL tower ran. The generic attention materialized every
        /// head's scores in pieces: a Qwen3.5-0.8B tower's 4096-patch encode took 226 ms on an A40 where the per-op tower took 41.
        /// The rows of q, k and v are the [tokens, heads, d] rows of one tensor each (the head-major views the attention reads);
        /// false for any other layout, grouped heads or a head width without a kernel.
        /// </summary>
        private bool TryVisionSelfAttention(Tensor q, Tensor k, Tensor v, float scale, out Tensor result, bool float32 = false)
        {
            result = null;
            if (q.DimensionCount != 3 || k.DimensionCount != 3 || v.DimensionCount != 3) return false;
            long heads = q.Sizes[0], n = q.Sizes[1], d = q.Sizes[2];
            if (n < 2 || k.Sizes[0] != heads || k.Sizes[1] != n || k.Sizes[2] != d || v.Sizes[0] != heads || v.Sizes[1] != n
                || v.Sizes[2] != d || q.ElementType != DType.Float32 || k.ElementType != DType.Float32 || v.ElementType != DType.Float32
                || n * heads * d > int.MaxValue || !CudaFusedOps.HasVisionAttention(Allocator, (int)d, float32))
                return false;
            static bool TokenMajor(Tensor t, long heads, long d) => t.Strides[0] == d && t.Strides[1] == heads * d && t.Strides[2] == 1;
            if (!TokenMajor(q, heads, d) || !TokenMajor(k, heads, d) || !TokenMajor(v, heads, d)) return false;
            using Tensor qt = q.Transpose(0, 1), kt = k.Transpose(0, 1), vt = v.Transpose(0, 1);
            using Tensor qr = qt.View(n, heads * d), kr = kt.View(n, heads * d), vr = vt.View(n, heads * d);
            var output = new Tensor(Allocator, DType.Float32, n, heads, d);
            using Tensor rows = output.View(n, heads * d);
            if (!CudaFusedOps.TryVisionAttention(rows, qr, kr, vr, (int)heads, (int)n, (int)d, scale, float32))
            {
                output.Dispose();
                return false;
            }
            result = output;
            return true;
        }

        /// <summary>
        /// Attention over cache windows with the per-op path's kernels: a decode row runs the GQA decode kernel
        /// on the head-first cache in place (F32 or F16); a prompt chunk expands the window's KV heads, runs the
        /// half-operand GEMMs of the per-op prefill with the causal mask, and the softmax. Anything else (an
        /// explicit mask, an operand that is not a cache window) takes the generic path.
        /// </summary>
        protected override Tensor FlashAttention(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale,
            CacheWindow kWindow, CacheWindow vWindow, bool promptChunk)
        {
            // Writes held for several sequences' attention region are made before any attention reads a cache.
            FlushHeldWrites();
            // The vision kernel's F16 operands only where the program asked for tensor-core attention (the Qwen-VL tower): other
            // unmasked self-attention (other towers, audio encoders) keeps the arithmetic it was validated with.
            if (AttentionPrecisionRequested == GraphAttentionPrecision.TensorCores && kWindow == null && vWindow == null
                && mask.Pattern == MaskPattern.None && !mask.HasTensor && TryVisionSelfAttention(q, k, v, scale, out Tensor vision))
                return vision;
            // Where the program asked for an attention all in F32 (GraphAttentionPrecision.ExactF32: the Gemma 4 tower), the vision
            // kernel's F32 form (K and V streamed through shared memory): the generic attention materialized every head's scores
            // and their softmax, 40 of a 112 ms EmbeddingGemma 2 encode (2,304 patches, A40).
            if (AttentionPrecisionRequested == GraphAttentionPrecision.ExactF32 && kWindow == null && vWindow == null
                && mask.Pattern == MaskPattern.None && !mask.HasTensor
                && TryVisionSelfAttention(q, k, v, scale, out Tensor exactVision, float32: true))
                return exactVision;
            // Rows over K and V that are tensors, not cache windows (a block drafter's ring), with a mask tensor: its values, whatever
            // pattern an eager run reads in them (a recorded run cannot read them; the eager run had then taken the generic path,
            // 54 ms a layer of Qwen3.8-27B's drafter on an A40, the first two blocks of every request). A draft step's run on the
            // direct engine's tensor-core kernel (its proposals are verified, so its last bits need not match anything).
            if (kWindow == null && vWindow == null && mask.HasTensor && q.DimensionCount == 3 && q.Sizes[1] > 1)
            {
                if (Drafting && TryRingAttention(q, k, v, mask.Tensor, scale, out Tensor ring))
                    return ring;
                if (TryExplicitRowsOverTensors(q, k, v, mask.Tensor, scale, out Tensor plain))
                    return plain;
            }
            // A padded decode window (its unwritten tail masked) runs its pattern over the written keys only.
            bool trimmed = mask.Pattern == MaskPattern.Explicit && mask.Trimmed != MaskPattern.Explicit && mask.Keys > 0;
            // One shared K = V latent head wider than the flash kernels' heads, where the program asked for exact F32 attention
            // (GLM-5.3 Flash's MLA): a selection's decode rows and verify windows on the listed F32 kernel.
            if (TryLatentAttention(q, k, v, mask, trimmed, scale, kWindow, vWindow, out Tensor latent))
                return latent;
            if (TryLatentCausalRows(q, k, v, mask, trimmed, scale, kWindow, vWindow, promptChunk, out Tensor latentRows))
                return latentRows;
            if (q.DimensionCount == 3 && q.Sizes[1] > 1 && q.Sizes[1] <= WidestVerifyWindow
                && TryWindowRowsAsDecode(q, k, v, mask, trimmed, scale, kWindow, vWindow, out Tensor byRow))
                return byRow;
            if (mask.Pattern == MaskPattern.Explicit && !trimmed && TrySparseDecodeAttention(q, k, v, mask, scale, kWindow, vWindow, out Tensor sparse))
                return sparse;
            // An explicit mask (a sparse attention's selection over prompt or verify rows) runs on the tiled path below, its rows
            // added to each tile's scores: the generic attention would hold every head's scores of the whole chunk at once.
            bool explicitRows = mask.Pattern == MaskPattern.Explicit && !trimmed && mask.HasTensor && q.DimensionCount == 3 && q.Sizes[1] > 1;
            if (kWindow == null || vWindow == null || (mask.Pattern == MaskPattern.Explicit && !trimmed && !explicitRows) || q.ElementType != DType.Float32
                || q.DimensionCount != 3 || k.DimensionCount is < 2 or > 3 || v.DimensionCount is < 2 or > 3
                || kWindow.Cache.DimensionCount is < 2 or > 3 || vWindow.Cache.DimensionCount is < 2 or > 3
                || k.Sizes[^1] != v.Sizes[^1])
                return GenericAttention(q, k, v, mask, scale, kWindow, vWindow, promptChunk,
                    mask.Pattern == MaskPattern.Explicit && !trimmed ? "a selection's mask on a decode row" : "operands the flash kernels do not take");
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2];
            // A single KV head's window and cache bind without their head extent.
            int kvHeads = k.DimensionCount == 3 ? (int)k.Sizes[0] : 1;
            int len = trimmed ? mask.Keys : (int)k.Sizes[^2], floor = trimmed ? mask.TrimmedFloor : mask.Floor;
            using Tensor kc = HeadFirst(kWindow.Cache), vc = HeadFirst(vWindow.Cache);
            int cap = (int)kc.Sizes[1];
            using Tensor qc = q.IsContiguous() ? q.CopyRef() : Ops.NewContiguous(q);
            // A decode row over an F16 or q8_0 cache: the flash kernel split over the keys (the length read on the device when the
            // step is recorded), where the GQA decode kernels took one block a head over the whole window (200 us a layer
            // at 4K keys on Qwen3.8-27B).
            if (nq == 1 && kWindow.Start == 0 && vWindow.Start == 0 && heads % kvHeads == 0 && FlashCaches(kc, vc, d, out bool q8Row)
                && (trimmed ? mask.Trimmed : mask.Pattern) is MaskPattern.Causal or MaskPattern.None
                && ((CudaAllocator)Allocator).FlashPrefillKernels is { } decodeFlash && (q8Row ? decodeFlash.RunsAttentionQ8(d) : decodeFlash.RunsAttention(d)))
            {
                var cudaAllocator = (CudaAllocator)Allocator;
                IntPtr dyn = CudaDecodeDynParams.GetActiveDevicePtr(cudaAllocator, kc.Storage);
                // Splits from the bucket window the row's length falls in, recorded or not: a row's arithmetic must not depend
                // on whether its step was recorded (a verify window's row and the decode row at its position, a speculating
                // request and a plain one). A recorded launch holds the splits of its whole window - the slot's capacity where
                // windows span it (AttendsCapacityWindows), so one recording replays at every length - and runs the bucket's,
                // from the length it reads on the device; an unrecorded one is launched with the bucket's. A verify window's row
                // run alone (fewer keys than its last) takes its own length's, as the decode row at its position does: the
                // window's length had split the keys of rows before a bucket's end as the next bucket's (Qwen3.8-27B: 2 splits
                // at 256 keys, 4 past them), and the speculating stream rounded apart from plain decoding there.
                int windowKeys = (int)k.Sizes[^2];
                int splits = decodeFlash.Splits(heads / kvHeads, kvHeads,
                    dyn != IntPtr.Zero ? windowKeys : CudaFlashPrefillKernels.BucketKeys(windowKeys, len, DecodeWindowBucket));
                var attended = new Tensor(Allocator, DType.Float32, 1, heads, d);
                using Tensor partial = splits > 1
                    ? new Tensor(Allocator, DType.Float32, CudaFlashPrefillKernels.PartialFloats(1, heads, d, splits)) : null;
                Tensor[] written = partial == null ? new[] { attended } : new[] { attended, partial };
                Launch(new[] { qc, kc, vc }, written, (_, stream) => decodeFlash.LaunchAttention(Ptr(qc), CachePtr(kc), CachePtr(vc), cap, 1, len,
                    floor, heads, kvHeads, d, scale, splits, partial == null ? IntPtr.Zero : Ptr(partial), Ptr(attended), stream, dyn,
                    windowKeys: windowKeys, bucket: dyn != IntPtr.Zero ? DecodeWindowBucket : 0, q8: q8Row));
                return attended;
            }
            if (nq == 1)
            {
                using Tensor query = qc.View(1, heads * d);
                var result = new Tensor(Allocator, DType.Float32, 1, heads * d);
                if (CudaFusedOps.TryGqaDecodeAttention(result, query, kc, vc, heads, kvHeads, d,
                        (int)kWindow.Start + floor, len - floor, cap, false, scale))
                {
                    using (result) return result.View(1, heads, d);
                }
                result.Dispose();
                return GenericAttention(q, k, v, mask, scale, kWindow, vWindow, promptChunk, "a decode row the flash kernels decline");
            }
            if (kWindow.Start != 0 || vWindow.Start != 0 || heads % kvHeads != 0)
                return GenericAttention(q, k, v, mask, scale, kWindow, vWindow, promptChunk, "a window that does not start at the cache's first row");
            // Causal rows over an F16 or q8_0 cache: the tensor-core flash attention (K and V tiles streamed once per block of
            // 128 query rows, split over the keys when the rows are few), not the scores of every query and key.
            if (FlashCaches(kc, vc, d, out bool q8Rows) && (trimmed ? mask.Trimmed : mask.Pattern) == MaskPattern.Causal
                && ((CudaAllocator)Allocator).FlashPrefillKernels is { } flash && (q8Rows ? flash.RunsAttentionQ8(d) : flash.RunsAttention(d)))
            {
                // A marked prompt chunk's rows attend in 8 bits where they can (TryPromptAttention8: the default, or
                // --prompt-attention int8); else, and for every other row, the 16-bit kernels below.
                if (promptChunk && nq > WidestVerifyWindow && q8Rows && PromptAttention8Enabled)
                    WarnAttn8DeclinedOnce("the K/V cache is q8_0 (the 8-bit kernels read an F16 cache)");
                if (promptChunk && nq > WidestVerifyWindow && !q8Rows
                    && TryPromptAttention8(qc, kc, vc, cap, nq, len, floor, heads, kvHeads, d, scale, flash, out Tensor attended8))
                    return attended8;
                var attended = new Tensor(Allocator, DType.Float32, nq, heads, d);
                // A recorded verify window reads its length on the device (the window's rows the last nq of it), as a
                // recorded decode row does: the splits then follow the bucket window its length falls in (the launch holds its
                // whole window's).
                IntPtr dyn = CudaDecodeDynParams.GetActiveDevicePtr((CudaAllocator)Allocator, kc.Storage);
                // Rows past a verify window's are a prompt chunk's (never recorded): with --prompt-attention f32acc the prompt
                // kernels with F32 accumulation (CudaFlashPrefillKernels.LaunchPromptAttention, flash prefill v13), else the
                // 16-bit-run ones below.
                if (nq > WidestVerifyWindow && dyn == IntPtr.Zero && PromptAttention == PromptAttentionPath.F32Acc)
                {
                    var plan = flash.PromptPlan(nq * (heads / kvHeads), kvHeads, Math.Max(1, len - nq + 1 - floor));
                    long partialFloats = CudaFlashPrefillKernels.PromptPartialFloats(nq * (heads / kvHeads), kvHeads, d, plan);
                    using Tensor tailPartial = partialFloats > 0 ? new Tensor(Allocator, DType.Float32, partialFloats) : null;
                    Tensor[] promptWritten = tailPartial == null ? new[] { attended } : new[] { attended, tailPartial };
                    Launch(new[] { qc, kc, vc }, promptWritten, (_, stream) => flash.LaunchPromptAttention(Ptr(qc), CachePtr(kc), CachePtr(vc), cap,
                        nq, len, floor, heads, kvHeads, d, scale, plan, tailPartial == null ? IntPtr.Zero : Ptr(tailPartial), Ptr(attended), stream,
                        q8: q8Rows));
                    PromptAttentionF32AccLaunches++;
                    NotePromptAttentionOnce(PromptAttentionPath.F32Acc, flash);
                    return attended;
                }
                int windowKeys = (int)k.Sizes[^2];
                int splits = flash.Splits(nq * (heads / kvHeads), kvHeads, dyn != IntPtr.Zero ? windowKeys : len);
                using Tensor partial = splits > 1
                    ? new Tensor(Allocator, DType.Float32, CudaFlashPrefillKernels.PartialFloats(nq, heads, d, splits)) : null;
                Tensor[] written = partial == null ? new[] { attended } : new[] { attended, partial };
                // Rows past a verify window's are a prompt chunk's: the prompt kernels (CudaFlashPrefillKernels.LaunchAttention).
                Launch(new[] { qc, kc, vc }, written, (_, stream) => flash.LaunchAttention(Ptr(qc), CachePtr(kc), CachePtr(vc), cap, nq, len, floor,
                    heads, kvHeads, d, scale, splits, partial == null ? IntPtr.Zero : Ptr(partial), Ptr(attended), stream, dyn,
                    windowKeys: windowKeys, bucket: dyn != IntPtr.Zero ? DecodeWindowBucket : 0, prompt: nq > WidestVerifyWindow, q8: q8Rows));
                return attended;
            }
            // A recorded verify window replays at later positions, where the written length this classification read (the
            // capture's) is short: such a window runs over the whole cache window with the mask itself, which every launch
            // rewrites (the flash kernel above reads the length on the device instead). Only when recording: the window's
            // length is the step's, so a sequence batched with others would round with its neighbours' lengths.
            if (trimmed && nq > 1 && mask.HasTensor && CudaDecodeDynParams.IsActive((CudaAllocator)Allocator))
            {
                Tensor whole = mask.Tensor;
                return FlashAttention(q, k, v, new AttentionMask(MaskPattern.Explicit, 0, () => whole), scale, kWindow, vWindow, promptChunk);
            }
            int group = heads / kvHeads;
            // K and V once as F32 [kvHeads, len, d] (the cache may hold F16); the query heads of a group share
            // their KV head, so q [heads, rows, d] is [kvHeads, group * rows, d] and each product is one batch
            // per KV head (no per-head copies of the cache).
            using var kx = new Tensor(Allocator, DType.Float32, kvHeads, len, d);
            using var vx = new Tensor(Allocator, DType.Float32, kvHeads, len, d);
            // A q8_0 cache's rows as the flash kernels' values (the tiled products here are its generic attention).
            bool q8Cache = kc.ElementType == DType.Q8_0 || vc.ElementType == DType.Q8_0;
            if (q8Cache) WarnQ8Generic(explicitRows ? "prompt or verify rows under an explicit mask" : "rows the flash kernels decline");
            if (q8Cache ? !TryQ8RowsToF32(kx, kc, len) || !TryQ8RowsToF32(vx, vc, len)
                : !CudaFusedOps.TryExpandKvHeads(kx, kc, 1, len) || !CudaFusedOps.TryExpandKvHeads(vx, vc, 1, len))
                return GenericAttention(q, k, v, mask, scale, kWindow, vWindow, promptChunk, "a cache window the tiled path cannot widen");
            using Tensor kt = kx.Transpose(1, 2);
            // An F16 mask (a selection's, as GLM-5.3 Flash's pooled selection gives it) widened on the device: it had sent such
            // prompt rows to the generic attention, whose batched product over one broadcast KV head runs on the host.
            using Tensor maskTensor = explicitRows ? SelectionRows(mask.Tensor, nq, len) : null;
            if (explicitRows && maskTensor == null)
                return GenericAttention(q, k, v, mask, scale, kWindow, vWindow, promptChunk, "a mask that is not an F16 or F32 device tensor");
            var output = new Tensor(Allocator, DType.Float32, nq, heads, d);
            // Query tiles keep the scores [heads, tile, len] within ScoreBudgetBytes at any context length.
            int tile = (int)Math.Clamp(ScoreBudgetBytes / ((long)heads * len * sizeof(float)), 1, nq);
            for (int first = 0; first < nq; first += tile)
            {
                int rows = Math.Min(tile, nq - first);
                using Tensor qRows = qc.Narrow(1, first, rows);
                using Tensor qTile = rows == nq ? qc.CopyRef() : Ops.NewContiguous(qRows);
                using Tensor q3 = qTile.View(kvHeads, (long)group * rows, d);
                using var scores = new Tensor(Allocator, DType.Float32, kvHeads, (long)group * rows, len);
                if (!CudaHalfOperandGemm.TryAddmmBatch(scores, 0, scores, scale, q3, kt)) Ops.AddmmBatch(scores, 0, scores, scale, q3, kt);
                using Tensor perHead = scores.View(heads, rows, len);
                if (floor > 0)
                {
                    using Tensor below = perHead.Narrow(2, 0, Math.Min(floor, len));
                    Ops.Fill(below, float.NegativeInfinity);
                }
                if ((trimmed ? mask.Trimmed : mask.Pattern) == MaskPattern.Causal) Ops.AddCausalMask(perHead, rows, len - nq + first, float.NegativeInfinity);
                if (explicitRows)
                {
                    using Tensor maskRows = maskTensor.Narrow(0, first, rows);
                    // Every head's scores plus the rows' mask in one broadcast launch (a launch a head otherwise).
                    if (!TryBinaryBroadcast(GraphOp.Add, perHead, perHead, maskRows, new long[] { len, rows, heads, 1 }, new long[] { len, rows, 1, 1 }))
                        for (int h = 0; h < heads; h++)
                        {
                            using Tensor head = perHead.Select(0, h);
                            Ops.Add(head, head, maskRows);
                        }
                }
                Ops.Softmax(perHead, perHead);
                using var attn = new Tensor(Allocator, DType.Float32, kvHeads, (long)group * rows, d);
                if (!CudaHalfOperandGemm.TryAddmmBatch(attn, 0, attn, 1.0f, scores, vx)) Ops.AddmmBatch(attn, 0, attn, 1.0f, scores, vx);
                using Tensor attnHeads = attn.View(heads, rows, d);
                using Tensor permuted = attnHeads.Permute(1, 0, 2);
                using Tensor target = output.Narrow(0, first, rows);
                Ops.Copy(target, permuted);
            }
            return output;
        }

        /// <summary>
        /// A few rows with an explicit mask over K and V that are tensors, not cache windows (a block drafter's ring: F32
        /// [kv_heads, n, d], every slot read and the mask closing the ones outside the drafter's window): each KV head's group
        /// of query rows in one batched F32 product, the mask added over the heads in one kernel, the softmax, the product
        /// with V. The generic path repeated K and V for every query head first and ran its products from there: 50 ms a
        /// layer of Qwen3.8-27B's DFlash2 block on an A40 (a 2,080-row ring, 32 heads over 8).
        /// </summary>
        private bool TryExplicitRowsOverTensors(Tensor q, Tensor k, Tensor v, Tensor mask, float scale, out Tensor output)
        {
            output = null;
            if (Kernels == null || q.DimensionCount != 3 || k.DimensionCount != 3 || v.DimensionCount != 3 || mask == null
                || !AllF32OnDevice(q, k, v) || mask.Storage is not CudaStorage || mask.ElementType is not (DType.Float32 or DType.Float16))
                return false;
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2];
            int kvHeads = (int)k.Sizes[0], len = (int)k.Sizes[1], dv = (int)v.Sizes[2];
            if (kvHeads == 0 || heads % kvHeads != 0 || k.Sizes[2] != d || v.Sizes[0] != kvHeads || v.Sizes[1] != len
                || mask.ElementCount() != (long)nq * len || (long)heads * nq * len * sizeof(float) > ScoreBudgetBytes)
                return false;
            int group = heads / kvHeads;
            using Tensor maskRows = mask.ElementType == DType.Float32 ? Contiguous2(mask, nq, len) : new Tensor(Allocator, DType.Float32, nq, len);
            if (maskRows == null) return false;
            if (mask.ElementType == DType.Float16)
                using (Tensor half = mask.IsContiguous() ? mask.CopyRef() : Ops.NewContiguous(mask))
                using (Tensor flat = half.View(nq, len))
                    CopyInto(maskRows, flat);
            using Tensor qc = q.IsContiguous() ? q.CopyRef() : Ops.NewContiguous(q);
            using Tensor kc = k.IsContiguous() ? k.CopyRef() : Ops.NewContiguous(k);
            using Tensor vc = v.IsContiguous() ? v.CopyRef() : Ops.NewContiguous(v);
            using Tensor q3 = qc.View(kvHeads, (long)group * nq, d);
            using Tensor kt = kc.Transpose(1, 2);
            using var scores = new Tensor(Allocator, DType.Float32, kvHeads, (long)group * nq, len);
            Ops.AddmmBatch(scores, 0, scores, scale, q3, kt);
            using var masked = new Tensor(Allocator, DType.Float32, heads, nq, len);
            using (Tensor perHead = scores.View(heads, nq, len))
                if (!TryBinaryBroadcast(GraphOp.Add, masked, perHead, maskRows, new long[] { len, nq, heads, 1 }, new long[] { len, nq, 1, 1 }))
                    return false;
            Ops.Softmax(masked, masked);
            using var attn = new Tensor(Allocator, DType.Float32, kvHeads, (long)group * nq, dv);
            using (Tensor probs = masked.View(kvHeads, (long)group * nq, len))
                Ops.AddmmBatch(attn, 0, attn, 1.0f, probs, vc);
            output = new Tensor(Allocator, DType.Float32, nq, heads, dv);
            using Tensor attnHeads = attn.View(heads, nq, dv);
            using Tensor permuted = attnHeads.Permute(1, 0, 2);
            Ops.Copy(output, permuted);
            return true;
        }

        /// <summary>
        /// A draft step's rows over its block drafter's KV ring (<see cref="IGraphExecutor.Drafting"/>: K and V F32 tensors
        /// [kv_heads, n, d], every slot read and the mask closing those outside the drafter's window) on the direct engine's
        /// kernel (ts_graph_ring_attn_f16, its ts_q35_df_attn_f16 over the ring and the mask): F16 operands and F32 sums on the
        /// tensor cores, a block a KV head's 64 rows and 256 keys, then the key ranges merged in order - the same values every
        /// run. The grouped F32 products through cuBLAS took ten launches and 0.53 ms a Qwen3.8-27B DFlash2 draft step on an RTX
        /// PRO 4000. Declined (that path runs) unless the head width is 64 or 128, the ring contiguous and 16-byte aligned, the
        /// queries' rows unit-strided and the mask [rows, n] (F16 or F32) with unit-strided slots.
        /// </summary>
        private bool TryRingAttention(Tensor q, Tensor k, Tensor v, Tensor mask, float scale, out Tensor output)
        {
            output = null;
            if (RingAttentionDisabledForTests || Kernels is not { TakesRingAttention: true } || mask == null || q.DimensionCount != 3
                || k.DimensionCount != 3 || v.DimensionCount != 3 || !AllF32OnDevice(q, k, v) || mask.Storage is not CudaStorage
                || mask.ElementType is not (DType.Float32 or DType.Float16))
                return false;
            var cuda = (CudaAllocator)Allocator;
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2];
            int kvHeads = (int)k.Sizes[0], len = (int)k.Sizes[1];
            if (!CudaGraphKernels.RingAttentionTakes(d) || kvHeads < 1 || heads % kvHeads != 0 || len < 1 || k.Sizes[2] != d
                || v.Sizes[0] != kvHeads || v.Sizes[1] != len || v.Sizes[2] != d || !k.IsContiguous() || !v.IsContiguous() || q.Strides[2] != 1
                || mask.DimensionCount != 2 || mask.Sizes[0] != nq || mask.Sizes[1] != len || mask.Strides[1] != 1
                || Array.Exists(new[] { q, k, v, mask }, t => ((CudaStorage)t.Storage).DeviceId != cuda.DeviceId)
                || ((long)Ptr(k) & 15) != 0 || ((long)Ptr(v) & 15) != 0)
                return false;
            long qRow = q.Strides[1], qHead = q.Strides[0], maskRow = mask.Strides[0];
            var result = new Tensor(Allocator, DType.Float32, nq, heads, d);
            using var partial = new Tensor(Allocator, DType.Float32, CudaGraphKernels.RingAttentionPartialFloats(nq, heads, len, d));
            bool half = mask.ElementType == DType.Float16;
            Launch(new[] { q, k, v, mask }, new[] { result, partial }, (kernels, stream) => kernels.LaunchRingAttention(Ptr(q), qRow, qHead,
                Ptr(k), Ptr(v), len, Ptr(mask), half, maskRow, nq, heads, kvHeads, d, scale, Ptr(partial), Ptr(result), stream));
            RingAttentions++;
            output = result;
            return true;
        }

        /// <summary>Draft steps' ring attentions run as <see cref="TryRingAttention"/> (tests check it engaged).</summary>
        internal long RingAttentions { get; private set; }

        /// <summary>
        /// Several lanes' ring attentions (<see cref="GraphFusion.RingAttentionLanes"/>: several requests' blocks drafted in one
        /// program) in one launch and one combine: each lane as <see cref="TryRingAttention"/> runs it alone, its pointers by
        /// value, so each lane's values are its own launch's. A launch a lane had left most of the device idle: 72 blocks over a
        /// lane's 2,080-row ring, 34 us each, 20 of a four-request Qwen3.8-27B DFlash2 block's launches (RTX PRO 4500), where the
        /// direct engine's attention took every lane in one. False (the ops run) unless every lane takes the ring kernel with the
        /// same shape.
        /// </summary>
        private bool TryRingAttentionLanes(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            int lanes = ip != null && ip.Length > 0 ? (int)ip[0] : 0;
            if (RingAttentionDisabledForTests || Kernels is not { TakesRingAttentionLanes: true } || lanes < 1
                || inputs.Length != 4 * lanes || results.Length != 1 || fp == null || fp.Length < 1)
                return false;
            var cuda = (CudaAllocator)Allocator;
            float scale = fp[0];
            int heads = 0, nq = 0, d = 0, kvHeads = 0, len = 0;
            long qRow = 0, qHead = 0, maskRow = 0;
            bool half = false;
            // The operands as the attention op takes them: q, K and V [heads, rows, d] and the mask [rows, keys] (their leading
            // ones dropped).
            var views = new List<Tensor>();
            Tensor Drop(Tensor t, int rank)
            {
                while (t != null && t.DimensionCount > rank && t.Sizes[0] == 1)
                {
                    t = t.Select(0, 0);
                    views.Add(t);
                }
                return t;
            }
            var operands = new Tensor[4 * lanes];
            try
            {
                for (int j = 0; j < lanes; j++)
                {
                    Tensor q = operands[4 * j] = Drop(inputs[4 * j], 3), k = operands[4 * j + 1] = Drop(inputs[4 * j + 1], 3);
                    Tensor v = operands[4 * j + 2] = Drop(inputs[4 * j + 2], 3), mask = operands[4 * j + 3] = Drop(inputs[4 * j + 3], 2);
                    if (mask == null || q == null || k == null || v == null || q.DimensionCount != 3 || k.DimensionCount != 3 || v.DimensionCount != 3
                        || !AllF32OnDevice(q, k, v) || mask.Storage is not CudaStorage || mask.ElementType is not (DType.Float32 or DType.Float16))
                        return false;
                    int jh = (int)q.Sizes[0], jn = (int)q.Sizes[1], jd = (int)q.Sizes[2], jkv = (int)k.Sizes[0], jl = (int)k.Sizes[1];
                    if (j == 0) (heads, nq, d, kvHeads, len, qRow, qHead, maskRow, half) = (jh, jn, jd, jkv, jl, q.Strides[1], q.Strides[0], mask.Strides[0], mask.ElementType == DType.Float16);
                    if (jh != heads || jn != nq || jd != d || jkv != kvHeads || jl != len || q.Strides[1] != qRow || q.Strides[0] != qHead
                        || mask.Strides[0] != maskRow || (mask.ElementType == DType.Float16) != half
                        || !CudaGraphKernels.RingAttentionTakes(d) || kvHeads < 1 || heads % kvHeads != 0 || len < 1 || k.Sizes[2] != d
                        || v.Sizes[0] != kvHeads || v.Sizes[1] != len || v.Sizes[2] != d || !k.IsContiguous() || !v.IsContiguous() || q.Strides[2] != 1
                        || mask.DimensionCount != 2 || mask.Sizes[0] != nq || mask.Sizes[1] != len || mask.Strides[1] != 1
                        || Array.Exists(new[] { q, k, v, mask }, t => ((CudaStorage)t.Storage).DeviceId != cuda.DeviceId)
                        || ((long)Ptr(k) & 15) != 0 || ((long)Ptr(v) & 15) != 0)
                        return false;
                }
                var result = new Tensor(Allocator, DType.Float32, (long)lanes * nq, heads, d);
                using var partial = new Tensor(Allocator, DType.Float32, lanes * CudaGraphKernels.RingAttentionPartialFloats(nq, heads, len, d));
                Launch(inputs, new[] { result, partial }, (kn, stream) =>
                {
                    long laneFloats = CudaGraphKernels.RingAttentionPartialFloats(nq, heads, len, d);
                    for (int first = 0; first < lanes; first += CudaGraphKernels.RingAttentionLanesMax)
                    {
                        int count = Math.Min(CudaGraphKernels.RingAttentionLanesMax, lanes - first);
                        var args = new CudaGraphKernels.RingAttentionLanesArgs();
                        unsafe
                        {
                            for (int z = 0; z < count; z++)
                            {
                                args.Q[z] = (long)Ptr(operands[4 * (first + z)]);
                                args.K[z] = (long)Ptr(operands[4 * (first + z) + 1]);
                                args.V[z] = (long)Ptr(operands[4 * (first + z) + 2]);
                                args.Mask[z] = (long)Ptr(operands[4 * (first + z) + 3]);
                            }
                        }
                        kn.LaunchRingAttentionLanes(args, count, qRow, qHead, len, half, maskRow, nq, heads, kvHeads, d, scale,
                            Ptr(partial) + (nint)((long)first * laneFloats * sizeof(float)), Ptr(result) + (nint)((long)first * nq * heads * d * sizeof(float)), stream);
                    }
                });
                RingAttentions += lanes;
                RingAttentionLaneRegions++;
                results[0] = result;
                return true;
            }
            finally
            {
                foreach (Tensor view in views) view.Dispose();
            }
        }

        /// <summary>Lanes regions whose ring attentions ran in one launch (<see cref="TryRingAttentionLanes"/>).</summary>
        internal long RingAttentionLaneRegions { get; private set; }

        /// <summary>Tests: draft steps' ring attentions take the grouped F32 products (<see cref="TryExplicitRowsOverTensors"/>).</summary>
        internal bool RingAttentionDisabledForTests { get; set; }

        /// <summary>
        /// A verify window's rows (up to <see cref="WidestVerifyWindow"/> a sequence, causal over the cache window or a sparse
        /// attention's selection) each run as the decode row at their position: row r attends the window's keys less the
        /// nq - 1 - r after it, read on the device from the step's parameters when the step is recorded. The multi-row kernels
        /// split the keys by the window's length (the flash kernel's split share), or ran another product altogether (an F32
        /// cache, a selection), so a window row rounded apart from the decode row at its position, and speculative decoding
        /// could answer other than plain greedy at a near-tie (9-16 row windows had taken them). One launch for the rows where
        /// the flash kernels run; otherwise a launch a row, each reading its own block of the step's parameters (up to
        /// <see cref="CudaDecodeDynParams.WindowRowBlocks"/> rows).
        /// </summary>
        private bool TryWindowRowsAsDecode(Tensor q, Tensor k, Tensor v, AttentionMask mask, bool trimmed, float scale,
            CacheWindow kWindow, CacheWindow vWindow, out Tensor attended)
        {
            attended = null;
            if (kWindow == null || vWindow == null || kWindow.Start != 0 || vWindow.Start != 0 || q.ElementType != DType.Float32
                || k.DimensionCount is < 2 or > 3 || v.DimensionCount is < 2 or > 3 || k.Sizes[^1] != v.Sizes[^1])
                return false;
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2];
            int kvHeads = k.DimensionCount == 3 ? (int)k.Sizes[0] : 1;
            bool selection = mask.Pattern == MaskPattern.Explicit && !trimmed;
            int keys = trimmed ? mask.Keys : (int)k.Sizes[^2], floor = trimmed ? mask.TrimmedFloor : mask.Floor;
            if (heads % kvHeads != 0 || (selection ? !mask.HasTensor : (trimmed ? mask.Trimmed : mask.Pattern) != MaskPattern.Causal)
                || keys - (nq - 1) <= floor)
                return false;
            Tensor whole = mask.HasTensor ? mask.Tensor : null;
            if (selection && (whole == null || whole.DimensionCount != 2 || whole.Sizes[0] != nq)) return false;
            if (TryWindowRowsInOneLaunch(q, k, v, mask, selection, whole, keys, floor, scale, kWindow, vWindow, out attended))
                return true;
            if (nq > CudaDecodeDynParams.WindowRowBlocks) return false;
            var rowMasks = new List<Tensor>();
            using Tensor permuted = q.Permute(1, 0, 2);
            using Tensor byRow = Ops.NewContiguous(permuted);
            var output = new Tensor(Allocator, DType.Float32, nq, heads, d);
            bool done = false;
            try
            {
                for (int r = 0; r < nq; r++)
                {
                    int fewer = nq - 1 - r, row = r;
                    Func<Tensor> rowOf = whole == null ? null : () =>
                    {
                        Tensor t = whole.Narrow(0, row, 1);
                        rowMasks.Add(t);
                        return t;
                    };
                    // The decode row's own mask: a selection's row, or the written keys up to its position.
                    AttentionMask rowMask = selection
                        ? new AttentionMask(MaskPattern.Explicit, 0, rowOf) { KvMax = mask.KvMax }
                        : new AttentionMask(MaskPattern.Explicit, 0, rowOf, keys - fewer, MaskPattern.None, floor);
                    using Tensor qRow = byRow.Narrow(0, r, 1);
                    using Tensor q1 = qRow.View(heads, 1, d);
                    CudaDecodeDynParams.WindowRow(fewer);
                    try
                    {
                        using Tensor one = FlashAttention(q1, k, v, rowMask, scale, kWindow, vWindow, promptChunk: false);
                        using Tensor target = output.Narrow(0, r, 1);
                        using Tensor source = one.View(1, heads, d);
                        Ops.Copy(target, source);
                    }
                    finally
                    {
                        CudaDecodeDynParams.WindowRow(null);
                    }
                }
                done = true;
            }
            finally
            {
                foreach (Tensor t in rowMasks) t.Dispose();
                if (!done) output.Dispose();
            }
            attended = output;
            return true;
        }

        /// <summary>
        /// A verify window's rows on the flash kernel's row grid, where each row would run the flash kernel as a decode row
        /// (an F16 or q8_0 cache window; a selection's rows listed on the device): one launch, each row the one-row launch's
        /// arithmetic (its length, its key splits, its cells). One launch a row and a copy each had cost a 4-row window of
        /// Qwen3.8 Flash Next 0.9 ms against the engine's 0.2 (A40).
        /// </summary>
        private bool TryWindowRowsInOneLaunch(Tensor q, Tensor k, Tensor v, AttentionMask mask, bool selection, Tensor whole, int keys,
            int floor, float scale, CacheWindow kWindow, CacheWindow vWindow, out Tensor attended)
        {
            attended = null;
            var cuda = (CudaAllocator)Allocator;
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2];
            int kvHeads = k.DimensionCount == 3 ? (int)k.Sizes[0] : 1;
            int nkv = (int)k.Sizes[^2];
            if (cuda.FlashPrefillKernels is not { } flash || !flash.RunsAttention(d) || (selection && Kernels == null)) return false;
            using Tensor kc = HeadFirst(kWindow.Cache), vc = HeadFirst(vWindow.Cache);
            if (!FlashCaches(kc, vc, d, out bool q8) || (q8 && !flash.RunsAttentionQ8(d))) return false;
            using Tensor rows = selection ? Contiguous2(whole, nq, nkv) : null;
            if (selection && rows == null) return false;
            int cap = (int)kc.Sizes[1];
            // q [heads][nq][d] as its rows [nq][heads][d].
            using Tensor permuted = q.Permute(1, 0, 2);
            using Tensor qc = Ops.NewContiguous(permuted);
            IntPtr dyn = selection ? IntPtr.Zero : CudaDecodeDynParams.GetActiveDevicePtr(cuda, kc.Storage);
            // Each row runs its own length's bucket window's splits (the bucket rule on the device), as the decode row at its
            // position does: a selection's row its listed count's, the launch holding those of the selection's bound
            // (SelectionKeys); the others' length is the window's less the rows after them, the launch holding the splits of
            // the bucket window the window's length falls in (a recorded launch those of its whole window, the length read on
            // the device), the most any of its rows runs.
            int selectionKeys = selection ? SelectionKeys(mask.KvMax, nkv) : 0;
            int splits = flash.Splits(heads / kvHeads, kvHeads, selection ? selectionKeys
                : dyn != IntPtr.Zero ? nkv : CudaFlashPrefillKernels.BucketKeys(nkv, keys, DecodeWindowBucket));
            using Tensor cells = selection ? new Tensor(Allocator, DType.Int32, nq, nkv) : null;
            using Tensor count = selection ? new Tensor(Allocator, DType.Int32, nq) : null;
            if (selection)
                Launch(new[] { rows }, new[] { cells, count }, (kn, stream) => kn.LaunchMaskCells(Ptr(rows), Ptr(cells), Ptr(count), nq, nkv, stream));
            var output = new Tensor(Allocator, DType.Float32, nq, heads, d);
            using Tensor partial = splits > 1
                ? new Tensor(Allocator, DType.Float32, CudaFlashPrefillKernels.PartialFloats(nq, heads, d, splits)) : null;
            Tensor[] written = partial == null ? new[] { output } : new[] { output, partial };
            Tensor[] read = selection ? new[] { qc, kc, vc, cells, count, rows } : new[] { qc, kc, vc };
            // Inside a region of several sequences' attentions (GraphFusion.SequenceAttentions) the launch waits for the
            // region's end, which makes every sequence's in one (TrySequenceWindows); its operands stay alive until then.
            if (_together != null && !selection && flash.TakesWindowSequences)
            {
                _together.Add(new HeldWindow(qc.CopyRef(), kc.CopyRef(), vc.CopyRef(), partial?.CopyRef(), output.CopyRef(), cap, nq, keys, floor,
                    heads, kvHeads, d, scale, splits, dyn, nkv, q8));
                attended = output;
                return true;
            }
            Launch(read, written, (_, stream) => flash.LaunchDecodeRows(Ptr(qc), CachePtr(kc), CachePtr(vc), cap, nq,
                selection ? nkv : keys, selection ? 0 : floor, heads, kvHeads, d, scale, splits,
                partial == null ? IntPtr.Zero : Ptr(partial), Ptr(output), stream, dyn,
                selection ? Ptr(cells) : IntPtr.Zero, selection ? Ptr(count) : IntPtr.Zero, selection ? Ptr(rows) : IntPtr.Zero, nkv,
                windowKeys: selection ? selectionKeys : nkv, bucket: DecodeWindowBucket, q8: q8));
            attended = output;
            return true;
        }

        /// <summary>
        /// The keys a selection's launch holds splits for (<see cref="CudaFlashPrefillKernels.Splits"/>): the selection's bound
        /// <paramref name="kvMax"/> (the most cells a row keeps: a sliding window's band, a sparse attention's budget) where it has
        /// one, else the whole <paramref name="windowKeys"/>-key window, rounded up to the decode bucket. Each row runs the splits
        /// the bucket rule gives its own listed count, read on the device, as a row over a window runs its own length's.
        /// <para>The splits had come from the bound clipped to the window, and every row ran all of them. The kernel shares a row's
        /// cells among its splits, so a row summed its cells in another grouping in a smaller cache. Muse-Glimmer-30B's
        /// 2,048-key band ran 2 splits over a 256-cell capacity window where a 1,024-cell window ran 8, and the first decode step
        /// after a 200-token prompt parted by up to 0.12 in a logit (MuseGlimmerRuntimeKvTests). A verify window of 9-16 rows,
        /// whose band is classified on the host and runs the bucket rule, parted from the decode rows from position 64 on.</para>
        /// </summary>
        private int SelectionKeys(int kvMax, int windowKeys)
            => CudaFlashPrefillKernels.BucketKeys(int.MaxValue, kvMax > 0 ? kvMax : windowKeys, DecodeWindowBucket);

        /// <summary>A verify window's attention held back inside a region of several sequences' attentions: its operands (each a
        /// reference of its own) and <see cref="CudaFlashPrefillKernels.LaunchDecodeRows"/>'s arguments.</summary>
        private sealed record HeldWindow(Tensor Q, Tensor K, Tensor V, Tensor Partial, Tensor Output, int Cap, int Rows, int Len, int Floor,
            int Heads, int KvHeads, int D, float Scale, int Splits, IntPtr Dyn, int WindowKeys, bool Q8);

        private List<HeldWindow> _together;

        /// <summary>Several sequences' attentions of a layer (<see cref="GraphFusion.SequenceAttentions"/>) run their ops at the
        /// region's end, their verify windows' launches held back until it closes (<see cref="EndTogether"/>).</summary>
        protected override bool RunsTogether(GraphFusion kind)
            => kind == GraphFusion.SequenceAttentions && !SequenceWindowsDisabledForTests
               && ((CudaAllocator)Allocator).FlashPrefillKernels is { TakesWindowSequences: true };

        /// <summary>Tests: a region of several sequences' attentions launches each sequence's window on its own.</summary>
        internal bool SequenceWindowsDisabledForTests { get; set; }

        /// <summary>Regions whose sequences' verify windows ran in one launch (tests check it engaged).</summary>
        internal long SequenceWindowLaunches { get; private set; }

        protected override void BeginTogether()
        {
            _together = new List<HeldWindow>();
            _togetherWrites = new List<HeldWrite>();
        }

        /// <summary>
        /// The held verify windows, every sequence's in one window launch and one combine where they share a shape (heads, KV
        /// heads, width, cache format, rows, scale), each sequence with its own caches, length, splits and partials, so each
        /// value is its own launch's. Four Qwen3.8-27B sequences' 8-row windows had taken two launches each a layer (the window
        /// and its combine), 1.1 of a verify step's 28 ms on an RTX PRO 4500 against the direct engine's 0.4.
        /// </summary>
        protected override void EndTogether()
        {
            // The sequences' cache writes first: the held windows read them.
            try
            {
                FlushHeldWrites();
            }
            finally
            {
                _togetherWrites = null;
            }
            List<HeldWindow> held = _together;
            _together = null;
            if (held == null || held.Count == 0) return;
            var cuda = (CudaAllocator)Allocator;
            CudaFlashPrefillKernels flash = cuda.FlashPrefillKernels;
            try
            {
                foreach (HeldWindow w in held)
                {
                    foreach (Tensor t in new[] { w.Q, w.K, w.V, w.Partial, w.Output })
                        if (t != null) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                }
                cuda.Context.MakeCurrent();
                var groups = new List<List<HeldWindow>>();
                foreach (HeldWindow w in held)
                {
                    List<HeldWindow> group = groups.Find(g => g[0].Heads == w.Heads && g[0].KvHeads == w.KvHeads && g[0].D == w.D && g[0].Q8 == w.Q8
                        && g[0].Rows == w.Rows && BitConverter.SingleToInt32Bits(g[0].Scale) == BitConverter.SingleToInt32Bits(w.Scale)
                        && g.Count < CudaFlashPrefillKernels.WindowSequencesMax);
                    if (group == null) groups.Add(group = new List<HeldWindow>());
                    group.Add(w);
                }
                foreach (List<HeldWindow> group in groups)
                {
                    var sequences = new CudaFlashPrefillKernels.WindowSequence[group.Count];
                    for (int z = 0; z < group.Count; z++)
                    {
                        HeldWindow w = group[z];
                        sequences[z] = new CudaFlashPrefillKernels.WindowSequence(Ptr(w.Q), CachePtr(w.K), CachePtr(w.V), w.Cap, w.Len, w.Floor,
                            w.Splits, w.Partial == null ? IntPtr.Zero : Ptr(w.Partial), Ptr(w.Output), w.Dyn, w.WindowKeys);
                    }
                    HeldWindow first = group[0];
                    flash.LaunchDecodeWindowSequences(sequences, first.Rows, first.Heads, first.KvHeads, first.D, first.Scale, DecodeWindowBucket,
                        first.Q8, cuda.Stream.Handle);
                }
                foreach (HeldWindow w in held)
                {
                    ((CudaStorage)w.Output.Storage).MarkDeviceModified();
                    if (w.Partial != null) ((CudaStorage)w.Partial.Storage).MarkDeviceModified();
                }
                SequenceWindowLaunches++;
            }
            finally
            {
                foreach (HeldWindow w in held)
                    foreach (Tensor t in new[] { w.Q, w.K, w.V, w.Partial, w.Output })
                        t?.Dispose();
            }
        }

        /// <summary>A mask as contiguous F32 [rows, keys] on this device, or null.</summary>
        private static Tensor Contiguous2(Tensor m, int rows, int keys)
        {
            if (m == null || m.Storage is not CudaStorage || m.ElementType != DType.Float32 || m.ElementCount() != (long)rows * keys)
                return null;
            using Tensor flat = m.IsContiguous() ? m.CopyRef() : Ops.NewContiguous(m);
            return flat.View(rows, keys);
        }

        /// <summary>
        /// A decode row whose mask was computed on the device (a sparse attention's selection: QSA past its budget) over an
        /// F16 cache window: the cells the mask keeps are listed on the device and the flash kernel reads those rows alone
        /// (about the budget's 2K cells, not the whole window), the mask's values added. The list stays on the device, so a
        /// recorded step replays it with each position's selection.
        /// </summary>
        private bool TrySparseDecodeAttention(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale, CacheWindow kWindow,
            CacheWindow vWindow, out Tensor attended)
        {
            attended = null;
            var cuda = (CudaAllocator)Allocator;
            if (!mask.HasTensor || kWindow == null || vWindow == null || kWindow.Start != 0 || vWindow.Start != 0
                || q.ElementType != DType.Float32 || q.DimensionCount != 3 || q.Sizes[1] != 1 || Kernels == null
                || k.DimensionCount is < 2 or > 3 || v.DimensionCount is < 2 or > 3 || k.Sizes[^1] != v.Sizes[^1])
                return false;
            int heads = (int)q.Sizes[0], d = (int)q.Sizes[2];
            int kvHeads = k.DimensionCount == 3 ? (int)k.Sizes[0] : 1;
            int nkv = (int)k.Sizes[^2];
            if (heads % kvHeads != 0 || cuda.FlashPrefillKernels is not { } flash || !flash.RunsAttention(d)) return false;
            using Tensor kc = HeadFirst(kWindow.Cache), vc = HeadFirst(vWindow.Cache);
            if (kc.ElementType != DType.Float16 || vc.ElementType != DType.Float16 || kc.Sizes[^1] != d || vc.Sizes[^1] != d) return false;
            Tensor m = mask.Tensor;
            if (m == null || m.Storage is not CudaStorage || m.ElementType != DType.Float32 || m.Sizes[^1] != nkv) return false;
            using Tensor row = m.IsContiguous() ? m.CopyRef() : Ops.NewContiguous(m);
            int cap = (int)kc.Sizes[1];
            using Tensor qc = q.IsContiguous() ? q.CopyRef() : Ops.NewContiguous(q);
            using var cells = new Tensor(Allocator, DType.Int32, nkv);
            using var count = new Tensor(Allocator, DType.Int32, 1);
            Launch(new[] { row }, new[] { cells, count }, (kn, stream) => kn.LaunchMaskCells(Ptr(row), Ptr(cells), Ptr(count), 1, nkv, stream));
            // The splits the bucket rule gives the listed count (read on the device, so a recorded step replays each position's),
            // as a row over a window splits its own length; the launch holds those of the selection's bound (SelectionKeys).
            int selectionKeys = SelectionKeys(mask.KvMax, nkv);
            int splits = flash.Splits(heads / kvHeads, kvHeads, selectionKeys);
            var result = new Tensor(Allocator, DType.Float32, 1, heads, d);
            using Tensor partial = splits > 1 ? new Tensor(Allocator, DType.Float32, CudaFlashPrefillKernels.PartialFloats(1, heads, d, splits)) : null;
            Tensor[] written = partial == null ? new[] { result } : new[] { result, partial };
            Launch(new[] { qc, kc, vc, cells, count, row }, written, (_, stream) => flash.LaunchAttention(Ptr(qc), Ptr(kc), Ptr(vc), cap, 1, nkv, 0,
                heads, kvHeads, d, scale, splits, partial == null ? IntPtr.Zero : Ptr(partial), Ptr(result), stream, Ptr(count),
                Ptr(cells), Ptr(count), Ptr(row), windowKeys: selectionKeys, bucket: DecodeWindowBucket));
            attended = result;
            return true;
        }

        /// <summary>Most bytes of attention scores a prompt chunk holds at once (its queries run in tiles).</summary>
        private const long ScoreBudgetBytes = 256L << 20;

        private CudaGraphKernels _kernels;
        private string _kernelsMissing;

        /// <summary>The executor's kernel module in this allocator's context, or null (with the reason
        /// reported once) where its PTX is missing or stale: those ops then run on the host.</summary>
        private CudaGraphKernels Kernels
        {
            get
            {
                if (_kernels != null || _kernelsMissing != null) return _kernels;
                var cuda = (CudaAllocator)Allocator;
                cuda.Context.MakeCurrent();
                if (!CudaGraphKernels.TryCreate(out _kernels, out _kernelsMissing))
                    Console.Error.WriteLine($"WARNING: CUDA graph kernels unavailable ({_kernelsMissing}); the gated delta rule runs on the host.");
                return _kernels;
            }
        }

        /// <summary>ggml_top_k on the device (the router's selection: no read-back per layer, so a decode step can be
        /// recorded; a sparse attention's blocks: many picks over a wide row, radix-selected); the result carries no host
        /// ints.</summary>
        protected override Value TopK(Tensor x, int k, RunState run)
        {
            CudaGraphKernels kernels = Kernels;
            long cols = x.Sizes[^1], rows = x.ElementCount() / Math.Max(1, cols);
            bool wide = k > 32 || cols > CudaGraphKernels.TopKMaxColumns;
            if (kernels == null || x.Storage is not CudaStorage || !x.IsContiguous() || x.ElementType != DType.Float32
                || k < 1 || k > cols || rows > int.MaxValue || cols > int.MaxValue || (wide && k > CudaGraphKernels.TopKWideMaxPicks))
                return base.TopK(x, k, run);
            var ids = new Tensor(Allocator, DType.Int32, Sizes(stackalloc long[] { k, rows }));
            // One pick over a wide row (a greedy verify's token over Qwen3.8's 248,320 ids) in two stages over every SM: the
            // radix-selecting kernel's one block a row took 355 us of a 4-row window on an A40. The same pick.
            bool argmax = wide && k == 1;
            if (argmax)
            {
                using var part = new Tensor(Allocator, DType.Float32, Math.Max(1, CudaGraphKernels.ArgmaxPartBytes((int)rows, (int)cols) / 4));
                Launch(new[] { x }, new[] { ids, part }, (kn, stream) => kn.LaunchArgmax(Ptr(x), Ptr(ids), Ptr(part), (int)rows, (int)cols, stream));
                return new Value { Tensor = run.Keep(ids) };
            }
            // A few picks over a wide row (a draft step's ten over Qwen3.8's 151,643 draft ids) the same way: the radix-selecting
            // kernel's one block a row took 224 us of each draft step on an A40. The same picks in the same order.
            if (wide && k <= CudaGraphKernels.TopKFewMaxPicks && cols > CudaGraphKernels.ArgmaxSlice)
            {
                using var part = new Tensor(Allocator, DType.Float32, Math.Max(1, CudaGraphKernels.TopKFewPartBytes((int)rows, (int)cols, k) / 4));
                Launch(new[] { x }, new[] { ids, part }, (kn, stream) => kn.LaunchTopKFew(Ptr(x), Ptr(ids), Ptr(part), (int)rows, (int)cols, k, stream));
                return new Value { Tensor = run.Keep(ids) };
            }
            Launch(new[] { x }, ids, (kn, stream) =>
            {
                if (wide) kn.LaunchTopKWide(Ptr(x), Ptr(ids), (int)rows, (int)cols, k, stream);
                else kn.LaunchTopK(Ptr(x), Ptr(ids), (int)rows, (int)cols, k, stream);
            });
            return new Value { Tensor = run.Keep(ids) };
        }

        protected override Tensor ByteLookup(Tensor packed, Tensor table, int width, int rows)
        {
            if (Kernels is not { TakesByteLookup: true } || packed.Storage is not CudaStorage || table.Storage is not CudaStorage)
                return base.ByteLookup(packed, table, width, rows);
            var result = new Tensor(Allocator, DType.Float32, rows, width);
            try
            {
                Launch(new[] { packed, table }, result,
                    (k, stream) => k.LaunchByteLookup(Ptr(packed), Ptr(table), Ptr(result), width * rows, stream));
                return result;
            }
            catch { result.Dispose(); throw; }
        }

        /// <summary>ggml_get_rows of F32 or F16 rows (a strided view's read in place: a cache's half) by ids on the device (a
        /// top-k's selection, a recorded step's varying rows): gathered there, not read back. An F16 source's rows by ids the host
        /// knows too: the generic gather widens the whole source first (a cache of whose rows a few are moved).</summary>
        protected override Tensor GetRows(Tensor src, Value ids, RunState run)
        {
            CudaGraphKernels kernels = Kernels;
            Tensor idx = ids.Tensor;
            if (kernels == null || (ids.Ints != null && src.ElementType != DType.Float16) || idx?.Storage is not CudaStorage
                || idx.ElementType != DType.Int32 || !idx.IsContiguous() || src.Storage is not CudaStorage
                || src.ElementType is not (DType.Float32 or DType.Float16))
                return base.GetRows(src, ids, run);
            long[] na = Ne(src), ni = Ne(idx);
            long n = ni[0], batches = ni[1] * ni[2];
            if (batches != na[2] * na[3] || na[0] > int.MaxValue || na[1] > int.MaxValue || n * batches > int.MaxValue)
                return base.GetRows(src, ids, run);
            // One batch reads its rows where they are (unit-stride rows any pitch apart); several from packed rows.
            Tensor s = src;
            long pitch = na[0];
            if (batches == 1 && src.Strides[^1] == 1 && src.DimensionCount >= 2) pitch = src.Strides[^2];
            else if (!src.IsContiguous()) s = run.Keep(Ops.NewContiguous(src));
            bool half = s.ElementType == DType.Float16;
            var result = new Tensor(Allocator, DType.Float32, Sizes(stackalloc long[] { na[0], n, ni[1], ni[2] }));
            Launch(new[] { s, idx }, result, (k, stream) => k.LaunchGetRows(Ptr(s), Ptr(idx), Ptr(result), (int)na[0], (int)n, (int)na[1],
                (int)batches, pitch, half, stream));
            return result;
        }

        /// <summary>ggml_set_rows with the rows on the device (a recorded step's varying input): one block of F32 or F16
        /// rows written there; a q8_0 cache's rows quantized there (<see cref="TryWriteQ8Rows"/>).</summary>
        protected override bool TrySetRowsOnDevice(Tensor dst, Tensor src, Tensor ids)
        {
            if (dst.ElementType == DType.Q8_0)
            {
                if (ids.Storage is not CudaStorage || ids.ElementType != DType.Int32 || !ids.IsContiguous() || !dst.IsContiguous()) return false;
                long[] nq = Ne(dst), nr = Ne(src);
                if (nq[3] != 1 || nr[3] != 1 || nr[2] != nq[2] || nr[0] != nq[0] || ids.ElementCount() < nr[1] || nr[1] > int.MaxValue) return false;
                return TryWriteQ8Rows(dst, src, ids, 0, (int)nr[1]);
            }
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || ids.Storage is not CudaStorage || ids.ElementType != DType.Int32 || !ids.IsContiguous()
                || dst.Storage is not CudaStorage || dst.ElementType is not (DType.Float32 or DType.Float16) || dst.Strides[^1] != 1
                || src.Storage is not CudaStorage || src.ElementType != DType.Float32 || !src.IsContiguous())
                return false;
            long[] nd = Ne(dst), ns = Ne(src);
            // Rows of several heads ([heads, rows, d], a block drafter's KV ring): the same rows into each head's block.
            long heads = nd[2];
            if (nd[3] != 1 || ns[3] != 1 || ns[2] != heads || nd[0] != ns[0] || ids.ElementCount() < ns[1] || nd[1] > int.MaxValue
                || (heads > 1 && dst.DimensionCount < 3))
                return false;
            long pitch = dst.DimensionCount >= 2 ? dst.Strides[^2] : nd[0];
            long dstHead = heads > 1 ? dst.Strides[^3] : 0, srcHead = ns[0] * ns[1];
            int count = (int)ns[1];
            bool half = dst.ElementType == DType.Float16;
            int elementBytes = half ? 2 : 4;
            Launch(new[] { src, ids }, dst, (k, stream) =>
            {
                // Every head's rows in one launch (a block drafter's ring writes had taken a launch a KV head: 640 of a
                // Qwen3.8-27B DFlash2 lanes block's 1,022 kernels for four requests, RTX PRO 4500).
                if (heads > 1 && k.TakesSetRowsHeads && heads <= 65535)
                    k.LaunchSetRowsHeads(Ptr(src), srcHead, Ptr(ids), Ptr(dst), dstHead, (int)heads, count, (int)ns[0], pitch, (int)nd[1], half, stream);
                else
                    for (long h = 0; h < heads; h++)
                        k.LaunchSetRows(Ptr(src) + (nint)(h * srcHead * sizeof(float)), Ptr(ids), Ptr(dst) + (nint)(h * dstHead * elementBytes), count,
                            (int)ns[0], pitch, (int)nd[1], half, stream);
            });
            return true;
        }

        /// <summary>A cache tensor's device address: a q8_0 cache's element offset as the bytes of its 32-value blocks (34 each).</summary>
        private static IntPtr CachePtr(Tensor t)
        {
            if (t.ElementType != DType.Q8_0) return Ptr(t);
            if (t.StorageOffset % 32 != 0)
                throw new InvalidOperationException($"a q8_0 cache view at element {t.StorageOffset}, inside a 32-value block");
            return ((CudaStorage)t.Storage).DevicePtrAtElement(0) + (nint)(t.StorageOffset / 32 * 34);
        }

        /// <summary>Bytes of a q8_0 row of <paramref name="width"/> values.</summary>
        private static long Q8RowBytes(long width) => width / 32 * 34;

        /// <summary>K and V caches the flash kernels read: both F16, or both q8_0 (<paramref name="q8"/>: whole 32-value blocks, each
        /// head's rows in one run), with rows of <paramref name="d"/> values.</summary>
        private static bool FlashCaches(Tensor kc, Tensor vc, int d, out bool q8)
        {
            q8 = kc.ElementType == DType.Q8_0;
            if (kc.ElementType != vc.ElementType || kc.Sizes[^1] != d || vc.Sizes[^1] != d) return false;
            if (kc.ElementType == DType.Float16) return true;
            return q8 && d % 32 == 0 && kc.IsContiguous() && vc.IsContiguous() && kc.StorageOffset % 32 == 0 && vc.StorageOffset % 32 == 0;
        }

        /// <summary>
        /// F32 rows into a q8_0 cache [heads, cap, d] (or one head's [cap, d]) with ggml's quantize_row_q8_0
        /// (ts_graph_set_rows_q8_0, the prep region's bytes for the same values): src [heads, count, d] (its trailing extents; made
        /// contiguous) row i to cache row <paramref name="ids"/>[i] on the device, or <paramref name="first"/> + i without ids - a
        /// recorded step's first row re-read from the cache's dynamic block on every replay (CudaDecodeDynParams), as the F16 and
        /// F32 appends re-read it: baked at the capture, every replay at a later position rewrote the capture's rows (a speculating
        /// request's verify windows then read keys its decode rows never had, and parted from plain greedy decoding).
        /// </summary>
        private bool TryWriteQ8Rows(Tensor dst, Tensor src, Tensor ids, int first, int count)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || count < 1 || dst.Storage is not CudaStorage || src.Storage is not CudaStorage || src.ElementType != DType.Float32
                || dst.DimensionCount is < 2 or > 3 || !dst.IsContiguous() || dst.StorageOffset % 32 != 0 || src.DimensionCount < 2)
                return false;
            using Tensor cache = HeadFirst(dst);
            long heads = cache.Sizes[0], cap = cache.Sizes[1], width = cache.Sizes[2];
            long srcHeads = src.DimensionCount >= 3 ? src.Sizes[^3] : 1;
            for (int i = 0; i < src.DimensionCount - 3; i++)
                if (src.Sizes[i] != 1) return false;
            if (width % 32 != 0 || srcHeads != heads || src.Sizes[^2] != count || src.Sizes[^1] != width || cap > int.MaxValue
                || heads > ushort.MaxValue || (ids == null && (first < 0 || first + (long)count > cap)))
                return false;
            var cuda = (CudaAllocator)Allocator;
            var cacheStorage = (CudaStorage)cache.Storage;
            // The rows are written in place, every other row kept: rows a host path wrote and has not uploaded yet must reach the
            // device first, and that upload is never recorded (as the F16 append).
            if (cacheStorage.IsHostDirty && CudaGraphCapture.IsCapturing(cuda))
                throw new CudaGraphCaptureAbortedException("q8_0 KV cache append with host rows not yet on the device.");
            using Tensor whole = src.IsContiguous() ? src.CopyRef() : Ops.NewContiguous(src);
            using Tensor packed = whole.View(heads, count, width);
            long rowBytes = Q8RowBytes(width);
            Tensor[] read = ids == null ? new[] { packed } : new[] { packed, ids };
            IntPtr dyn = ids == null ? CudaDecodeDynParams.GetActiveDevicePtr(cuda, cacheStorage) : IntPtr.Zero;
            Launch(read, cache, (k, stream) => k.LaunchSetRowsQ8(Ptr(packed), width, count * width, ids == null ? IntPtr.Zero : Ptr(ids), first,
                CachePtr(cache), rowBytes, cap * rowBytes, (int)cap, (int)width, count, (int)heads, stream, dyn));
            return true;
        }

        /// <summary>A copy of F32 rows into a q8_0 view of a cache ([heads,] rows, d with whole blocks: a head-first cache's rows
        /// narrowed): each row quantized as <see cref="TryWriteQ8Rows"/> quantizes it.</summary>
        private bool TryRowsToQ8(Tensor dst, Tensor src)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || dst.Storage is not CudaStorage || src.Storage is not CudaStorage || dst.ElementCount() != src.ElementCount()
                || !dst.Sizes.SequenceEqual(src.Sizes))
                return false;
            int nd = dst.DimensionCount;
            int lead = 0;
            while (nd - lead > 3 && dst.Sizes[lead] == 1) lead++;
            if (nd - lead is < 2 or > 3 || dst.Strides[nd - 1] != 1) return false;
            long width = dst.Sizes[nd - 1], count = dst.Sizes[nd - 2], heads = nd - lead == 3 ? dst.Sizes[nd - 3] : 1;
            long rowStride = dst.Strides[nd - 2], headStride = nd - lead == 3 ? dst.Strides[nd - 3] : 0;
            if (width % 32 != 0 || rowStride % 32 != 0 || headStride % 32 != 0 || dst.StorageOffset % 32 != 0 || count < 1 || count > int.MaxValue
                || heads > ushort.MaxValue)
                return false;
            using Tensor whole = src.IsContiguous() ? src.CopyRef() : Ops.NewContiguous(src);
            using Tensor packed = whole.View(heads, count, width);
            Launch(new[] { packed }, dst, (k, stream) => k.LaunchSetRowsQ8(Ptr(packed), width, count * width, IntPtr.Zero, 0, CachePtr(dst),
                Q8RowBytes(rowStride), Q8RowBytes(headStride), (int)count, (int)width, (int)count, (int)heads, stream));
            return true;
        }

        /// <summary>Rows [0, <paramref name="rows"/>) of each head of a q8_0 cache [heads, cap, d] as F32 [heads, rows, d] in
        /// <paramref name="result"/>: the flash kernels' values (RN_F16(code * d)).</summary>
        private bool TryQ8RowsToF32(Tensor result, Tensor cache, int rows)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || cache.ElementType != DType.Q8_0 || cache.DimensionCount != 3 || !cache.IsContiguous() || cache.StorageOffset % 32 != 0
                || result.ElementType != DType.Float32 || !result.IsContiguous() || rows < 1 || rows > cache.Sizes[1]
                || result.ElementCount() != cache.Sizes[0] * rows * cache.Sizes[2] || cache.Sizes[2] % 32 != 0 || cache.Sizes[0] > ushort.MaxValue)
                return false;
            long rowBytes = Q8RowBytes(cache.Sizes[2]);
            Launch(new[] { cache }, result, (k, stream) => k.LaunchQ8ToF32(CachePtr(cache), rowBytes, cache.Sizes[1] * rowBytes, Ptr(result), rows,
                (int)cache.Sizes[0], (int)cache.Sizes[2], stream));
            return true;
        }

        /// <summary>The generic attention (the base executor's), over F32 copies of a q8_0 cache window's rows (the flash kernels'
        /// values) where K or V is one, warned once: the routes the flash kernels do not take (a selection's mask on a decode row,
        /// operands they do not read).</summary>
        private Tensor GenericAttention(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale, CacheWindow kWindow, CacheWindow vWindow,
            bool promptChunk, string reason)
        {
            if (k.ElementType != DType.Q8_0 && v.ElementType != DType.Q8_0)
                return base.FlashAttention(q, k, v, mask, scale, kWindow, vWindow, promptChunk);
            WarnQ8Generic(reason);
            using Tensor kf = Q8WindowAsF32(k, kWindow), vf = Q8WindowAsF32(v, vWindow);
            return base.FlashAttention(q, kf, vf, mask, scale, null, null, promptChunk);
        }

        /// <summary>A q8_0 cache window's rows (a KvWindow of a head-first cache) as F32 of its extents.</summary>
        private Tensor Q8WindowAsF32(Tensor view, CacheWindow window)
        {
            if (view.ElementType != DType.Q8_0) return view.CopyRef();
            if (window == null)
                throw new NotSupportedException("attention over a q8_0 K/V operand that is not a cache window");
            using Tensor cache = HeadFirst(window.Cache);
            long heads = view.DimensionCount == 3 ? view.Sizes[0] : 1, rows = view.Sizes[^2], width = view.Sizes[^1];
            if (Kernels == null || cache.Sizes[0] != heads || cache.Sizes[2] != width || window.Start + rows > cache.Sizes[1] || width % 32 != 0
                || !cache.IsContiguous() || rows > int.MaxValue)
                throw new NotSupportedException($"attention over a q8_0 cache window of {heads} x {rows} x {width} values");
            var result = new Tensor(Allocator, DType.Float32, view.Sizes);
            long rowBytes = Q8RowBytes(width);
            Launch(new[] { cache }, result, (k, stream) => k.LaunchQ8ToF32(CachePtr(cache) + (nint)(window.Start * rowBytes), rowBytes,
                cache.Sizes[1] * rowBytes, Ptr(result), (int)rows, (int)heads, (int)width, stream));
            return result;
        }

        private static int _q8GenericWarned;

        /// <summary>Attentions over a q8_0 cache that took the generic or tiled path (tests).</summary>
        internal long Q8GenericAttentions { get; private set; }

        private void WarnQ8Generic(string reason)
        {
            Q8GenericAttentions++;
            if (System.Threading.Interlocked.Exchange(ref _q8GenericWarned, 1) == 0)
                Console.Error.WriteLine($"[cuda] attention over a q8_0 KV cache took the generic path ({reason}): several times slower than its " +
                    "flash kernels; --kv-cache-dtype f16 keeps the flash path");
        }

        /// <summary>Rows of a quantized weight by device ids (a block drafter's selector codebooks): the quantized gather kernel,
        /// so the ids are never read back and a step that gathers them can be recorded.</summary>
        protected override Tensor QuantizedRows(IGraphWeight weight, long firstRow, Value ids, RunState run)
        {
            Tensor index = ids.Tensor;
            if (firstRow == 0 && weight.Ne2 <= 1 && index is { Storage: CudaStorage } && index.ElementType == DType.Int32
                && index.IsContiguous() && index.ElementCount() <= int.MaxValue)
            {
                var result = new Tensor(Allocator, DType.Float32, index.ElementCount(), weight.Ne0);
                using Tensor flat = index.View(index.ElementCount());
                if (CudaQuantizedOps.TryGetRowsQuantizedToFloat32(result, weight.CacheKey, weight.Data, weight.Format, weight.Ne0, weight.Ne1,
                        weight.Bytes, flat))
                    return result;
                result.Dispose();
            }
            return base.QuantizedRows(weight, firstRow, ids, run);
        }

        /// <summary>ggml_lightning_indexer on the device (a warp a key): a sparse attention's block scores, not read back.</summary>
        protected override Tensor LightningIndexer(Tensor q, Tensor keys, Tensor weights, Tensor mask, RunState run)
        {
            CudaGraphKernels kernels = Kernels;
            long[] nq = Ne(q), nk = Ne(keys), nm = Ne(mask);
            long d = nq[0], heads = nq[1], rows = nq[2], n = nk[2];
            if (kernels == null || d > 256 || heads * d > CudaGraphKernels.LightningIndexerMaxQ || nk[0] != d || nm[0] != n || n > int.MaxValue
                || rows > int.MaxValue || weights.ElementCount() < heads * rows
                || !AllF32OnDevice(q, keys, weights, mask))
                return base.LightningIndexer(q, keys, weights, mask, run);
            Tensor qc = q.IsContiguous() ? q : run.Keep(Ops.NewContiguous(q)), kc = keys.IsContiguous() ? keys : run.Keep(Ops.NewContiguous(keys));
            Tensor wc = weights.IsContiguous() ? weights : run.Keep(Ops.NewContiguous(weights)), mc = mask.IsContiguous() ? mask : run.Keep(Ops.NewContiguous(mask));
            int maskRows = (int)Math.Max(1, mask.ElementCount() / n);
            var result = new Tensor(Allocator, DType.Float32, rows, n);
            Launch(new[] { qc, kc, wc, mc }, result, (k, stream) => k.LaunchLightningIndexer(Ptr(qc), Ptr(kc), Ptr(wc), Ptr(mc), Ptr(result),
                (int)d, (int)heads, (int)n, (int)rows, maskRows, stream));
            return result;
        }

        /// <summary>ggml_top_k_mask on the device: the picks a device top-k made stay there.</summary>
        protected override Tensor TopKMask(Tensor mask, Value picks, Tensor score, Value blocks, Value extra, RunState run)
        {
            CudaGraphKernels kernels = Kernels;
            Tensor p = picks.Tensor, b = blocks.Tensor, e = extra.Tensor;
            bool hasBlocks = b != null || blocks.Ints != null, hasExtra = e != null || extra.Ints != null;
            if (kernels == null || !DeviceInts(p) || (hasBlocks && !DeviceInts(b)) || (hasExtra && !DeviceInts(e))
                || !AllF32OnDevice(mask) || (score != null && !AllF32OnDevice(score)))
                return base.TopKMask(mask, picks, score, blocks, extra, run);
            long nkv = Ne(mask)[0], top = Ne(p)[0], rows = p.ElementCount() / Math.Max(1, top);
            long nPick = score != null ? Ne(score)[0] : 0, cells = hasBlocks ? Ne(b)[0] : 1, nBlocks = hasBlocks ? Ne(b)[1] : 0;
            long nExtra = hasExtra ? Ne(e)[0] : 0;
            if (nkv > int.MaxValue || rows > int.MaxValue || top * cells > int.MaxValue) return base.TopKMask(mask, picks, score, blocks, extra, run);
            Tensor mc = mask.IsContiguous() ? mask : run.Keep(Ops.NewContiguous(mask));
            Tensor sc = score == null || score.IsContiguous() ? score : run.Keep(Ops.NewContiguous(score));
            int maskRows = (int)Math.Max(1, mask.ElementCount() / nkv);
            var result = new Tensor(Allocator, DType.Float32, rows, nkv);
            var inputs = new List<Tensor> { mc, p };
            foreach (Tensor t in new[] { sc, b, e }) if (t != null) inputs.Add(t);
            Launch(inputs.ToArray(), result, (k, stream) => k.LaunchTopKMask(Ptr(mc), Ptr(p), sc == null ? IntPtr.Zero : Ptr(sc),
                hasBlocks ? Ptr(b) : IntPtr.Zero, hasExtra ? Ptr(e) : IntPtr.Zero, Ptr(result), (int)rows, (int)nkv, maskRows, (int)top,
                (int)nPick, (int)cells, (int)nBlocks, (int)nExtra, stream));
            return result;
        }

        /// <summary>
        /// A hyper-connection read (<see cref="GraphFusion.HcRead"/>) as four launches: the grouped norm (with the injection
        /// logits' partial dots), the low-rank down product, its scaled silu, the up product, and the gated mix in one pass
        /// (summing the injection partials); the region's ops were about sixteen, a decode step's dominant node count on
        /// Qwen3.8 Flash Next (two reads a layer).
        /// </summary>
        private bool TryHcRead(Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || inputs.Length < 5 || ip == null || ip.Length < 3 || results.Length < 2) return false;
            Tensor x = inputs[0], gamma = inputs[1];
            int n = (int)ip[0], hc = (int)ip[1], lr = (int)ip[2];
            if (n <= 0 || hc <= 0) return false;
            long width = (long)hc * n;
            // The matrices are quantized weights, or F32 tensors [out, in] (a checkpoint keeping them unquantized).
            bool Fits(int i, long inDim, long outDim) => weights[i] != null
                ? weights[i].Ne0 == inDim && weights[i].Ne1 == outDim
                : inputs[i] is { } w && w.Storage is CudaStorage && w.ElementType == DType.Float32 && w.DimensionCount == 2
                  && w.Sizes[0] == outDim && w.Sizes[1] == inDim;
            if (!AllF32OnDevice(x, gamma) || !x.IsContiguous() || !gamma.IsContiguous() || gamma.ElementCount() != width
                || x.ElementCount() % width != 0 || !Fits(2, width, lr) || !Fits(3, width, hc) || !Fits(4, lr, width))
                return false;
            int rows = (int)(x.ElementCount() / width);
            float eps = fp != null && fp.Length > 0 ? fp[0] : 1e-6f;
            Tensor Product(int i, Tensor input)
            {
                if (weights[i] != null) return QuantizedMatMul(weights[i], input);
                Tensor w = inputs[i];
                var y = new Tensor(Allocator, DType.Float32, input.Sizes[0], w.Sizes[0]);
                DenseProduct(y, input, w);
                return y;
            }
            // A decode-size read writes the q8_1 copies its products read beside the values (the normed streams for the down and
            // injection products, the bottleneck for the up product, the mix for the next block's projections): each product
            // had quantized its input in a pass of its own, 288 launches of a 4-row window of Qwen3.8 Flash Next. The same bytes.
            bool quantize = rows <= DenseDecodeRows && n % 32 == 0 && lr % 32 == 0 && CudaQuantizedOps.Q81WarpQuantizeEnabled;
            using var xn = new Tensor(Allocator, DType.Float32, rows, width);
            Tensor xnq = quantize ? Q81Rows(rows, width) : null;
            // The injection logits (hc outputs over the whole streams) fold into the norm's pass and the mix's launch, as the
            // Qwen3.8 engines' HcPartials fold them: their own product was a split-K GEMV and its combine, 192 launches of a
            // 4-row window of Qwen3.8 Flash Next. Each row's sums run in one order whatever the row count.
            Tensor injW = hc <= 8 ? InjectionRowsF32(weights[3], inputs[3], width, hc) : null;
            // A decode-size read's norm runs in two passes over slices of 256 values (the Qwen3.8 engines' HcPartials and HcApply),
            // which also write the injection logits: one block a stream left all but rows * hc SMs idle.
            bool split = xnq != null && n % CudaGraphKernels.HcSlice == 0 && hc <= 8;
            Tensor inject = null;
            using Tensor injPart = !split && injW != null ? new Tensor(Allocator, DType.Float32, (long)rows * hc * hc) : null;
            // The region takes its inputs unread. Finish other operands first, including any view of a deferred residual.
            for (int i = 1; i < 5; i++)
                if (inputs[i] is { } operand) ReadNow(operand);
            bool fuseScatter = split || (!quantize && TakesPrefillHyperConnectionNorm(rows, n, hc));
            DeferredScatter scatter = fuseScatter && _deferredScatters.TryGetValue(x.Storage, out DeferredScatter ds) && ds.Rows == rows && ds.N == n
                && ds.Hc == hc && x.StorageOffset == ds.Output.StorageOffset && x.ElementCount() == ds.Output.ElementCount() ? ds : null;
            if (scatter == null) ReadNow(x);
            if (split)
            {
                using var partials = new Tensor(Allocator, DType.Float32, (long)rows * (width / CudaGraphKernels.HcSlice) * CudaGraphKernels.HcPartialFloats);
                if (scatter != null)
                {
                    using var consumed = scatter;
                    TakeScatter(scatter);
                    Tensor[] reads = injW == null ? new[] { scatter.Streams, scatter.Block, scatter.Inject, gamma }
                        : new[] { scatter.Streams, scatter.Block, scatter.Inject, gamma, injW };
                    Launch(reads, new[] { x, partials }, (k, stream) => k.LaunchHcPostPartials(Ptr(scatter.Streams), Ptr(scatter.Block),
                        Ptr(scatter.Inject), Ptr(x), Ptr(gamma), injW == null ? IntPtr.Zero : Ptr(injW), Ptr(partials), rows, n, hc, stream));
                    HcPostPartials++;
                }
                else
                    Launch(injW == null ? new[] { x, gamma } : new[] { x, gamma, injW }, new[] { partials },
                        (k, stream) => k.LaunchHcPartials(Ptr(x), Ptr(gamma), injW == null ? IntPtr.Zero : Ptr(injW), Ptr(partials), rows, n, hc, stream));
                inject = injW != null ? new Tensor(Allocator, DType.Float32, rows, hc) : null;
                Launch(new[] { x, gamma, partials }, inject == null ? new[] { xn, xnq } : new[] { xn, xnq, inject },
                    (k, stream) => k.LaunchHcApply(Ptr(x), Ptr(gamma), Ptr(partials), Ptr(xn), Ptr(xnq), inject == null ? IntPtr.Zero : Ptr(inject),
                        rows, n, hc, eps, stream));
            }
            else if (scatter != null)
            {
                using var consumed = scatter;
                TakeScatter(scatter);
                Tensor[] reads = injW == null ? new[] { scatter.Streams, scatter.Block, scatter.Inject, gamma }
                    : new[] { scatter.Streams, scatter.Block, scatter.Inject, gamma, injW };
                Launch(reads, injPart == null ? new[] { x, xn } : new[] { x, xn, injPart },
                    (k, stream) => k.LaunchHcScatterNorm(Ptr(scatter.Streams), Ptr(scatter.Block), Ptr(scatter.Inject), Ptr(x), Ptr(gamma), Ptr(xn),
                        injW == null ? IntPtr.Zero : Ptr(injW), injPart == null ? IntPtr.Zero : Ptr(injPart), rows, eps, stream));
                HcScatterNorms++;
            }
            else
            {
                var normOut = new List<Tensor> { xn };
                if (xnq != null) normOut.Add(xnq);
                if (injPart != null) normOut.Add(injPart);
                Launch(injW == null ? new[] { x, gamma } : new[] { x, gamma, injW }, normOut.ToArray(),
                    (k, stream) => k.LaunchHcNorm(Ptr(x), Ptr(gamma), Ptr(xn), rows, n, hc, eps, stream, xnq == null ? IntPtr.Zero : Ptr(xnq),
                        injW == null ? IntPtr.Zero : Ptr(injW), injPart == null ? IntPtr.Zero : Ptr(injPart)));
            }
            if (xnq != null) KeepQuantized(xn, width, rows, xnq);
            using Tensor lo = Product(2, xn);
            Tensor loq = quantize ? Q81Rows(rows, lr) : null;
            Launch(new[] { lo }, loq == null ? new[] { lo } : new[] { lo, loq },
                (k, stream) => k.LaunchScaleSilu(Ptr(lo), Ptr(lo), lo.ElementCount(), 1f / hc, stream, loq == null ? IntPtr.Zero : Ptr(loq)));
            if (loq != null) KeepQuantized(lo, lr, rows, loq);
            using Tensor gates = Product(4, lo);
            var mix = new Tensor(Allocator, DType.Float32, rows, n);
            Tensor mixq = quantize ? Q81Rows(rows, n) : null;
            if (injPart != null) inject = new Tensor(Allocator, DType.Float32, rows, hc);
            var mixOut = new List<Tensor> { mix };
            if (mixq != null) mixOut.Add(mixq);
            if (injPart != null) mixOut.Add(inject);
            Launch(injPart == null ? new[] { xn, gates } : new[] { xn, gates, injPart }, mixOut.ToArray(),
                (k, stream) => k.LaunchHcGateMix(Ptr(xn), Ptr(gates), Ptr(mix), rows, n, hc, stream, mixq == null ? IntPtr.Zero : Ptr(mixq),
                    injPart == null ? IntPtr.Zero : Ptr(injPart), injPart == null ? IntPtr.Zero : Ptr(inject)));
            if (mixq != null) KeepQuantized(mix, n, rows, mixq);
            results[0] = mix;
            results[1] = inject ?? Product(3, xn);
            return true;
        }

        /// <summary>A read's injection weights [hc, hc * n] as F32 on the device: a BF16 matrix widened exactly (made once, on an
        /// uncaptured step), or an F32 tensor as given; null for another format (its product then runs as a product).</summary>
        private Tensor InjectionRowsF32(IGraphWeight weight, Tensor tensor, long width, int hc)
        {
            var cuda = (CudaAllocator)Allocator;
            if (weight == null)
                return tensor is { } t && t.Storage is CudaStorage && t.ElementType == DType.Float32 && t.IsContiguous()
                    && t.ElementCount() == width * hc ? t : null;
            if (weight.CacheKey == IntPtr.Zero || weight.Bytes != width * hc * 2) return null;
            if (_narrowF32.TryGetValue(weight.CacheKey, out Tensor copy)) return copy;
            if (CudaGraphCapture.IsCapturing(cuda)
                || !CudaQuantizedOps.TryEnsureResident(cuda, weight.CacheKey, weight.Data, weight.Format, width, hc, weight.Bytes, out _, out _)
                || !CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr bf16, out int type) || type != 30)
                return null;
            return NarrowF32(cuda, weight.CacheKey, bf16, width, hc);
        }

        /// <summary>
        /// A host-served layer's selection (<see cref="GraphFusion.MoeSelect"/>) as the engines' keyed warp select, one launch
        /// where the region's ops were six (softmax, top-k, the gather, the sum, its clamp and the division): the selection
        /// resident layers' experts already take (<see cref="TryDecodeExperts"/>). 0.85 ms of a Qwen3.8 Flash Next
        /// UD-Q2_K_XL decode step on an A40 went to the ops, against the engine's 0.39.
        /// </summary>
        private bool TryMoeSelect(Tensor[] inputs, long[] ip, Tensor[] results)
        {
            var cuda = (CudaAllocator)Allocator;
            if (inputs.Length < 1 || ip == null || ip.Length < 2 || results.Length < 2) return false;
            // Another router than the softmax top K (GraphMoeRoutingParams) runs as the region's ops (the engines' keyed
            // sqrt-softplus select serves it once the region carries its bias and scale through: stage S5).
            if (ip.Length > 2) return false;
            Tensor logits = inputs[0];
            if (!AllF32OnDevice(logits) || !logits.IsContiguous()) return false;
            long experts = logits.Sizes[^1], rows = logits.ElementCount() / Math.Max(1, experts);
            int k = (int)ip[0], norm = ip[1] != 0 ? 1 : 0;
            if (experts < 1 || experts > 512 || k < 1 || k > 32 || k > experts || rows < 1 || rows > int.MaxValue) return false;
            if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing(cuda))) return false;
            Dsv4Kernels dk = MoeKernels;
            if (dk == null) return false;
            var sel = new Tensor(Allocator, DType.Int32, rows, k);
            var weights = new Tensor(Allocator, DType.Float32, rows, k, 1);
            foreach (Tensor t in new[] { logits, sel, weights }) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            dk.MoeSelect(logits, IntPtr.Zero, IntPtr.Zero, null, sel, weights, (int)experts, k, norm, 1f, (int)rows, cuda.Stream.Handle,
                Dsv4Kernels.RouterSoftmax, keys: true);
            ((CudaStorage)sel.Storage).MarkDeviceModified();
            ((CudaStorage)weights.Storage).MarkDeviceModified();
            // The device router always produces in-range IDs for this expert count, even on a non-finite softmax row.
            // Both decode GEMV and the opt-in prefill planner need that provenance before accepting device IDs.
            if ((DeviceNvfp4Experts && rows * k <= cuda.Nvfp4MatvecRows) || DeviceNvfp4Prefill)
                _nvfp4SelectionExperts.Add(sel.Storage, (int)experts);
            results[0] = sel;
            results[1] = weights;
            MoeSelectRegions++;
            return true;
        }

        /// <summary>Selections run as <see cref="TryMoeSelect"/> (tests check the region engaged).</summary>
        internal long MoeSelectRegions { get; private set; }

        /// <summary>
        /// A QSA layer's selection and attention (<see cref="GraphFusion.QsaAttention"/>) as the direct engine's kernels on the
        /// runtime's selection: the blocks scored against their pooled keys where the indexer cache holds them (the lightning
        /// indexer's arithmetic, so the same scores), each row's cells listed on the device (the cells the region's top-k, top-k
        /// mask and mask listing give, in their order), and the listed cells alone attended. Decode rows and verify windows
        /// (up to <see cref="CudaDecodeDynParams.WindowRowBlocks"/> rows) run the flash kernel over the cells as the region's
        /// ops run it (<see cref="TrySparseDecodeAttention"/>, <see cref="TryWindowRowsInOneLaunch"/>: the same splits and
        /// cells, no mask values added where the kept ones were all 0), so they answer bit for bit as before. A prompt chunk's
        /// rows run ts_graph_qsa_attn_mma_f16_d256 over at most the budget's cells each, where the ops widened K and V of the
        /// whole window to F32 and scored every row against all of it under the mask (about 8x the work at 16K, and out of
        /// memory on a second 16K prompt); F16 products, so its rows round apart from the ops' within F16 tolerance. Every
        /// launch reads the rows' positions on the device and sizes its grid by the window, so a recorded step replays.
        /// Declined (the ops run) unless the caches are F16 and 256 wide, the sm_80 kernels are loaded, and a prompt's query
        /// heads per KV head fit the mma tile.
        /// </summary>
        private bool TryQsaAttention(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            var cuda = (CudaAllocator)Allocator;
            CudaGraphKernels kernels = Kernels;
            if (kernels is not { TakesQsaAttention: true } || inputs.Length < 6 || ip == null || ip.Length < 9 || fp == null || fp.Length < 2
                || results.Length < 1 || cuda.FlashPrefillKernels is not { } flash)
                return false;
            Tensor query = inputs[0], indexCache = inputs[1], q = inputs[2], rows = inputs[5];
            int ratio = (int)ip[0], picks = (int)ip[1], window = (int)ip[2], idxDim = (int)ip[3], idxHeads = (int)ip[4];
            int heads = (int)ip[5], kvHeads = (int)ip[6], d = (int)ip[7], kvMax = (int)ip[8];
            float scale = fp[0], weight = fp[1];
            if (!DeviceInts(rows) || !AllF32OnDevice(query, q) || !query.IsContiguous() || !q.IsContiguous()) return false;
            long n = rows.ElementCount();
            // The kernels' grids take the rows on y (at most 65,535).
            if (n < 1 || n > ushort.MaxValue || ratio < 1 || picks < 1 || window < 1 || kvHeads < 1 || heads % kvHeads != 0
                || d != CudaGraphKernels.QsaAttentionHeadDim || !flash.RunsAttention(d) || idxDim < 1 || idxDim > 256
                || (long)idxHeads * idxDim > CudaGraphKernels.LightningIndexerMaxQ
                || query.ElementCount() != n * idxHeads * idxDim || q.ElementCount() != n * heads * d)
                return false;
            if (indexCache.Storage is not CudaStorage || indexCache.ElementType != DType.Float16 || !indexCache.IsContiguous()
                || indexCache.ElementCount() % (2L * idxDim) != 0 || indexCache.ElementCount() / (2L * idxDim) < window)
                return false;
            using Tensor kc = HeadFirst(inputs[3]), vc = HeadFirst(inputs[4]);
            if (kc.Storage is not CudaStorage || vc.Storage is not CudaStorage || kc.ElementType != DType.Float16 || vc.ElementType != DType.Float16
                || !kc.IsContiguous() || !vc.IsContiguous() || kc.DimensionCount != 3 || vc.DimensionCount != 3 || kc.Sizes[0] != kvHeads
                || vc.Sizes[0] != kvHeads || kc.Sizes[2] != d || vc.Sizes[2] != d || kc.Sizes[1] != vc.Sizes[1] || kc.Sizes[1] < window
                || kc.Sizes[1] > int.MaxValue)
                return false;
            int count = (int)n, group = heads / kvHeads, cap = (int)kc.Sizes[1];
            bool prompt = count > CudaDecodeDynParams.WindowRowBlocks;
            // The mma kernel's vector loads: 16-byte aligned queries and cache rows.
            if (prompt && (group > CudaGraphKernels.QsaAttentionMaxGroup || ((long)Ptr(q) & 15) != 0 || ((long)Ptr(kc) & 15) != 0
                || ((long)Ptr(vc) & 15) != 0))
                return false;
            int pools = (window + ratio - 1) / ratio, stride = CudaGraphKernels.QsaCellStride(picks, ratio);
            using var scores = new Tensor(Allocator, DType.Float32, count, pools);
            using var cells = new Tensor(Allocator, DType.Int32, count, stride);
            using var cellCount = new Tensor(Allocator, DType.Int32, count);
            // The indexer cache's [raw | pooled] rows, 2 idxDim halves apart: the kernel reads each block's pooled half.
            Launch(new[] { query, indexCache, rows }, scores, (k, stream) =>
            {
                if (prompt && TiledQsaPrefillScores && k.TryLaunchQsaTiledScores(Ptr(query), Ptr(indexCache), 2L * idxDim, Ptr(rows),
                    Ptr(scores), weight, idxDim, idxHeads, count, pools, ratio, stream, WideQsaPrefillTiles))
                    QsaTiledScoreRegions++;
                else
                    k.LaunchQsaScores(Ptr(query), Ptr(indexCache), 2L * idxDim, Ptr(rows), Ptr(scores), weight, idxDim, idxHeads,
                        count, pools, ratio, stream);
            });
            Launch(new[] { scores, rows }, new[] { cells, cellCount }, (k, stream) =>
            {
                if (prompt && ExactQsaPrefillTopK && k.TryLaunchQsaExactTopK(Ptr(scores), Ptr(rows), Ptr(cells), Ptr(cellCount), count,
                    pools, window, ratio, picks, stride, stream))
                    QsaExactTopKRegions++;
                else
                    k.LaunchQsaSelect(Ptr(scores), Ptr(rows), Ptr(cells), Ptr(cellCount), count, pools, ratio, picks, stride, stream);
            });
            var output = new Tensor(Allocator, DType.Float32, count, heads, d);
            if (prompt)
            {
                Launch(new[] { q, kc, vc, cells, cellCount }, output, (k, stream) =>
                {
                    if (PairedQsaPrefill && k.TryLaunchQsaPairAttention(Ptr(q), Ptr(kc), Ptr(vc), Ptr(cells), Ptr(cellCount),
                        Ptr(output), cap, count, heads, kvHeads, scale, stride, ratio, stream))
                        QsaPairAttentionRegions++;
                    else
                    {
                        bool coalesced = CoalescedQsaPrefill && k.TakesQsaCoalescedAttention && count >= 32 && group == 8;
                        k.LaunchQsaAttention(Ptr(q), Ptr(kc), Ptr(vc), Ptr(cells), Ptr(cellCount), Ptr(output), cap, count, heads,
                            kvHeads, scale, stride, stream, coalesced);
                        if (coalesced) QsaCoalescedAttentionRegions++;
                    }
                });
            }
            else
            {
                // The splits the ops' flash path takes: the bucket rule over each row's listed count, the launch holding those
                // of the selection's bound.
                int selectionKeys = SelectionKeys(kvMax, window);
                int splits = flash.Splits(group, kvHeads, selectionKeys);
                using Tensor partial = splits > 1
                    ? new Tensor(Allocator, DType.Float32, CudaFlashPrefillKernels.PartialFloats(count, heads, d, splits)) : null;
                Tensor[] written = partial == null ? new[] { output } : new[] { output, partial };
                IntPtr partialPtr = partial == null ? IntPtr.Zero : Ptr(partial);
                Launch(new[] { q, kc, vc, cells, cellCount }, written, (_, stream) =>
                {
                    if (count == 1)
                        flash.LaunchAttention(Ptr(q), Ptr(kc), Ptr(vc), cap, 1, window, 0, heads, kvHeads, d, scale, splits, partialPtr,
                            Ptr(output), stream, Ptr(cellCount), Ptr(cells), Ptr(cellCount), windowKeys: selectionKeys, bucket: DecodeWindowBucket);
                    else
                        flash.LaunchDecodeRows(Ptr(q), Ptr(kc), Ptr(vc), cap, count, window, 0, heads, kvHeads, d, scale, splits, partialPtr,
                            Ptr(output), stream, IntPtr.Zero, Ptr(cells), Ptr(cellCount), IntPtr.Zero, stride, windowKeys: selectionKeys,
                            bucket: DecodeWindowBucket);
                });
            }
            results[0] = output;
            QsaAttentionRegions++;
            return true;
        }

        /// <summary>QSA selections and attentions run as <see cref="TryQsaAttention"/> (tests check the region engaged).</summary>
        internal long QsaAttentionRegions { get; private set; }

        internal bool PairedQsaPrefill { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_QSA_PREFILL_PAIR") == "1";

        internal bool CoalescedQsaPrefill { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_QSA_PREFILL_COALESCED_KV") != "0";

        internal bool ExactQsaPrefillTopK { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_QSA_PREFILL_TOP_K") == "1";

        internal bool TiledQsaPrefillScores { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_QSA_PREFILL_TILED_SCORES") != "0";

        internal bool WideQsaPrefillTiles { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_QSA_PREFILL_WIDE_TILES") != "0";

        internal long QsaPairAttentionRegions { get; private set; }
        internal long QsaCoalescedAttentionRegions { get; private set; }

        internal long QsaExactTopKRegions { get; private set; }

        internal long QsaTiledScoreRegions { get; private set; }

        /// <summary>
        /// A QSA layer's indexer keys (<see cref="GraphFusion.QsaKeys"/>) in one launch (ts_graph_qsa_store_pool_f32): each row's
        /// raw key into its cache row, and each block a row completes pooled into the block's last row with the ops' own
        /// arithmetic (the sum, the scale, ts_rmsnorm_f32's weighted norm, the strided rotary, the same F16 roundings), so the
        /// cache holds the ops' bytes. The ops took about a dozen launches a layer and step and pooled a decode step's last
        /// complete block again whether or not the row completed one. Positions are read on the device, so a recorded step
        /// replays. Declined (the ops run) unless the cache is F16 and the norm weight a plain F32 vector.
        /// </summary>
        private bool TryQsaKeys(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || inputs.Length < 5 || ip == null || ip.Length < 6 || fp == null || fp.Length < 8 || results.Length < 1)
                return false;
            Tensor raw = inputs[0], cache = inputs[1], rows = inputs[2], norm = inputs[3], table = inputs[4];
            if (!DeviceInts(rows) || !DeviceInts(table) || !AllF32OnDevice(raw, norm) || !raw.IsContiguous() || !norm.IsContiguous()
                || cache.Storage is not CudaStorage || cache.ElementType != DType.Float16 || !cache.IsContiguous())
                return false;
            int d = (int)ip[0], ratio = (int)ip[1];
            long count = rows.ElementCount(), n = table.ElementCount();
            if (d < 1 || ratio < 1 || count < 1 || count > int.MaxValue || n < 1 || n > int.MaxValue || raw.ElementCount() != count * d
                || norm.ElementCount() != d || (long)d * sizeof(float) > 48 * 1024 || cache.ElementCount() % (2L * d) != 0)
                return false;
            Launch(new[] { raw, rows, norm, table }, cache, (k, stream) => k.LaunchQsaStorePool(Ptr(raw), Ptr(cache), Ptr(rows), Ptr(norm), Ptr(table),
                d, ratio, (int)count, ip[2] != 0, (int)n, fp[0], fp[1], (int)ip[3], (int)ip[4], (int)ip[5], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7],
                stream));
            // The pooled write's value: the cache (a reference of its own, released with the step).
            results[0] = cache.CopyRef();
            QsaKeysRegions++;
            return true;
        }

        /// <summary>QSA keys written and pooled as <see cref="TryQsaKeys"/> (tests check the region engaged).</summary>
        internal long QsaKeysRegions { get; private set; }

        /// <summary>
        /// GLM-5.3 Flash's pool keys at selection (<see cref="GraphFusion.SoftmaxGatedPoolKeys"/>) in one launch
        /// (ts_graph_pool_keys_softmax_gated4_f32: a thread a pool's channel, its four members' [key | gate] read from their cache
        /// rows) with the region's ops' arithmetic on this executor, so the keys are the ops' bits. The ops gathered every member,
        /// moved the keys and gates slot-major and ran the add, the softmax, the products and the sum as launches over every
        /// pool's four values, ts_softmax_f32 and ts_graph_sum_rows_f32 a 256-thread block each (S6's depth profile: 13.6 ms of
        /// a 50 ms decode step at 8K keys, against the legacy engine's fused 0.3 ms). The members are read on the device, so a
        /// recorded step replays. Declined (the ops run) unless the pools have four members, the cache is F16 or F32 rows and
        /// the embedding a plain F32 [R, d].
        /// </summary>
        private bool TrySoftmaxGatedPoolKeys(Tensor[] inputs, long[] ip, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels is not { TakesSoftmaxGatedPoolKeys: true } || inputs.Length < 3 || ip == null || ip.Length < 4 || results.Length < 1)
                return false;
            Tensor cache = inputs[0], members = inputs[1], ape = inputs[2];
            long d = ip[0], ratio = ip[1], pools = ip[2], rowWidth = ip[3];
            if (ratio != CudaGraphKernels.SoftmaxGatedPoolRatio || d < 1 || pools < 1 || rowWidth < 2 * d || pools * d > int.MaxValue
                || !DeviceInts(members) || members.ElementCount() != ratio * pools
                || ape == null || ape.Storage is not CudaStorage || ape.ElementType != DType.Float32 || !ape.IsContiguous()
                || ape.ElementCount() != ratio * d
                || cache?.Storage is not CudaStorage || !cache.IsContiguous() || cache.ElementType is not (DType.Float16 or DType.Float32)
                || cache.ElementCount() % rowWidth != 0)
                return false;
            ReadNow(cache);
            ReadNow(members);
            ReadNow(ape);
            var keys = new Tensor(Allocator, DType.Float32, pools, 1, d);
            bool half = cache.ElementType == DType.Float16;
            Launch(new[] { cache, members, ape }, keys, (k, stream) => k.LaunchSoftmaxGatedPoolKeys(Ptr(cache), Ptr(members), Ptr(ape),
                Ptr(keys), (int)d, (int)pools, rowWidth, half, stream));
            results[0] = keys;
            SoftmaxGatedPoolKeyRegions++;
            return true;
        }

        /// <summary>Pool keys made as <see cref="TrySoftmaxGatedPoolKeys"/> (tests check the region engaged).</summary>
        internal long SoftmaxGatedPoolKeyRegions { get; private set; }

        /// <summary>
        /// A Sinkhorn hyper-connection site's read whose block takes its own pre gate (<see cref="GraphFusion.SinkhornHcRead"/>,
        /// GLM-5.3 Flash) on the two kernels the deleted direct-CUDA GLM engine ran for it (ts_dsv4_hc_mix_partials_f32, each mix's
        /// partial products with the site's fn - Q8_0 blocks or F32, dequantized against the F32 streams - and the streams'
        /// partial sum of squares a 512-value slice; ts_dsv4_hc_pre_finish_f32, per row the mixes from the partials in slice
        /// order times the streams' inverse RMS, the gates and the Sinkhorn mix, the streams collapsed by the pre gate and RMS
        /// normed with the block's weight), in place of the ops' eleven launches (the streams' norm, their q8_1 copy, the mixes'
        /// q8_1 product, five elementwise ops, the gates' kernel, the collapse and the block's norm; S6b's profile: 48 against the
        /// legacy's 29 us a site, 90 sites a decode step). The legacy engine's arithmetic, not the ops': the mixes are F32 products
        /// of the unnormed streams scaled after (the ops' q8_1 product of the normed streams rounds the activations to 8 bits),
        /// as direct CUDA's MLA rows take the legacy's (D38). Each row's sums run in one order whatever the row count, so a verify
        /// row is the decode row at its position. Declined (the ops run) unless hc = 4 with 24 mixes, the streams' width is a
        /// multiple of the 512-value slice, fn is resident in Q8_0 blocks (or an F32 [24, hc · n] tensor) and the rest plain F32.
        /// </summary>
        private bool TrySinkhornHcRead(Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
        {
            if (HcReadRegionDisabledForTests || inputs.Length < 5 || ip == null || ip.Length < 3 || fp == null || fp.Length < 2 || results.Length < 3)
                return false;
            long n = ip[0];
            int hc = (int)ip[1], iters = (int)ip[2];
            long flat = hc * n;
            Tensor x = inputs[0], scale = inputs[2], baseW = inputs[3], norm = inputs[4];
            if (hc != 4 || iters < 1 || n < 1 || flat % Dsv4Kernels.HcSlice != 0 || flat > int.MaxValue
                || !AllF32OnDevice(x, scale, baseW, norm) || !Contiguous(x, scale, baseW, norm)
                || x.ElementCount() % flat != 0 || scale.ElementCount() < 3 || baseW.ElementCount() != 24 || norm.ElementCount() != n)
                return false;
            long rows = x.ElementCount() / flat;
            if (rows < 1 || rows > int.MaxValue) return false;
            var cuda = (CudaAllocator)Allocator;
            IntPtr fn;
            int wtype;
            Tensor fnTensor = null;
            if (weights[1] is IGraphWeight w)
            {
                if (w.Format != 8 || w.Ne0 != flat || w.Ne1 != 24 || w.Ne2 > 1 || w.CacheKey == IntPtr.Zero) return false;
                if (!CudaGraphCapture.IsCapturing(cuda))
                    CudaQuantizedOps.TryEnsureResident(cuda, w.CacheKey, w.Data, w.Format, w.Ne0, w.Ne1, w.Bytes, out _, out _);
                if (!CudaQuantizedOps.TryGetResidentDevicePtr(cuda, w.CacheKey, out fn, out wtype) || wtype != 8) return false;
            }
            else if (inputs[1] is { } t && t.Storage is CudaStorage && t.ElementType == DType.Float32 && t.IsContiguous()
                && t.ElementCount() == 24 * flat && t.Sizes[^1] == flat)
            {
                fnTensor = t;
                fn = IntPtr.Zero;
                wtype = 0;
            }
            else return false;
            Dsv4Kernels dk = DeepSeekKernels;
            if (dk == null) return false;
            for (int i = 0; i < 5; i++)
                if (inputs[i] is { } operand) ReadNow(operand);
            int slices = (int)(flat / Dsv4Kernels.HcSlice);
            var cur = new Tensor(Allocator, DType.Float32, rows, n);
            var post = new Tensor(Allocator, DType.Float32, rows, hc);
            var comb = new Tensor(Allocator, DType.Float32, rows, hc, hc);
            using var pre = new Tensor(Allocator, DType.Float32, rows, hc);
            using var partials = new Tensor(Allocator, DType.Float32, rows * slices * Dsv4Kernels.HcPartialFloats);
            Tensor[] reads = fnTensor == null ? new[] { x, scale, baseW, norm } : new[] { x, scale, baseW, norm, fnTensor };
            LaunchDsv4(reads, new[] { partials, pre, post, comb, cur }, (k, stream) =>
            {
                IntPtr fnPtr = fnTensor != null ? Ptr(fnTensor) : fn;
                k.HcMixPartials(x, fnPtr, wtype, partials, (int)flat, (int)rows, stream);
                k.HcPreFinish(partials, slices, x, Ptr(scale), Ptr(baseW), Ptr(norm), pre, post, comb, null, false, null, cur, (int)n, (int)rows,
                    iters, fp[1], fp[0], stream);
            }, dk);
            results[0] = cur;
            results[1] = post;
            results[2] = comb;
            HcReadRegions++;
            return true;
        }

        /// <summary>
        /// GLM-5.3 Flash's KDA log decay (<see cref="GraphFusion.KdaDecay"/>: lb · sigmoid(-((f + dt) · a))) in one launch
        /// (ts_graph_kda_decay_f32) with the five ops' arithmetic, so the decay is their bits: the bias add, the per-head product,
        /// the negation, the sigmoid and the scale had taken five launches a KDA layer and step (S6b's profile: 6.6 us).
        /// Declined (the ops run) unless every operand is a plain F32 tensor of the region's widths.
        /// </summary>
        private bool TryKdaDecay(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels is not { TakesKdaDecay: true } || inputs.Length < 3 || ip == null || ip.Length < 2 || fp == null || fp.Length < 1
                || results.Length < 1)
                return false;
            Tensor f = inputs[0], dt = inputs[1], a = inputs[2];
            long d = ip[0], heads = ip[1], width = d * heads;
            if (d < 1 || heads < 1 || !AllF32OnDevice(f, dt, a) || !Contiguous(f, dt, a) || dt.ElementCount() != width
                || a.ElementCount() != heads || f.ElementCount() % width != 0 || width > int.MaxValue)
                return false;
            for (int i = 0; i < 3; i++) ReadNow(inputs[i]);
            long rows = f.ElementCount() / width;
            var y = new Tensor(Allocator, DType.Float32, rows, heads, d);
            Launch(new[] { f, dt, a }, y, (k, stream) => k.LaunchKdaDecay(Ptr(f), Ptr(dt), Ptr(a), Ptr(y), (int)d, (int)heads, f.ElementCount(), fp[0], stream));
            results[0] = y;
            KdaDecayRegions++;
            return true;
        }

        /// <summary>KDA decays run as <see cref="TryKdaDecay"/> (tests).</summary>
        internal long KdaDecayRegions { get; private set; }

        /// <summary>Hyper-connection reads run as <see cref="TrySinkhornHcRead"/> (tests check the region engaged).</summary>
        internal long HcReadRegions { get; private set; }

        /// <summary>Tests: Sinkhorn hyper-connection reads run as their ops on this executor.</summary>
        internal bool HcReadRegionDisabledForTests { get; set; }

        /// <summary>
        /// A step's query/key prep and K/V cache writes (<see cref="GraphFusion.AttentionPrep"/>) in one launch
        /// (ts_graph_attn_prep_f32: a warp per query, key and value head of each row, the direct engines' ts_q35_attn_prep /
        /// ts_q4e_attn_prep layout) with the ops' arithmetic: each head read where the projection put it, ts_rmsnorm_f32's weighted
        /// norm (its 256-thread sums replayed in a warp, and its expressions), ts_graph_rope_ex_strided_f32's rotation, and the row
        /// writes' F16 rounding, so the queries and the caches hold the ops' bits. The ops are about seven launches a layer and
        /// step: the queries' copy out of the gated projection, two norms, two rotaries, two cache writes, and for a prompt chunk
        /// the copies that regroup K and V head-first first - for a decode token of Qwen3.8 Flash Next ~170 us on an A40 where the
        /// direct engine's kernel took 36 us, and over a 4K prompt of Qwen3.8-27B on an RTX PRO 4000 the norms, rotaries, strided
        /// copies and cache writes took ~28 ms (with the layers' other norms and copies) where the engine's kernel took 10.6. Where
        /// the region says only the attention reads the queries (Ip[7]), a prompt chunk's go out head-first, as the attention's
        /// [heads, rows, d] view of them: the flash attention then reads them in place, where it copied the permuted rows first.
        /// The positions and KV indices are read on the device, so a recorded step replays. A q8_0 cache's rows are quantized as the
        /// row writes quantize them (ggml's quantize_row_q8_0 over the same values: the same bytes). Declined (the ops run) unless the
        /// caches are F16, F32 or q8_0 and head-first, the projections' heads contiguous and the norm weights plain F32 vectors.
        /// </summary>
        private bool TryAttentionPrep(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || inputs.Length < 9 || ip == null || ip.Length < 7 || fp == null || fp.Length < 7 || results.Length < 1
                || Array.Exists(ip, x => x < int.MinValue || x > int.MaxValue))
                return false;
            if (inputs.Length > 9) return TryAttentionPreps(inputs, ip, fp, results);
            Tensor q = inputs[0], k = inputs[1], v = inputs[2], qNorm = inputs[3], kNorm = inputs[4], positions = inputs[7], rows = inputs[8];
            int heads = (int)ip[0], kvHeads = (int)ip[1], d = (int)ip[2], dv = (int)ip[3];
            if (!DeviceInts(positions) || !DeviceInts(rows) || !AllF32OnDevice(q, k, v, qNorm, kNorm) || !qNorm.IsContiguous() || !kNorm.IsContiguous())
                return false;
            long count = rows.ElementCount();
            // A warp's row of d floats sits in shared memory, eight warps a block.
            if (count < 1 || count > int.MaxValue || positions.ElementCount() < count || heads < 1 || kvHeads < 1 || d < 1 || dv < 1
                || (long)d * CudaGraphKernels.AttentionPrepWarps * sizeof(float) > 48 * 1024 || qNorm.ElementCount() != d || kNorm.ElementCount() != d
                || count * (heads + 2L * kvHeads) > (long)int.MaxValue * CudaGraphKernels.AttentionPrepWarps
                || !TryHeadRows(q, count, heads, d, out long qRow, out long qHead) || !TryHeadRows(k, count, kvHeads, d, out long kRow, out long kHead)
                || !TryHeadRows(v, count, kvHeads, dv, out long vRow, out long vHead))
                return false;
            using Tensor kc = HeadFirst(inputs[5]), vc = HeadFirst(inputs[6]);
            if (kc.Storage is not CudaStorage || vc.Storage is not CudaStorage || kc.ElementType != vc.ElementType
                || kc.ElementType is not (DType.Float16 or DType.Float32 or DType.Q8_0) || !kc.IsContiguous() || !vc.IsContiguous() || kc.DimensionCount != 3
                || vc.DimensionCount != 3 || kc.Sizes[0] != kvHeads || vc.Sizes[0] != kvHeads || kc.Sizes[2] != d || vc.Sizes[2] != dv
                || kc.Sizes[1] != vc.Sizes[1] || kc.Sizes[1] > int.MaxValue
                || (kc.ElementType == DType.Q8_0 && (d % 32 != 0 || dv % 32 != 0 || kc.StorageOffset % 32 != 0 || vc.StorageOffset % 32 != 0)))
                return false;
            int cap = (int)kc.Sizes[1], n = (int)count;
            int cacheFormat = kc.ElementType switch
            {
                DType.Float16 => CudaGraphKernels.CacheF16,
                DType.Q8_0 => CudaGraphKernels.CacheQ8_0,
                _ => CudaGraphKernels.CacheF32,
            };
            // Rows past a verify window's (the flash attention copies their permuted queries contiguous) go out head-first where
            // only the attention reads them; decode rows and windows keep rows of heads, which their kernels read.
            bool headMajor = ip.Length > 7 && ip[7] != 0 && count > CudaDecodeDynParams.WindowRowBlocks && heads > 1;
            Tensor output;
            long outRow, outHead;
            if (headMajor)
            {
                using var heads3 = new Tensor(Allocator, DType.Float32, heads, count, d);
                output = new Tensor(new[] { count, heads, (long)d }, new[] { (long)d, count * d, 1L }, heads3.Storage, heads3.StorageOffset);
                (outRow, outHead) = (d, count * d);
                HeadMajorQueryPreps++;
            }
            else
            {
                // The rotary's result as the ops shape it ([d, heads, rows], trailing ones dropped).
                output = new Tensor(Allocator, DType.Float32, Sizes(stackalloc long[] { d, heads, count }));
                (outRow, outHead) = ((long)heads * d, d);
            }
            Launch(new[] { q, k, v, qNorm, kNorm, positions, rows }, new[] { output, kc, vc }, (kn, stream) => kn.LaunchAttentionPrep(Ptr(q), qRow, qHead,
                Ptr(k), kRow, kHead, Ptr(v), vRow, vHead, Ptr(qNorm), Ptr(kNorm), Ptr(output), outRow, outHead, CachePtr(kc), CachePtr(vc), cacheFormat, cap,
                Ptr(positions), Ptr(rows), n, heads, kvHeads, d, dv, fp[0], (int)ip[4], (int)ip[5], (int)ip[6], fp[1], fp[2], fp[3], fp[4], fp[5],
                fp[6], stream));
            results[0] = output;
            AttentionPrepRegions++;
            return true;
        }

        /// <summary>
        /// <see cref="GraphFusion.AttentionPrep"/> over several sequences' rows (a batched verify's windows: inputs 5, 6 and 8 the
        /// first sequence's caches and KV indices, then each further sequence's three) in one launch (ts_graph_attn_prep_seqs_f32):
        /// the norms, rotaries and cache writes of every sequence's rows, each sequence's into its own caches, every value
        /// ts_graph_attn_prep_f32's. Four Qwen3.8-27B requests' 32-row verify had run them as seven launches a layer (the norms,
        /// rotaries, the values' copy and the sequences' writes: 0.21 of the step's ms on an RTX PRO 4500), where 038fb303's engine
        /// ran one. False (the ops run) unless every sequence's rows are as many and its caches the first one's kind and shape.
        /// </summary>
        private bool TryAttentionPreps(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if ((inputs.Length - 9) % 3 != 0 || kernels is not { TakesAttentionPrepSequences: true }) return false;
            int n = (inputs.Length - 9) / 3 + 1;
            if (n > CudaGraphKernels.AttentionPrepSequences) return false;
            Tensor q = inputs[0], k = inputs[1], v = inputs[2], qNorm = inputs[3], kNorm = inputs[4], positions = inputs[7];
            int heads = (int)ip[0], kvHeads = (int)ip[1], d = (int)ip[2], dv = (int)ip[3];
            Tensor KCache(int s) => s == 0 ? inputs[5] : inputs[9 + 3 * (s - 1)];
            Tensor VCache(int s) => s == 0 ? inputs[6] : inputs[10 + 3 * (s - 1)];
            Tensor Cells(int s) => s == 0 ? inputs[8] : inputs[11 + 3 * (s - 1)];
            if (!DeviceInts(positions) || !AllF32OnDevice(q, k, v, qNorm, kNorm) || !qNorm.IsContiguous() || !kNorm.IsContiguous())
                return false;
            long count = Cells(0).ElementCount(), total = count * n;
            if (count < 1 || total > int.MaxValue || positions.ElementCount() < total || heads < 1 || kvHeads < 1 || d < 1 || dv < 1
                || (long)d * CudaGraphKernels.AttentionPrepWarps * sizeof(float) > 48 * 1024 || qNorm.ElementCount() != d || kNorm.ElementCount() != d
                || total * (heads + 2L * kvHeads) > (long)int.MaxValue * CudaGraphKernels.AttentionPrepWarps
                || !TryHeadRows(q, total, heads, d, out long qRow, out long qHead) || !TryHeadRows(k, total, kvHeads, d, out long kRow, out long kHead)
                || !TryHeadRows(v, total, kvHeads, dv, out long vRow, out long vHead))
                return false;
            var kcs = new Tensor[n];
            var vcs = new Tensor[n];
            try
            {
                DType type = DType.Float32;
                for (int s = 0; s < n; s++)
                {
                    Tensor rows = Cells(s);
                    if (!DeviceInts(rows) || rows.ElementCount() != count) return false;
                    kcs[s] = HeadFirst(KCache(s));
                    vcs[s] = HeadFirst(VCache(s));
                    Tensor kc = kcs[s], vc = vcs[s];
                    if (s == 0) type = kc.ElementType;
                    if (kc.Storage is not CudaStorage || vc.Storage is not CudaStorage || kc.ElementType != type || vc.ElementType != type
                        || type is not (DType.Float16 or DType.Float32 or DType.Q8_0) || !kc.IsContiguous() || !vc.IsContiguous()
                        || kc.DimensionCount != 3 || vc.DimensionCount != 3 || kc.Sizes[0] != kvHeads || vc.Sizes[0] != kvHeads
                        || kc.Sizes[2] != d || vc.Sizes[2] != dv || kc.Sizes[1] != vc.Sizes[1] || kc.Sizes[1] > int.MaxValue
                        || (type == DType.Q8_0 && (d % 32 != 0 || dv % 32 != 0 || kc.StorageOffset % 32 != 0 || vc.StorageOffset % 32 != 0)))
                        return false;
                }
                int cacheFormat = type switch
                {
                    DType.Float16 => CudaGraphKernels.CacheF16,
                    DType.Q8_0 => CudaGraphKernels.CacheQ8_0,
                    _ => CudaGraphKernels.CacheF32,
                };
                // The rotary's result as the ops shape it ([d, heads, rows], trailing ones dropped): rows of heads.
                var output = new Tensor(Allocator, DType.Float32, Sizes(stackalloc long[] { d, heads, total }));
                long outRow = (long)heads * d, outHead = d;
                var touched = new List<Tensor> { q, k, v, qNorm, kNorm, positions };
                for (int s = 0; s < n; s++) touched.Add(Cells(s));
                var written = new List<Tensor> { output };
                written.AddRange(kcs);
                written.AddRange(vcs);
                Launch(touched.ToArray(), written.ToArray(), (kn, stream) =>
                {
                    var args = new CudaGraphKernels.AttentionPrepSequencesArgs();
                    unsafe
                    {
                        for (int s = 0; s < n; s++)
                        {
                            args.KCache[s] = (long)CachePtr(kcs[s]);
                            args.VCache[s] = (long)CachePtr(vcs[s]);
                            args.Cells[s] = (long)Ptr(Cells(s));
                            args.Cap[s] = (int)kcs[s].Sizes[1];
                        }
                    }
                    kn.LaunchAttentionPrepSequences(args, (int)count, Ptr(q), qRow, qHead, Ptr(k), kRow, kHead, Ptr(v), vRow, vHead, Ptr(qNorm),
                        Ptr(kNorm), Ptr(output), outRow, outHead, cacheFormat, Ptr(positions), (int)total, heads, kvHeads, d, dv, fp[0], (int)ip[4],
                        (int)ip[5], (int)ip[6], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], stream);
                });
                results[0] = output;
                AttentionPrepSequenceRegions++;
                return true;
            }
            finally
            {
                foreach (Tensor t in kcs) t?.Dispose();
                foreach (Tensor t in vcs) t?.Dispose();
            }
        }

        /// <summary>Several sequences' query/key preps run as <see cref="TryAttentionPreps"/> (tests check the region engaged).</summary>
        internal long AttentionPrepSequenceRegions { get; private set; }

        /// <summary>Preps whose queries went out head-first (tests check the layout engaged).</summary>
        internal long HeadMajorQueryPreps { get; private set; }

        /// <summary>Query/key preps run as <see cref="TryAttentionPrep"/> (tests check the region engaged).</summary>
        internal long AttentionPrepRegions { get; private set; }

        /// <summary><paramref name="x"/> as [rows][heads][width] floats, each head's values contiguous (a view of a packed projection,
        /// or rows whose unit extents a leaf dropped): the floats between its rows and between its heads.</summary>
        private static bool TryHeadRows(Tensor x, long rows, int heads, int width, out long rowStride, out long headStride)
        {
            rowStride = headStride = 0;
            int nd = x.DimensionCount;
            if (nd < 1 || x.Strides[nd - 1] != 1 || x.Sizes[nd - 1] != width || x.ElementCount() != rows * heads * width
                || (nd >= 2 ? x.Sizes[nd - 2] : 1) != heads || (nd >= 3 ? x.Sizes[nd - 3] : 1) != rows)
                return false;
            for (int i = 0; i < nd - 3; i++)
                if (x.Sizes[i] != 1) return false;
            headStride = nd >= 2 ? x.Strides[nd - 2] : width;
            rowStride = nd >= 3 ? x.Strides[nd - 3] : (long)heads * width;
            return true;
        }

        /// <summary>
        /// A verify window's commit over a program's gated delta-net layers (<see cref="GraphFusion.DeltaNetCommit"/>) in one launch
        /// per 32 layers (ts_graph_gdn_commit_f32, every layer's pointers by value): a window's kept rows stepped again from
        /// the state before it (the live state, in place, where the window left it alone) on the rows4 kernel's body - the arithmetic the ops' re-step runs on the one-row and rows4 kernels, so
        /// the states are their bytes - a state copied where none is stepped, and every conv window from its history. The ops
        /// were about fifteen graph nodes a layer: 1.1-1.2 ms of host time a verify step of Qwen3.8-27B's 48 layers, where the
        /// kernels take a few microseconds. Declined (the ops run) unless every operand is an F32 device tensor of the sizes the
        /// region names and S a multiple of 32 up to 256.
        /// </summary>
        private bool TryDeltaNetCommit(Tensor[] inputs, long[] ip, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || ip == null || ip.Length < 8 || results.Length < 1 || inputs.Length == 0 || inputs.Length % 5 != 0)
                return false;
            int layers = inputs.Length / 5;
            if (ip.Length != 8 + 3L * layers || Array.Exists(ip, x => x < int.MinValue || x > int.MaxValue)) return false;
            int s = (int)ip[0], heads = (int)ip[1], keyHeads = (int)ip[2], saveRows = (int)ip[3], convRows = (int)ip[4], channels = (int)ip[5];
            int pitch = (int)ip[6], kept = (int)ip[7];
            if (s < 32 || s % 32 != 0 || s > 256 || heads < 1 || keyHeads < 1 || heads % keyHeads != 0 || saveRows < 0 || convRows < 1
                || channels < 1 || kept < 0 || pitch < kept + convRows)
                return false;
            var cuda = (CudaAllocator)Allocator;
            foreach (Tensor t in inputs)
                if (t?.Storage is not CudaStorage cs || cs.DeviceId != cuda.DeviceId || t.ElementType != DType.Float32 || !t.IsContiguous())
                    return false;
            long stateFloats = (long)heads * s * s, rowFloats = (long)heads * s;
            long savedFloats = CudaGraphKernels.GatedDeltaNetInputFloats(saveRows, s, heads, keyHeads, false);
            var read = new List<Tensor>();
            var written = new List<Tensor>();
            for (int l = 0; l < layers; l++)
            {
                Tensor source = inputs[5 * l], target = inputs[5 * l + 1], saved = inputs[5 * l + 2], history = inputs[5 * l + 3], conv = inputs[5 * l + 4];
                long steps = ip[8 + 3 * l], from = ip[9 + 3 * l], to = ip[10 + 3 * l];
                if (conv.ElementCount() != (long)channels * convRows || history.ElementCount() < (long)(channels - 1) * pitch + kept + convRows
                    || ReferenceEquals(history.Storage, conv.Storage))
                    return false;
                read.Add(history);
                written.Add(conv);
                if (steps < 0) continue;
                // The kernel reads the source state and the saved inputs while it writes the target: separate memory, or a
                // re-step on the live state in place - the target's state part the source's state (each warp reads its state
                // rows before it writes them, as the ops' re-step on the decode rows' kernels does).
                bool inPlace = ReferenceEquals(source.Storage, target.Storage) && steps > 0
                    && source.StorageOffset + from == target.StorageOffset + to + steps * rowFloats;
                if (steps > saveRows || from < 0 || to < 0 || source.ElementCount() < from + stateFloats
                    || target.ElementCount() < to + steps * rowFloats + stateFloats || (ReferenceEquals(source.Storage, target.Storage) && !inPlace)
                    || (steps > 0 && (saved.ElementCount() < savedFloats || ReferenceEquals(saved.Storage, target.Storage))))
                    return false;
                if (!inPlace) read.Add(source);
                if (steps > 0) read.Add(saved);
                written.Add(target);
            }
            Launch(read.ToArray(), written.ToArray(), (k, stream) =>
            {
                for (int first = 0; first < layers; first += CudaGraphKernels.GdnCommitLayers)
                {
                    var args = new CudaGraphKernels.GdnCommitArgs
                    {
                        Layers = Math.Min(CudaGraphKernels.GdnCommitLayers, layers - first), S = s, Heads = heads, KeyHeads = keyHeads,
                        SaveRows = saveRows, ConvRows = convRows, Channels = channels, ConvPitch = pitch,
                    };
                    unsafe
                    {
                        for (int i = 0; i < args.Layers; i++)
                        {
                            int l = first + i;
                            Tensor source = inputs[5 * l], target = inputs[5 * l + 1], saved = inputs[5 * l + 2];
                            long steps = ip[8 + 3 * l];
                            args.Steps[i] = (int)steps;
                            args.ConvFrom[i] = (long)Ptr(inputs[5 * l + 3]) + kept * sizeof(float);
                            args.ConvTo[i] = (long)Ptr(inputs[5 * l + 4]);
                            if (steps < 0) continue;
                            args.State[i] = (long)Ptr(source) + ip[9 + 3 * l] * sizeof(float);
                            args.Out[i] = (long)Ptr(target) + ip[10 + 3 * l] * sizeof(float);
                            args.Inputs[i] = steps > 0 ? (long)Ptr(saved) : 0;
                        }
                    }
                    k.LaunchGdnCommit(args, stream);
                }
            });
            // The last conv window write's value: that window (a reference of its own, released with the step).
            results[0] = inputs[^1].CopyRef();
            DeltaNetCommitRegions++;
            return true;
        }

        /// <summary>Commits run as <see cref="TryDeltaNetCommit"/> (tests check the region engaged).</summary>
        internal long DeltaNetCommitRegions { get; private set; }

        /// <summary>A hyper-connection scatter (<see cref="GraphFusion.HcScatter"/>) as one pass over the streams.</summary>
        private bool TryHcScatter(Tensor[] inputs, long[] ip, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || inputs.Length < 3 || ip == null || ip.Length < 2 || results.Length < 1) return false;
            Tensor streams = inputs[0], block = inputs[1], inject = inputs[2];
            int n = (int)ip[0], hc = (int)ip[1];
            if (n <= 0 || hc <= 0) return false;
            long width = (long)hc * n;
            if (!AllF32OnDevice(streams, block, inject) || !streams.IsContiguous() || !block.IsContiguous() || !inject.IsContiguous()
                || streams.ElementCount() % width != 0)
                return false;
            int rows = (int)(streams.ElementCount() / width);
            if (block.ElementCount() != (long)rows * n || inject.ElementCount() != (long)rows * hc) return false;
            var output = new Tensor(Allocator, DType.Float32, rows, width);
            bool preparePrefill = inputs.Length == 4 && TakesPrefillHyperConnectionNorm(rows, n, hc);
            if (preparePrefill || (rows <= DenseDecodeRows && n % CudaGraphKernels.HcSlice == 0 && hc <= 8))
            {
                // Left for its reader: the next read runs it with its first pass (TryHcRead), any other read as it is.
                _deferredScatters[output.Storage] = new DeferredScatter
                {
                    Streams = streams.CopyRef(), Block = block.CopyRef(), Inject = inject.CopyRef(), Output = output.CopyRef(), Rows = rows, N = n, Hc = hc,
                };
                PendingWrites = true;
            }
            else
                Launch(new[] { streams, block, inject }, output, (k, stream) => k.LaunchHcScatter(Ptr(streams), Ptr(block), Ptr(inject), Ptr(output),
                    rows, n, hc, stream));
            results[0] = output;
            return true;
        }

        /// <summary>
        /// A hyper-connection scatter awaiting a reader. A grouped read of the same full residual can compute the scatter in
        /// its first pass or F32 norm. Other readers, including views and graph outputs, materialize the ordinary scatter first.
        /// </summary>
        private sealed class DeferredScatter : IDisposable
        {
            public Tensor Streams, Block, Inject, Output;
            public int Rows, N, Hc;

            public void Dispose()
            {
                Streams.Dispose();
                Block.Dispose();
                Inject.Dispose();
                Output.Dispose();
            }
        }

        private readonly Dictionary<Storage, DeferredScatter> _deferredScatters = new(ReferenceEqualityComparer.Instance);

        private bool AnyDeferred => _deferredNorms.Count > 0 || _deferredScatters.Count > 0 || _expertRowOrders.Count > 0;

        private void TakeScatter(DeferredScatter d)
        {
            _deferredScatters.Remove(d.Output.Storage);
            PendingWrites = _joins.Count > 0 || AnyDeferred;
        }

        private void FinishScatter(DeferredScatter d)
        {
            using var scatter = d;
            TakeScatter(scatter);
            Launch(new[] { scatter.Streams, scatter.Block, scatter.Inject }, scatter.Output,
                (k, stream) => k.LaunchHcScatter(Ptr(scatter.Streams), Ptr(scatter.Block), Ptr(scatter.Inject), Ptr(scatter.Output),
                    scatter.Rows, scatter.N, scatter.Hc, stream));
        }

        private static bool DeviceInts(Tensor t) => t != null && t.Storage is CudaStorage && t.ElementType == DType.Int32 && t.IsContiguous();

        private static bool AllF32OnDevice(params Tensor[] tensors)
        {
            foreach (Tensor t in tensors)
                if (t == null || t.Storage is not CudaStorage || t.ElementType != DType.Float32) return false;
            return true;
        }


        /// <summary>Unquantized products with at most this many rows and outputs take the small-matvec kernel (one block an
        /// output, threads across the inner dimension): cuBLAS's GEMV spreads only the outputs over the device.</summary>
        internal const int SmallProductMaxRows = 16, SmallProductMaxOutputs = 64;

        protected override void DenseProduct(Tensor result, Tensor rows, Tensor weight)
        {
            long n = rows.Sizes[0], k = rows.Sizes[1], m = weight.Sizes[0];
            if (Kernels != null && n <= SmallProductMaxRows && m <= SmallProductMaxOutputs && k <= int.MaxValue
                && AllF32OnDevice(result, rows, weight) && result.IsContiguous() && rows.IsContiguous() && weight.IsContiguous())
            {
                Launch(new[] { rows, weight }, result, (kernels, stream) => kernels.LaunchSmallMatvec(Ptr(rows), Ptr(weight), Ptr(result),
                    (int)n, (int)k, (int)m, k, stream));
                return;
            }
            base.DenseProduct(result, rows, weight);
        }

        /// <summary>An F32 weight's product the program allows half operands (GraphProductPrecision.F16Operands) on cuBLAS's
        /// 32F_FAST_16F: the operands rounded to half inside the GEMM, accumulated in F32, as the per-op vision towers ran theirs
        /// (CudaHalfOperandGemm). F16 weights would need the activations converted first: a pass over every product's input,
        /// 5.5 of a Qwen3.5-0.8B tower's 95 ms on an 8,112-patch image (A40).</summary>
        protected override void DenseProduct(Tensor result, Tensor rows, Tensor weight, bool halfOperands)
        {
            if (halfOperands && rows.Sizes[0] > SmallProductMaxRows && AllF32OnDevice(result, rows, weight))
            {
                using Tensor wt = weight.Transpose();
                if (CudaHalfOperandGemm.TryAddmm(result, 0, result, 1f, rows, wt)) return;
            }
            DenseProduct(result, rows, weight);
        }

        protected override bool TryBinaryBroadcast(GraphOp kind, Tensor result, Tensor a, Tensor b, long[] na, long[] nb)
        {
            int op = kind switch { GraphOp.Add => 0, GraphOp.Sub => 1, GraphOp.Mul => 2, GraphOp.Div => 3, _ => -1 };
            if (op < 0 || Kernels == null || !AllF32OnDevice(result, a, b) || !result.IsContiguous() || !a.IsContiguous() || !b.IsContiguous())
                return false;
            Launch(new[] { a, b }, result, (kn, stream) => kn.LaunchBinaryBroadcast(Ptr(a), Ptr(b), Ptr(result), na, nb, op, stream));
            return true;
        }

        /// <summary>A donated operand plus a bias row, in place on the row kernel the direct engines added biases with
        /// (ts_add_bias_rows_f32): the generic broadcast kernel indexes in 64-bit divisions and ran Wan's direct-CUDA bias adds
        /// well below the device's bandwidth.</summary>
        protected override bool TryAddRowsInPlace(Tensor a, Tensor row) =>
            a.Storage is CudaStorage && row.Storage is CudaStorage && CudaFusedOps.TryAddBiasRows(a, row);

        /// <summary>The DiT regions that work in place on donated inputs: the gated residual (the residual stream) and the
        /// pair-rotary attention (its q and k).</summary>
        protected override bool TakesDonatedInputs(GraphFusion kind) =>
            kind is GraphFusion.GatedResidual or GraphFusion.PairRotaryAttention
            || kind == GraphFusion.MoeWeightedReduce && ReduceSortedExpertProducts && Kernels is { TakesIndexedMoeWeightedReduce: true };

        /// <summary>ggml_sum_rows as one kernel (the CUDA reductions run on the host).</summary>
        protected override Tensor SumRows(Tensor x)
        {
            CudaGraphKernels kernels = Kernels;
            long cols = x.Sizes[^1], rows = x.ElementCount() / Math.Max(1, cols);
            if (kernels == null || x.Storage is not CudaStorage || !x.IsContiguous() || x.ElementType != DType.Float32
                || cols > int.MaxValue || rows > int.MaxValue || cols == 0)
                return base.SumRows(x);
            long[] sizes = x.Sizes.ToArray();
            sizes[^1] = 1;
            var result = new Tensor(Allocator, DType.Float32, sizes);
            Launch(new[] { x }, result, (k, stream) => k.LaunchSumRows(Ptr(x), Ptr(result), (int)rows, (int)cols, stream));
            return result;
        }

        /// <summary>ggml_l2_norm as one kernel with the arithmetic of the base's five ops (the squares, ts_graph_sum_rows_f32's
        /// sum, the square root, the clamp, the division), so its rows are theirs bit for bit: a GLM-5.3 Flash KDA layer's q and k
        /// norms had taken ten launches a layer and step (S6b's profile).</summary>
        protected override Tensor L2Norm(Tensor x, float eps)
        {
            CudaGraphKernels kernels = Kernels;
            long cols = x.Sizes[^1], rows = x.ElementCount() / Math.Max(1, cols);
            if (L2NormKernelDisabledForTests || kernels is not { TakesL2Norm: true } || x.Storage is not CudaStorage || !x.IsContiguous()
                || x.ElementType != DType.Float32 || cols < 1 || cols > int.MaxValue || rows < 1 || rows > int.MaxValue)
                return base.L2Norm(x, eps);
            var result = new Tensor(Allocator, DType.Float32, x.Sizes);
            Launch(new[] { x }, result, (k, stream) => k.LaunchL2Norm(Ptr(x), Ptr(result), (int)rows, (int)cols, eps, stream));
            L2NormKernels++;
            return result;
        }

        /// <summary>L2 norms run as <see cref="L2Norm"/>'s one kernel (tests).</summary>
        internal long L2NormKernels { get; private set; }

        /// <summary>Tests: L2 norms run as the base's ops on this executor.</summary>
        internal bool L2NormKernelDisabledForTests { get; set; }

        /// <summary>ggml_sqrt as one kernel (the CUDA ops have no pow).</summary>
        protected override Tensor Sqrt(Tensor x)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || x.Storage is not CudaStorage || !x.IsContiguous() || x.ElementType != DType.Float32)
                return base.Sqrt(x);
            var result = new Tensor(Allocator, DType.Float32, x.Sizes);
            Launch(new[] { x }, result, (k, stream) => k.LaunchSqrt(Ptr(x), Ptr(result), x.ElementCount(), stream));
            return result;
        }

        /// <summary>ggml_gelu_erf as one kernel. The generic decomposition's abs and exp have no CUDA kernels: each ran on the
        /// element-by-element host fallback, a device-to-host and back round trip: a Muse-Glimmer vision tower's 52 GELUs over
        /// [patches, 8960] kept a 448 x 224 image's encode at 16.6 s, 0.15 s of it on the device (RTX PRO 4500 Blackwell, nsys).</summary>
        protected override Tensor GeluErf(Tensor x)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || x.Storage is not CudaStorage || x.ElementType != DType.Float32)
                return base.GeluErf(x);
            using Tensor dense = x.IsContiguous() ? x.CopyRef() : Ops.NewContiguous(x);
            var result = new Tensor(Allocator, DType.Float32, x.Sizes);
            Launch(new[] { dense }, result, (k, stream) => k.LaunchGeluErf(Ptr(dense), Ptr(result), dense.ElementCount(), stream));
            return result;
        }

        /// <summary>Snake as one kernel (ts_h3_transform_f32's, MiniMax-H3's audio decoder's) over rows of channels; channels of
        /// samples (x [T, C], the parameters [1, C]) are transposed around it.</summary>
        protected override Tensor Snake(Tensor x, Tensor alpha, Tensor inverseBeta, RunState run)
        {
            const int SnakeOp = 3;
            long[] nx = Ne(x), na = Ne(alpha);
            CheckSnake(nx, na, Ne(inverseBeta));
            if (!AllF32OnDevice(x, alpha, inverseBeta) || nx[0] > int.MaxValue) return base.Snake(x, alpha, inverseBeta, run);
            if (na[0] == nx[0] && na[1] * na[2] * na[3] == 1)
            {
                var result = new Tensor(Allocator, DType.Float32, x.Sizes);
                if (CudaMiniMaxH3Ops.TryTransform(result, x, alpha, inverseBeta, SnakeOp, (int)nx[0])) return result;
                result.Dispose();
            }
            else if (na[0] == 1 && na[1] == nx[1] && nx[2] * nx[3] == 1)
            {
                using Tensor wide = x.View(nx[1], nx[0]);
                using Tensor turned = wide.Transpose();
                using Tensor rows = Ops.NewContiguous(turned);
                using var made = new Tensor(Allocator, DType.Float32, rows.Sizes);
                if (CudaMiniMaxH3Ops.TryTransform(made, rows, alpha, inverseBeta, SnakeOp, (int)nx[1]))
                {
                    using Tensor back = made.Transpose();
                    using Tensor dense = Ops.NewContiguous(back);
                    return dense.View(x.Sizes);
                }
            }
            return base.Snake(x, alpha, inverseBeta, run);
        }

        /// <summary>ggml's softplus as one kernel (the generic decomposition's abs/exp/log have no CUDA kernels).</summary>
        protected override Tensor Softplus(Tensor x)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || x.Storage is not CudaStorage || !x.IsContiguous() || x.ElementType != DType.Float32)
                return base.Softplus(x);
            var result = new Tensor(Allocator, DType.Float32, x.Sizes);
            Launch(new[] { x }, result, (k, stream) => k.LaunchSoftplus(Ptr(x), Ptr(result), x.ElementCount(), stream));
            return result;
        }

        /// <summary>ggml_ssm_scan (Mamba-2) as one kernel, where every sequence starts from its own state row (the ids every
        /// family emits); other layouts take the host reference.</summary>
        protected override Tensor SsmScan(Tensor state, Tensor x, Tensor dt, Tensor a, Tensor b, Tensor c, int[] ids, int keep)
        {
            CudaGraphKernels kernels = Kernels;
            bool identity = true;
            for (int i = 0; i < ids.Length; i++) identity &= ids[i] == i;
            int stateSize = (int)b.Sizes[3];
            if (kernels == null || !identity || stateSize > 256
                || !Array.TrueForAll(new[] { state, x, dt, a, b, c }, t => t.Storage is CudaStorage && t.IsContiguous() && t.ElementType == DType.Float32))
                return base.SsmScan(state, x, dt, a, b, c, ids, keep);
            int ns = (int)x.Sizes[0], nt = (int)x.Sizes[1], nh = (int)x.Sizes[2], hd = (int)x.Sizes[3], ng = (int)b.Sizes[2];
            int slots = Math.Max(1, keep);
            long yFloats = (long)ns * nt * nh * hd, perSlot = (long)ns * nh * hd * stateSize;
            var result = new Tensor(Allocator, DType.Float32, yFloats + perSlot * slots);
            // A slot older than the step's tokens stays zero, as ggml leaves it.
            if (slots > nt)
                using (Tensor flat = result.Narrow(0, yFloats + perSlot * nt, perSlot * (slots - nt)))
                    Ops.Fill(flat, 0f);
            Launch(new[] { state, x, dt, a, b, c }, result, (k, stream) => k.LaunchSsmScan(Ptr(state), Ptr(x), Ptr(dt), Ptr(a), Ptr(b), Ptr(c),
                IntPtr.Zero, Ptr(result), nh, hd, ng, stateSize, nt, ns, slots, stream));
            return result;
        }

        /// <summary>ggml_ssm_conv as one kernel.</summary>
        protected override Tensor SsmConv(Tensor x, Tensor kernel)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || x.Storage is not CudaStorage || kernel.Storage is not CudaStorage
                || !x.IsContiguous() || !kernel.IsContiguous() || x.ElementType != DType.Float32 || kernel.ElementType != DType.Float32)
                return base.SsmConv(x, kernel);
            int ns = (int)x.Sizes[0], channels = (int)x.Sizes[1], length = (int)x.Sizes[2], width = (int)kernel.Sizes[1];
            var result = new Tensor(Allocator, DType.Float32, ns, length - width + 1, channels);
            Launch(new[] { x, kernel }, result, (k, stream) => k.LaunchSsmConv(Ptr(x), Ptr(kernel), Ptr(result), channels, length, width, ns, stream));
            return result;
        }

        protected override bool Fuses(GraphFusion kind) => kind switch
        {
            GraphFusion.DeltaNetPrep or GraphFusion.GatedRmsNorm or GraphFusion.HcRead or GraphFusion.HcScatter
                or GraphFusion.MoeSelect or GraphFusion.SigmoidGate or GraphFusion.SharedExpertGate => Kernels != null,
            GraphFusion.MoeWeightedReduce => Kernels is { TakesMoeWeightedReduce: true },
            GraphFusion.RoutedExperts or GraphFusion.SwigluFfn or GraphFusion.GegluRoutedExperts => ((CudaAllocator)Allocator).Kernels != null,
            GraphFusion.OaiRoutedExperts => ((CudaAllocator)Allocator).Kernels is { HasMoeOaiKernels: true },
            GraphFusion.QsaAttention => Kernels is { TakesQsaAttention: true },
            GraphFusion.QsaKeys or GraphFusion.DeltaNetCommit or GraphFusion.AttentionPrep or GraphFusion.DFlashConv => Kernels != null,
            GraphFusion.DeltaNetScans => Kernels is { TakesGdnScanSequences: true },
            GraphFusion.DeltaNetPreps or GraphFusion.GatedRmsNorms => Kernels is { TakesPrepSequences: true } && !PrepSequencesDisabledForTests,
            GraphFusion.RingAttentionLanes => Kernels is { TakesRingAttentionLanes: true } && !RingAttentionDisabledForTests,
            GraphFusion.LoraLinear => ServesLoraLinearInPlace,
            GraphFusion.DitAttention => ServesDitAttention,
            // With the attention it feeds (TryTableRopeQkNormAttention: a table pair it cannot rotate on the device it rotates on
            // the host, so only a layout it does not take at all leaves that attention to the region's ops).
            GraphFusion.TableRopeQkNorm => ServesDitAttention,
            GraphFusion.AdaLnModulate or GraphFusion.GatedResidual => ServesDitModulation,
            GraphFusion.FullAttention or GraphFusion.HeadRotary => ((CudaAllocator)Allocator).Kernels != null,
            GraphFusion.PairRotaryAttention => ServesDitAttention,
            GraphFusion.SoftmaxGatedPoolKeys => Kernels is { TakesSoftmaxGatedPoolKeys: true },
            GraphFusion.SinkhornHcRead => !HcReadRegionDisabledForTests,
            GraphFusion.KdaDecay => Kernels is { TakesKdaDecay: true },
            _ => false,
        };

        /// <summary>The delta rule's prep and the gated norm after it as one kernel each; routed experts with the per-op
        /// path's MoE kernels.</summary>
        protected override bool TryFused(GraphFusion kind, Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
        {
            if (kind == GraphFusion.SigmoidGate) return TrySigmoidGate(inputs, results);
            if (kind == GraphFusion.SharedExpertGate) return TrySharedExpertGate(inputs, weights, results);
            if (kind == GraphFusion.MoeWeightedReduce) return TryMoeWeightedReduce(inputs, results);
            if (kind == GraphFusion.RoutedExperts) return TryRoutedExperts(inputs, weights, ip, fp, results);
            if (kind == GraphFusion.GegluRoutedExperts) return TryGegluRoutedExperts(inputs, weights, ip, results);
            if (kind == GraphFusion.OaiRoutedExperts) return TryOaiRoutedExperts(inputs, weights, ip, fp, results);
            if (kind == GraphFusion.SwigluFfn) return TrySwigluFfn(inputs, weights, ip, results);
            if (kind == GraphFusion.HcRead) return TryHcRead(inputs, weights, ip, fp, results);
            if (kind == GraphFusion.HcScatter) return TryHcScatter(inputs, ip, results);
            if (kind == GraphFusion.MoeSelect) return TryMoeSelect(inputs, ip, results);
            if (kind == GraphFusion.QsaAttention) return TryQsaAttention(inputs, ip, fp, results);
            if (kind == GraphFusion.QsaKeys) return TryQsaKeys(inputs, ip, fp, results);
            if (kind == GraphFusion.DeltaNetCommit) return TryDeltaNetCommit(inputs, ip, results);
            if (kind == GraphFusion.AttentionPrep) return TryAttentionPrep(inputs, ip, fp, results);
            if (kind == GraphFusion.DFlashConv) return TryDFlashConv(inputs, ip, results);
            if (kind == GraphFusion.DeltaNetScans) return TryDeltaNetScans(inputs, ip, results);
            if (kind == GraphFusion.DeltaNetPreps) return TryDeltaNetPreps(inputs, ip, fp, results);
            if (kind == GraphFusion.GatedRmsNorms) return TryGatedRmsNorms(inputs, ip, fp, results);
            if (kind == GraphFusion.RingAttentionLanes) return TryRingAttentionLanes(inputs, ip, fp, results);
            if (kind == GraphFusion.LoraLinear) return TryLoraLinearInPlace(inputs, weights, ip, results);
            if (kind == GraphFusion.DitAttention) return TryDitAttention(inputs, fp, results);
            if (kind == GraphFusion.TableRopeQkNorm) return TryTableRopeQkNormAttention(inputs, ip, fp, results);
            if (kind == GraphFusion.AdaLnModulate) return TryAdaLnModulate(inputs, ip, fp, results);
            if (kind == GraphFusion.GatedResidual) return TryGatedResidual(inputs, ip, results);
            if (kind == GraphFusion.FullAttention) return TryFullAttention(inputs, fp, results);
            if (kind == GraphFusion.HeadRotary) return TryHeadRotary(inputs, ip, fp, results);
            if (kind == GraphFusion.PairRotaryAttention) return TryPairRotaryAttention(inputs, ip, fp, results);
            if (kind == GraphFusion.SoftmaxGatedPoolKeys) return TrySoftmaxGatedPoolKeys(inputs, ip, results);
            if (kind == GraphFusion.SinkhornHcRead) return TrySinkhornHcRead(inputs, weights, ip, fp, results);
            if (kind == GraphFusion.KdaDecay) return TryKdaDecay(inputs, ip, fp, results);
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || Array.Exists(inputs, t => t == null || t.Storage is not CudaStorage || t.ElementType != DType.Float32))
                return false;
            float eps = fp != null && fp.Length > 0 ? fp[0] : 1e-6f;
            switch (kind)
            {
                case GraphFusion.DeltaNetPrep:
                {
                    int dk = (int)ip[0], kHeads = (int)ip[1], dv = (int)ip[2], vHeads = (int)ip[3];
                    Tensor window = inputs[0], qkv = inputs[1], convW = inputs[2];
                    int channels = (int)window.Sizes[0], convRows = (int)window.Sizes[^1], width = (int)convW.Sizes[^1];
                    int rows = (int)(qkv.ElementCount() / channels);
                    // qkv, alpha and beta are read where they are (views of the packed in-projection): rows a pitch apart.
                    if (dk != dv || dk % 32 != 0 || dk > 1024 || channels != (2 * kHeads + vHeads) * dk
                        || window.ElementCount() != (long)channels * convRows || convW.ElementCount() != (long)channels * width
                        || inputs[3].ElementCount() != (long)rows * vHeads || inputs[4].ElementCount() != (long)rows * vHeads
                        || !TryRows(qkv, channels, out long qkvPitch) || !TryRows(inputs[3], vHeads, out long alphaPitch)
                        || !TryRows(inputs[4], vHeads, out long betaPitch) || alphaPitch != betaPitch)
                        return false;
                    // The conv window, its weights, dt and a are read contiguous (copied when they are not).
                    var copies = new System.Collections.Generic.List<Tensor>();
                    foreach (int i in new[] { 0, 2, 5, 6 })
                        if (!inputs[i].IsContiguous()) copies.Add(inputs[i] = Ops.NewContiguous(inputs[i]));
                    results[0] = new Tensor(Allocator, DType.Float32, channels, convRows + rows);
                    results[1] = new Tensor(Allocator, DType.Float32, rows, kHeads, dk);
                    results[2] = new Tensor(Allocator, DType.Float32, rows, kHeads, dk);
                    results[3] = new Tensor(Allocator, DType.Float32, rows, vHeads, dv);
                    results[4] = new Tensor(Allocator, DType.Float32, rows, vHeads, 1);
                    results[5] = new Tensor(Allocator, DType.Float32, rows, vHeads, 1);
                    Launch(inputs, results, (k, stream) => k.LaunchDeltaNetPrep(Ptr(inputs[0]), Ptr(inputs[1]), Ptr(inputs[2]), Ptr(inputs[3]),
                        Ptr(inputs[4]), Ptr(inputs[5]), Ptr(inputs[6]), Ptr(results[0]), Ptr(results[1]), Ptr(results[2]), Ptr(results[3]),
                        Ptr(results[4]), Ptr(results[5]), channels, convRows, width, dk, kHeads, vHeads, rows, eps, qkvPitch, alphaPitch, stream));
                    foreach (Tensor c in copies) c.Dispose();
                    return true;
                }
                case GraphFusion.GatedRmsNorm:
                {
                    bool sigmoidGate = ip != null && ip.Length > 0 && ip[0] != 0;
                    Tensor y = inputs[0], z = inputs[1];
                    int d = (int)inputs[2].ElementCount();
                    // z is read where it is (a view of the packed in-projection): a token's heads * d values a pitch apart.
                    int heads = y.DimensionCount >= 2 ? (int)y.Sizes[^2] : 1;
                    if (d % 32 != 0 || d > 1024 || y.ElementCount() % d != 0 || z.ElementCount() != y.ElementCount()
                        || !y.IsContiguous() || !inputs[2].IsContiguous() || y.Sizes[^1] != d)
                        return false;
                    if (!TryRows(z, (long)heads * d, out long zPitch))
                        return false;
                    results[0] = new Tensor(Allocator, DType.Float32, y.Sizes);
                    int rows = (int)(y.ElementCount() / d);
                    // A decode-size norm also writes the q8_1 copy its out-projection reads (a token's heads * d values), as the
                    // hyper-connection read does: the product had quantized it in a pass of its own, 36 a Qwen3.8 Flash Next step.
                    long tokens = rows / heads, inDim = (long)heads * d;
                    Tensor q = tokens <= DenseDecodeRows && rows % heads == 0 && inDim % 32 == 0 && CudaQuantizedOps.Q81WarpQuantizeEnabled
                        ? Q81Rows(tokens, inDim) : null;
                    Tensor[] writes = q == null ? results : new[] { results[0], q };
                    Launch(inputs, writes, (k, stream) => k.LaunchGatedRmsNorm(Ptr(inputs[0]), Ptr(inputs[1]), Ptr(inputs[2]), Ptr(results[0]),
                        rows, d, eps, heads, zPitch, stream, sigmoidGate, q == null ? IntPtr.Zero : Ptr(q)));
                    if (q != null) KeepQuantized(results[0], inDim, tokens, q);
                    return true;
                }
                default:
                    return false;
            }
        }

        /// <summary>A block's residual add and the next block's input norm in one kernel (the stream and the normed row
        /// written in one pass; three otherwise). Rows an NVFP4 GEMM may quantize are left for their reader
        /// (<see cref="DeferredNorm"/>).</summary>
        protected override bool TryAddWeightedNorm(Tensor a, Tensor b, Tensor weight, float eps, out Tensor sum, out Tensor normed)
        {
            sum = normed = null;
            CudaGraphKernels kernels = Kernels;
            Tensor[] inputs = { a, b, weight };
            if (kernels == null || Array.Exists(inputs, t => t.Storage is not CudaStorage || !t.IsContiguous() || t.ElementType != DType.Float32))
                return false;
            long cols = a.Sizes[^1];
            if (weight.ElementCount() != cols || a.ElementCount() != b.ElementCount() || a.ElementCount() % cols != 0 || cols > int.MaxValue)
                return false;
            int rows = checked((int)(a.ElementCount() / cols));
            Tensor total = new Tensor(Allocator, DType.Float32, a.Sizes), norm = new Tensor(Allocator, DType.Float32, a.Sizes);
            var cuda = (CudaAllocator)Allocator;
            if (cuda.Nvfp4ActivationRows(rows) && CudaFp4Kernels.TakesWidth(cols) && _branchQuantized == null && cuda.Fp4Kernels != null
                && Array.TrueForAll(inputs, t => ((CudaStorage)t.Storage).DeviceId == cuda.DeviceId))
            {
                DropUnreadNorms();
                var deferred = new DeferredNorm
                {
                    A = a.CopyRef(), B = b.CopyRef(), Weight = weight.CopyRef(), Sum = total.CopyRef(), Normed = norm.CopyRef(),
                    Eps = eps, Rows = rows, Cols = (int)cols,
                };
                _deferredNorms.Add(deferred);
                _deferredBy[total.Storage] = deferred;
                _deferredBy[norm.Storage] = deferred;
                PendingWrites = true;
            }
            else
                Launch(inputs, new[] { total, norm }, (k, stream) => k.LaunchAddRmsNorm(Ptr(a), Ptr(b), Ptr(weight), Ptr(total), Ptr(norm), rows,
                    (int)cols, eps, stream));
            (sum, normed) = (total, norm);
            return true;
        }

        /// <summary>A residual add's norm whose sum was made before it (a reader took the sum first): the add-and-norm kernel's
        /// reduction over the sum, so the rows are the bits <see cref="TryAddWeightedNorm"/> gives.</summary>
        protected override bool TryResidualNorm(Tensor x, Tensor weight, float eps, out Tensor normed)
        {
            normed = null;
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || x.Storage is not CudaStorage || weight.Storage is not CudaStorage || !x.IsContiguous() || !weight.IsContiguous()
                || x.ElementType != DType.Float32 || weight.ElementType != DType.Float32)
                return false;
            long cols = x.Sizes[^1];
            if (weight.ElementCount() != cols || x.ElementCount() % cols != 0 || cols > int.MaxValue)
                return false;
            ReadNow(x);
            int rows = checked((int)(x.ElementCount() / cols));
            var norm = new Tensor(Allocator, DType.Float32, x.Sizes);
            Launch(new[] { x, weight }, new[] { norm }, (k, stream) => k.LaunchAddRmsNorm(Ptr(x), IntPtr.Zero, Ptr(weight), IntPtr.Zero, Ptr(norm),
                rows, (int)cols, eps, stream));
            normed = norm;
            return true;
        }

        // ---- a residual add and norm left for the product that quantizes its rows

        /// <summary>
        /// A residual add and the weighted RMSNorm after it (<see cref="TryAddWeightedNorm"/>) over more rows than the matvec
        /// takes, not yet run: the sum and normed tensors exist, their values do not. An NVFP4 product of the normed rows on
        /// the FP4 tensor cores writes the sum and the rows' NVFP4 planes in one pass (the direct-CUDA engine's
        /// add_rmsnorm_nvfp4: the normed rows never stored, never read back to be quantized; 3.6K rows of Qwen3.8-27B wrote
        /// and read 42 MB a norm, two norms a layer); any other read runs the add and norm as they ran before
        /// (<see cref="BeforeRead"/>). The values are the same either way, to the bit.
        /// </summary>
        private sealed class DeferredNorm : IDisposable
        {
            /// <summary>The add's operands (released once the sum is written), the norm's weight, and the results.</summary>
            public Tensor A, B, Weight, Sum, Normed;
            public float Eps;
            public int Rows, Cols;

            public bool SumWritten => A == null;

            public void ReleaseOperands()
            {
                A?.Dispose();
                B?.Dispose();
                A = B = null;
            }

            public void Dispose()
            {
                ReleaseOperands();
                Weight.Dispose();
                Sum.Dispose();
                Normed.Dispose();
            }
        }

        private readonly List<DeferredNorm> _deferredNorms = new();

        /// <summary>The deferred norms by their sum's and their normed rows' storage (every op's sources are looked up here
        /// while any is deferred).</summary>
        private readonly Dictionary<Storage, DeferredNorm> _deferredBy = new(ReferenceEqualityComparer.Instance);

        protected override bool ProductsFinishDeferredRows => true;

        protected override bool RegionFinishesDeferredInputs(GraphFusion kind) => kind is GraphFusion.SwigluFfn or GraphFusion.HcRead
            || kind == GraphFusion.MoeWeightedReduce && _expertRowOrders.Count > 0;

        /// <summary>Scatters run with the next read's first pass (tests check the fusion engaged).</summary>
        internal long HcPostPartials { get; private set; }

        /// <summary>Prompt scatters run with the next read's grouped F32 norm.</summary>
        internal long HcScatterNorms { get; private set; }

        /// <summary>The deferred norm whose sum or normed rows <paramref name="t"/> lives in, else null.</summary>
        private DeferredNorm DeferredOf(Tensor t) => _deferredBy.TryGetValue(t.Storage, out DeferredNorm d) ? d : null;

        private void Forget(DeferredNorm d)
        {
            _deferredNorms.Remove(d);
            _deferredBy.Remove(d.Sum.Storage);
            _deferredBy.Remove(d.Normed.Storage);
            d.Dispose();
        }

        /// <summary>Runs what a read of <paramref name="t"/> needs of its deferred norm: the add and norm as they ran before
        /// (the normed rows from the sum, once a product wrote that).</summary>
        private void FinishDeferred(DeferredNorm d, Tensor t)
        {
            if (d.SumWritten && ReferenceEquals(t.Storage, d.Sum.Storage) && !ReferenceEquals(t.Storage, d.Normed.Storage)) return;
            var cuda = (CudaAllocator)Allocator;
            if (d.SumWritten)
            {
                Tensor[] inputs = { d.Sum, d.Weight };
                Launch(inputs, d.Normed, (_, stream) => cuda.Fp4Kernels.AddRmsNormQuantize(Ptr(d.Sum), IntPtr.Zero, Ptr(d.Weight), d.Eps,
                    IntPtr.Zero, Ptr(d.Normed), IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, d.Cols, d.Rows, stream));
            }
            else
            {
                Tensor[] inputs = { d.A, d.B, d.Weight };
                Launch(inputs, new[] { d.Sum, d.Normed }, (k, stream) => k.LaunchAddRmsNorm(Ptr(d.A), Ptr(d.B), Ptr(d.Weight), Ptr(d.Sum),
                    Ptr(d.Normed), d.Rows, d.Cols, d.Eps, stream));
            }
            Forget(d);
            PendingWrites = _joins.Count > 0 || AnyDeferred;
        }

        /// <summary>Finishes what was left for later in <paramref name="t"/> (a deferred norm, a doorbell or branch join) before
        /// this executor reads it where the program handed it over unread (<see cref="ProductsFinishDeferredRows"/>,
        /// <see cref="RegionFinishesDeferredInputs"/>).</summary>
        private void ReadNow(Tensor t)
        {
            if (PendingWrites) BeforeRead(t);
        }

        /// <summary>Deferred norms nothing can read any more (the step released its sum and normed tensors) go.</summary>
        private void DropUnreadNorms()
        {
            for (int i = _deferredNorms.Count - 1; i >= 0; i--)
            {
                DeferredNorm d = _deferredNorms[i];
                if (d.Normed.IsOwnerExclusive() && (d.SumWritten || d.Sum.IsOwnerExclusive()))
                    Forget(d);
            }
        }

        /// <summary>
        /// x W^T for <paramref name="x"/> the normed rows of a deferred norm and an NVFP4 weight kept as planes: the rows'
        /// planes from the add, the norm and the quantizer in one kernel (the sum written there too, if no product wrote it
        /// yet). <paramref name="swiGluFfn"/> set: the gate|up product with SwiGLU in its epilogue
        /// (<see cref="CudaQuantizedOps.TryAddmmGateUpSwiGluNvfp4(Tensor, Tensor, IntPtr, IntPtr, int, long, long, long)"/>),
        /// [rows, Ne1 / 2]. Null, with nothing launched, where it does not apply.
        /// </summary>
        private Tensor DeferredNormProduct(IGraphWeight weight, Tensor x, bool swiGluFfn = false)
        {
            if (_deferredNorms.Count == 0 || DeferredOf(x) is not { } d || !ReferenceEquals(x.Storage, d.Normed.Storage)
                || x.StorageOffset != d.Normed.StorageOffset || !x.IsContiguous() || x.ElementCount() != (long)d.Rows * d.Cols
                || weight.Ne0 != d.Cols || weight.Ne2 > 1 || weight.Ne1 > int.MaxValue)
                return null;
            var cuda = (CudaAllocator)Allocator;
            if (!CudaQuantizedOps.TryGetNvfp4Planes(cuda, weight.CacheKey, weight.Data, weight.Format, weight.Ne0, weight.Ne1, weight.Bytes,
                    !CudaGraphCapture.IsCapturing(cuda), out IntPtr planes))
                return null;
            foreach (Tensor t in new[] { d.A, d.B, d.Weight, d.Sum })
                ((CudaStorage)t?.Storage)?.EnsureDeviceCurrent();
            CudaFp4Kernels fp4 = cuda.Fp4Kernels;
            bool writesSum = !d.SumWritten;
            IntPtr a = writesSum ? Ptr(d.A) : Ptr(d.Sum), b = writesSum ? Ptr(d.B) : IntPtr.Zero, sum = writesSum ? Ptr(d.Sum) : IntPtr.Zero;
            void Quantize(IntPtr codes, IntPtr scales, IntPtr rowScale, IntPtr stream)
                => fp4.AddRmsNormQuantize(a, b, Ptr(d.Weight), d.Eps, sum, IntPtr.Zero, codes, scales, rowScale, d.Cols, d.Rows, stream);
            Tensor product;
            if (swiGluFfn)
            {
                product = new Tensor(Allocator, DType.Float32, d.Rows, weight.Ne1 / 2);
                if (!CudaQuantizedOps.TryAddmmGateUpSwiGluNvfp4(product, x, weight.CacheKey, weight.Data, weight.Format, weight.Ne0, weight.Ne1,
                        weight.Bytes, Quantize))
                {
                    product.Dispose();
                    return null;
                }
            }
            else
            {
                product = new Tensor(Allocator, DType.Float32, d.Rows, weight.Ne1);
                if (!CudaQuantizedOps.TryAddmmNvfp4Planes(product, planes, (int)weight.Ne1, d.Cols, Quantize))
                {
                    product.Dispose();
                    return null;
                }
            }
            if (writesSum)
            {
                ((CudaStorage)d.Sum.Storage).MarkDeviceModified();
                d.ReleaseOperands();
            }
            NormedProducts++;
            return product;
        }

        /// <summary>Products that quantized a deferred norm's rows in its own pass (tests check the route engaged).</summary>
        internal long NormedProducts { get; private set; }

        /// <summary>The gated delta rule's regions read views of a packed in-projection where they are (<see cref="TryRows"/>), as
        /// the attention's gate and prep read the query projection's heads (<see cref="TryHeadRows"/>) and a DiT attention and its
        /// rotary prep their heads (<see cref="TryDitAttention"/>, <see cref="TryTableRopeQkNormAttention"/>); the others take
        /// contiguous inputs.</summary>
        protected override bool RegionReadsStridedInputs(GraphFusion kind)
            => kind is GraphFusion.DeltaNetPrep or GraphFusion.GatedRmsNorm or GraphFusion.SigmoidGate or GraphFusion.AttentionPrep
                or GraphFusion.RingAttentionLanes or GraphFusion.DeltaNetPreps or GraphFusion.GatedRmsNorms or GraphFusion.DitAttention
                or GraphFusion.TableRopeQkNorm;

        /// <summary>
        /// DFlash2's grouped dynamic convolution (<see cref="GraphFusion.DFlashConv"/>) in one launch (ts_graph_dflash_conv_f32)
        /// with its ops' roundings: about ten elementwise, copy and concatenation kernels a convolution otherwise, twenty
        /// convolutions a Qwen3.8-27B DFlash2 block. Several requests' blocks one after another (the region's block rows) take a
        /// launch a block, each over its own rows. Declined (the ops run) unless the operands are contiguous F32 on the device
        /// and their extents agree with the region's.
        /// </summary>
        private bool TryDFlashConv(Tensor[] inputs, long[] ip, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || inputs.Length != 3 || ip == null || ip.Length < 5) return false;
            Tensor x = inputs[0], taps = inputs[1], kernel = inputs[2];
            if (Array.Exists(inputs, t => t == null || t.Storage is not CudaStorage || t.ElementType != DType.Float32 || !t.IsContiguous()))
                return false;
            int width = (int)ip[0], group = (int)ip[1], groups = (int)ip[2], side = (int)ip[3];
            long stride = ip[4];
            long hidden = (long)group * groups, rows = x.ElementCount() / Math.Max(1, hidden);
            long block = ip.Length > 5 ? ip[5] : rows;
            if (width < 1 || group < 1 || groups < 1 || side is not (0 or 1) || hidden > int.MaxValue || rows < 1 || rows > int.MaxValue
                || x.ElementCount() != rows * hidden || taps.ElementCount() != rows * stride || stride < 2L * width * groups
                || kernel.ElementCount() != 2L * width * hidden || block < 1 || rows % block != 0)
                return false;
            var result = new Tensor(Allocator, DType.Float32, rows, hidden);
            Launch(inputs, result, (k, stream) =>
            {
                for (long r0 = 0; r0 < rows; r0 += block)
                    k.LaunchDFlashConv(Ptr(x) + (nint)(r0 * hidden * sizeof(float)), Ptr(taps) + (nint)(r0 * stride * sizeof(float)), Ptr(kernel),
                        Ptr(result) + (nint)(r0 * hidden * sizeof(float)), (int)block, (int)hidden, width, group, groups, side, stride, stream);
            });
            results[0] = result;
            DFlashConvRegions++;
            return true;
        }

        /// <summary>DFlash2 convolutions <see cref="TryDFlashConv"/> ran (tests check the kernel served them).</summary>
        internal long DFlashConvRegions { get; private set; }

        /// <summary>
        /// A gated attention output (<see cref="GraphFusion.SigmoidGate"/>), attn * sigmoid(gate), in one pass with the gate
        /// read where the query projection put it (ts_graph_sigmoid_gate_f32: the region's sigmoid and product expressions).
        /// The ops copied the gate out of the projection, then ran the sigmoid and the product as two passes (Qwen3.8-27B, a
        /// 2K-row chunk: 50 MB each of the three, 16 layers).
        /// </summary>
        private bool TrySigmoidGate(Tensor[] inputs, Tensor[] results)
        {
            Tensor attn = inputs[0], gate = inputs[1];
            CudaGraphKernels kernels = Kernels;
            if (kernels == null || attn?.Storage is not CudaStorage || gate?.Storage is not CudaStorage || !attn.IsContiguous()
                || attn.ElementType != DType.Float32 || gate.ElementType != DType.Float32 || attn.ElementCount() != gate.ElementCount()
                || gate.Strides[^1] != 1 || gate.Sizes[^1] > int.MaxValue || gate.DimensionCount >= 2 && gate.Sizes[^2] > int.MaxValue)
                return false;
            int d = (int)gate.Sizes[^1], heads = gate.DimensionCount >= 2 ? (int)gate.Sizes[^2] : 1;
            long gateHead = gate.DimensionCount >= 2 ? gate.Strides[^2] : 0;
            // The dims outside [heads, d] (a view's leading ones of size one included) must be rows a uniform pitch apart.
            long rows = 1, gateRow = 0;
            for (int dim = gate.DimensionCount - 3; dim >= 0; dim--)
            {
                if (gate.Sizes[dim] == 1) continue;
                if (rows == 1) gateRow = gate.Strides[dim];
                else if (gate.Strides[dim] != gateRow * rows) return false;
                rows *= gate.Sizes[dim];
            }
            results[0] = new Tensor(Allocator, DType.Float32, attn.Sizes);
            // A decode-size output also writes its out-projection's q8_1 copy (12 quantize passes a Qwen3.8 Flash Next step).
            long inDim = (long)heads * d;
            Tensor q = rows <= DenseDecodeRows && inDim % 32 == 0 && CudaQuantizedOps.Q81WarpQuantizeEnabled ? Q81Rows(rows, inDim) : null;
            Tensor[] writes = q == null ? results : new[] { results[0], q };
            Launch(inputs, writes, (k, stream) => k.LaunchSigmoidGate(Ptr(attn), Ptr(gate), Ptr(results[0]), rows, heads, d, gateRow,
                gateHead, stream, q == null ? IntPtr.Zero : Ptr(q)));
            if (q != null) KeepQuantized(results[0], inDim, rows, q);
            SigmoidGateRegions++;
            return true;
        }

        /// <summary>
        /// A MoE layer's output plus its gated shared expert (<see cref="GraphFusion.SharedExpertGate"/>) in one launch where its
        /// ops took four (the gate's product, its sigmoid, the scale and the add; the direct engines' shared_gate), at the widths
        /// whose gate product runs on the small matvec (<see cref="DenseProduct"/>), whose sums the kernel repeats: the same
        /// values, bit for bit. 144 launches a Qwen3.8 Flash Next step.
        /// </summary>
        private bool TrySharedExpertGate(Tensor[] inputs, IGraphWeight[] weights, Tensor[] results)
        {
            if (Kernels == null || inputs.Length < 4 || results.Length < 1 || weights[3] != null) return false;
            Tensor moe = inputs[0], shared = inputs[1], x = inputs[2], w = inputs[3];
            if (!AllF32OnDevice(moe, shared, x, w) || !moe.IsContiguous() || !shared.IsContiguous() || !x.IsContiguous() || !w.IsContiguous())
                return false;
            long n = w.ElementCount(), rows = n == 0 ? 0 : x.ElementCount() / n;
            if (n == 0 || n > int.MaxValue || x.ElementCount() != rows * n || moe.ElementCount() != rows * n || shared.ElementCount() != rows * n
                || rows < 1 || rows > SmallProductMaxRows)
                return false;
            var output = new Tensor(Allocator, DType.Float32, moe.Sizes);
            Launch(new[] { moe, shared, x, w }, output, (k, stream) => k.LaunchSharedGateAdd(Ptr(moe), Ptr(shared), Ptr(x), Ptr(w), Ptr(output),
                (int)rows, (int)n, n, (int)n, stream));
            results[0] = output;
            SharedGateRegions++;
            return true;
        }

        /// <summary>Gated shared experts run as <see cref="TrySharedExpertGate"/> (tests check the region engaged).</summary>
        internal long SharedGateRegions { get; private set; }

        internal bool ReduceSortedExpertProducts { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_MOE_SORTED_REDUCE") != "0";

        private readonly Dictionary<Storage, (Tensor Order, long Width)> _expertRowOrders = new(ReferenceEqualityComparer.Instance);

        protected override Tensor RestoreExpertProductRows(Tensor sorted, Tensor order, bool mayReduceSorted)
        {
            var cuda = (CudaAllocator)Allocator;
            if (!mayReduceSorted || !ReduceSortedExpertProducts || Kernels is not { TakesIndexedMoeWeightedReduce: true }
                || cuda.Stream != cuda.MainStream || !AllF32OnDevice(sorted) || !sorted.IsContiguous()
                || sorted.DimensionCount != 2 || sorted.StorageOffset != 0
                || !sorted.IsOwnerExclusive() || sorted.Sizes[0] < 256 || !DeviceInts(order))
                return base.RestoreExpertProductRows(sorted, order, mayReduceSorted);

            // The projection is private. Keep its sorted data in place and restore the public route order on any ordinary read.
            _expertRowOrders.Add(sorted.Storage, (order.CopyRef(), sorted.Sizes[1]));
            PendingWrites = true;
            return sorted;
        }

        private void FinishExpertRowOrder(Tensor value, Tensor order, long width)
        {
            _expertRowOrders.Remove(value.Storage);
            PendingWrites = _joins.Count > 0 || AnyDeferred;
            using (order)
            using (var flat = new Tensor(new[] { order.ElementCount(), width }, new[] { width, 1L }, value.Storage, 0))
            using (Tensor restored = Ops.IndexSelect(null, flat, order))
                Ops.Copy(flat, restored);
        }

        private void DiscardExpertRowOrders()
        {
            foreach (var pending in _expertRowOrders.Values) pending.Order.Dispose();
            _expertRowOrders.Clear();
        }

        private bool TryMoeWeightedReduce(Tensor[] inputs, Tensor[] results)
        {
            if (inputs.Length is not (2 or 3) || results.Length != 1 || Kernels is not { TakesMoeWeightedReduce: true }
                || !AllF32OnDevice(inputs))
                return false;
            Tensor down = inputs[0], weights = inputs[1], scales = inputs.Length == 3 ? inputs[2] : null;
            if (down.DimensionCount != 3 || weights.DimensionCount != 3 || !down.IsContiguous() || !weights.IsContiguous()
                || weights.Sizes[0] != down.Sizes[0] || weights.Sizes[1] != down.Sizes[1] || weights.Sizes[2] != 1
                || scales != null && (!scales.IsContiguous() || !scales.Sizes.SequenceEqual(weights.Sizes)))
                return false;
            long rows = down.Sizes[0], routes = down.Sizes[1], width = down.Sizes[2];
            if (rows is < 1 or > int.MaxValue || routes is < 1 or > int.MaxValue || width is < 1 or > int.MaxValue)
                return false;
            var output = new Tensor(Allocator, DType.Float32, rows, width);
            ReadNow(weights);
            if (scales != null) ReadNow(scales);
            if (RegionInputDonated(0) && down.StorageOffset == 0 && _expertRowOrders.TryGetValue(down.Storage, out var pending)
                && pending.Width == width && pending.Order.ElementCount() == rows * routes)
            {
                Tensor[] reads = scales == null ? new[] { down, pending.Order, weights } : new[] { down, pending.Order, weights, scales };
                Launch(reads, output, (k, stream) => k.LaunchIndexedMoeWeightedReduce(Ptr(down), Ptr(pending.Order), Ptr(weights),
                    scales == null ? IntPtr.Zero : Ptr(scales), Ptr(output), (int)width, (int)routes, (int)rows, stream));
                _expertRowOrders.Remove(down.Storage);
                pending.Order.Dispose();
                PendingWrites = _joins.Count > 0 || AnyDeferred;
                IndexedMoeWeightedReduceRegions++;
            }
            else
            {
                ReadNow(down);
                Launch(inputs, output, (k, stream) => k.LaunchMoeWeightedReduce(Ptr(down), Ptr(weights),
                    scales == null ? IntPtr.Zero : Ptr(scales), Ptr(output), (int)width, (int)routes, (int)rows, stream));
            }
            results[0] = output;
            MoeWeightedReduceRegions++;
            return true;
        }

        internal long MoeWeightedReduceRegions { get; private set; }
        internal long IndexedMoeWeightedReduceRegions { get; private set; }

        /// <summary>Gated attention outputs run as <see cref="TrySigmoidGate"/> (tests check the region engaged).</summary>
        internal long SigmoidGateRegions { get; private set; }

        /// <summary>
        /// Whether <paramref name="t"/> is rows of <paramref name="rowFloats"/> contiguous floats, each <paramref name="pitch"/>
        /// floats after the previous (pitch &gt;= rowFloats; a contiguous tensor has pitch rowFloats): the layout of a column
        /// block of a packed product's rows.
        /// </summary>
        private static bool TryRows(Tensor t, long rowFloats, out long pitch)
        {
            pitch = rowFloats;
            if (rowFloats <= 0 || t.ElementCount() % rowFloats != 0) return false;
            if (t.IsContiguous()) return true;
            int dim = t.DimensionCount - 1;
            long inner = 1;
            for (; dim >= 0 && inner < rowFloats; dim--)
            {
                if (t.Sizes[dim] != 1 && t.Strides[dim] != inner) return false;
                inner *= t.Sizes[dim];
            }
            if (inner != rowFloats) return false;
            long expected = -1;
            for (; dim >= 0; dim--)
            {
                if (t.Sizes[dim] == 1) continue;
                if (expected < 0) pitch = t.Strides[dim];
                else if (t.Strides[dim] != expected) return false;
                expected = t.Strides[dim] * t.Sizes[dim];
            }
            return pitch >= rowFloats;
        }

        private static IntPtr Ptr(Tensor t) => ((CudaStorage)t.Storage).DevicePtrAtElement(t.StorageOffset);

        private static void RequireDevice(Tensor t, int device, string role, int index)
        {
            if (t.Storage is CudaStorage s && s.DeviceId != device)
                throw new InvalidOperationException(
                    $"CUDA graph kernel {role} {index} [{string.Join(", ", t.Sizes.ToArray())}] lives on device {s.DeviceId}; the executor runs on device {device}.");
        }

        /// <summary>Make the inputs and the output device-current, launch on the allocator's stream, mark the output written.</summary>
        private void Launch(Tensor[] inputs, Tensor output, Action<CudaGraphKernels, IntPtr> launch)
            => Launch(inputs, new[] { output }, launch);

        private void Launch(Tensor[] inputs, Tensor[] outputs, Action<CudaGraphKernels, IntPtr> launch)
        {
            var cuda = (CudaAllocator)Allocator;
            // A kernel reads its operands by device pointer in this executor's context: an operand on another GPU (a
            // layer-split stage reading another stage's memory) would be an illegal access, reported only later.
            for (int i = 0; i < inputs.Length; i++) RequireDevice(inputs[i], cuda.DeviceId, "input", i);
            for (int i = 0; i < outputs.Length; i++) RequireDevice(outputs[i], cuda.DeviceId, "output", i);
            foreach (Tensor t in inputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            foreach (Tensor t in outputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            launch(Kernels, cuda.Stream.Handle);
            foreach (Tensor t in outputs) ((CudaStorage)t.Storage).MarkDeviceModified();
        }

        /// <summary>ggml's gated delta rule on the device (one warp per state row).</summary>
        protected override Tensor GatedDeltaNet(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots)
            => GatedDeltaNet(q, k, v, g, beta, state, snapshots, rowKernels: false);

        /// <summary>The gated delta rule; <paramref name="rowKernels"/> keeps a chunk of rows off the chunked prompt kernel
        /// (a window's re-step then rounds as its rows did).</summary>
        protected override Tensor GatedDeltaNet(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots, bool rowKernels)
            => DeviceGatedDeltaNet(q, k, v, g, beta, state, snapshots, rowKernels, null, 0)
               ?? base.GatedDeltaNet(q, k, v, g, beta, state, snapshots);

        /// <summary>A verify window's recurrence: its rows' outputs on the decode rows' kernels, saving its scan inputs as the
        /// rows run (the kernels write them as they read them), and no state written - the live state stays the one before
        /// the window, read once (it had been saved, then overwritten by the window's last state: three passes over every
        /// layer's state, 37.6 against the direct engine's 17 us a layer of a Qwen3.8-27B 8-row window).</summary>
        protected override Tensor GatedDeltaNetWindow(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, Tensor inputs,
            int inputRows)
            => DeviceGatedDeltaNet(q, k, v, g, beta, state, 0, true, inputs, inputRows)
               ?? base.GatedDeltaNetWindow(q, k, v, g, beta, state, inputs, inputRows);

        /// <summary>Tests: a batched verify's sequences' preps and gated norms run each sequence's own region.</summary>
        internal bool PrepSequencesDisabledForTests { get; set; }

        /// <summary>Layers whose sequences' delta-rule preps ran in one launch, and whose gated norms did (tests check them).</summary>
        internal long PrepSequenceLaunches { get; private set; }

        internal long GatedNormSequenceLaunches { get; private set; }

        /// <summary>
        /// Several sequences' delta-rule preps of one layer (<see cref="GraphFusion.DeltaNetPreps"/>) in one launch, each
        /// sequence's conv input written into its conv history (the region's copies): each value is that of the sequence's
        /// own prep (the per-row kernel's, ts_graph_deltanet_prep_f32). Four Qwen3.8-27B sequences' 8-row windows had taken a
        /// prep and a history copy each a layer, 0.9 of a verify step's 28 ms on an RTX PRO 4500. False (the ops run) unless
        /// every sequence's window has the same shape and pitches, on F32 operands of this device where the prep reads them.
        /// </summary>
        private bool TryDeltaNetPreps(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            int n = ip != null && ip.Length >= 5 ? (int)ip[4] : 0;
            // With ip[5] set each sequence's inputs carry its window's saved-input planes too (six a sequence).
            bool planes = ip != null && ip.Length >= 6 && ip[5] != 0;
            int per = planes ? 6 : 5;
            if (kernels is not { TakesPrepSequences: true } || n < 1 || n > CudaGraphKernels.PrepSequences || inputs.Length != per * n + 3
                || results.Length != 5 * n)
                return false;
            var cuda = (CudaAllocator)Allocator;
            if (Array.Exists(inputs, t => t == null || t.Storage is not CudaStorage st || st.DeviceId != cuda.DeviceId || t.ElementType != DType.Float32))
                return false;
            int dk = (int)ip[0], kHeads = (int)ip[1], dv = (int)ip[2], vHeads = (int)ip[3];
            float eps = fp != null && fp.Length > 0 ? fp[0] : 1e-6f;
            Tensor convW = inputs[per * n], dtT = inputs[per * n + 1], aT = inputs[per * n + 2];
            int channels = (int)inputs[0].Sizes[0], convRows = (int)inputs[0].Sizes[^1], width = (int)convW.Sizes[^1];
            int rows = (int)(inputs[1].ElementCount() / Math.Max(1, channels));
            long qkvPitch = 0, abPitch = 0;
            if (dk != dv || dk % 32 != 0 || dk > 1024 || channels != (2 * kHeads + vHeads) * dk || rows < 1
                || CudaGraphKernels.TakesTiledDeltaNetPrep(convRows, width, dk, rows)
                || convW.ElementCount() != (long)channels * width || !convW.IsContiguous() || !dtT.IsContiguous() || !aT.IsContiguous())
                return false;
            // A window's saved-input planes ([save rows] tall: q | k [t][kHeads][dk], v [t][vHeads][dv], g | beta [t][vHeads]).
            long saveRows = 0;
            for (int j = 0; j < n; j++)
            {
                Tensor window = inputs[per * j], qkv = inputs[per * j + 1], alpha = inputs[per * j + 2], beta = inputs[per * j + 3],
                    hist = inputs[per * j + 4];
                if (!window.IsContiguous() || window.ElementCount() != (long)channels * convRows || window.Sizes[^1] != convRows
                    || qkv.ElementCount() != (long)channels * rows || alpha.ElementCount() != (long)rows * vHeads
                    || beta.ElementCount() != (long)rows * vHeads || !hist.IsContiguous() || hist.ElementCount() != (long)channels * (convRows + rows)
                    || !TryRows(qkv, channels, out long jq) || !TryRows(alpha, vHeads, out long ja) || !TryRows(beta, vHeads, out long jb)
                    || ja != jb || (j > 0 && (jq != qkvPitch || ja != abPitch)))
                    return false;
                (qkvPitch, abPitch) = (jq, ja);
                if (planes)
                {
                    Tensor saved = inputs[per * j + 5];
                    long rowFloats = (long)channels + 2L * vHeads, js = saved.ElementCount() / rowFloats;
                    if (!saved.IsContiguous() || saved.ElementCount() % rowFloats != 0 || js < rows || (j > 0 && js != saveRows))
                        return false;
                    saveRows = js;
                }
            }
            IntPtr P(Tensor t) => ((CudaStorage)t.Storage).DevicePtrAtElement(t.StorageOffset);
            foreach (Tensor t in inputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            bool blockRows = kernels.TakesPrepSequences2 && rows <= CudaGraphKernels.PrepSequences2Rows && convRows == width - 1
                && width <= CudaGraphKernels.PrepSequences2Width && dk <= 256;
            if (planes && !blockRows) return false;
            long qkFloats = (long)rows * kHeads * dk, vFloats = (long)rows * vHeads * dv, gFloats = (long)rows * vHeads;
            Tensor[] outs = null;
            if (!planes)
            {
                long total = (long)n * rows;
                outs = new[]
                {
                    new Tensor(Allocator, DType.Float32, total, kHeads, dk), new Tensor(Allocator, DType.Float32, total, kHeads, dk),
                    new Tensor(Allocator, DType.Float32, total, vHeads, dv), new Tensor(Allocator, DType.Float32, total, vHeads, 1),
                    new Tensor(Allocator, DType.Float32, total, vHeads, 1),
                };
                foreach (Tensor t in outs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            }
            // Sequence j's q, k, v, g and beta: its rows of the shared outputs, or the start of each of its saved-input planes.
            long[] PlaneAt(int j)
            {
                if (!planes) return new[] { j * qkFloats, j * qkFloats, j * vFloats, j * gFloats, j * gFloats };
                long q = saveRows * kHeads * dk, v = saveRows * vHeads * dv, g = saveRows * vHeads;
                return new[] { 0, q, 2 * q, 2 * q + v, 2 * q + v + g };
            }
            Tensor OutOf(int j, int o) => planes ? inputs[per * j + 5] : outs[o];
            cuda.Context.MakeCurrent();
            try
            {
                if (blockRows)
                {
                    var args = new CudaGraphKernels.PrepSequences2Args();
                    unsafe
                    {
                        for (int j = 0; j < n; j++)
                        {
                            long[] at = PlaneAt(j);
                            args.Window[j] = (long)P(inputs[per * j]);
                            args.Qkv[j] = (long)P(inputs[per * j + 1]);
                            args.Alpha[j] = (long)P(inputs[per * j + 2]);
                            args.Beta[j] = (long)P(inputs[per * j + 3]);
                            args.ConvIn[j] = (long)P(inputs[per * j + 4]);
                            args.Q[j] = (long)(P(OutOf(j, 0)) + (nint)(at[0] * 4));
                            args.K[j] = (long)(P(OutOf(j, 1)) + (nint)(at[1] * 4));
                            args.V[j] = (long)(P(OutOf(j, 2)) + (nint)(at[2] * 4));
                            args.G[j] = (long)(P(OutOf(j, 3)) + (nint)(at[3] * 4));
                            args.BetaOut[j] = (long)(P(OutOf(j, 4)) + (nint)(at[4] * 4));
                        }
                    }
                    kernels.LaunchDeltaNetPrepSequences2(args, n, P(convW), P(dtT), P(aT), channels, convRows, width, dk, kHeads, vHeads, rows,
                        eps, qkvPitch, abPitch, cuda.Stream.Handle);
                    PrepSequence2Launches++;
                }
                else
                {
                    var args = new CudaGraphKernels.PrepSequencesArgs();
                    unsafe
                    {
                        for (int j = 0; j < n; j++)
                        {
                            args.Window[j] = (long)P(inputs[per * j]);
                            args.Qkv[j] = (long)P(inputs[per * j + 1]);
                            args.Alpha[j] = (long)P(inputs[per * j + 2]);
                            args.Beta[j] = (long)P(inputs[per * j + 3]);
                            args.ConvIn[j] = (long)P(inputs[per * j + 4]);
                        }
                    }
                    kernels.LaunchDeltaNetPrepSequences(args, n, P(convW), P(dtT), P(aT), P(outs[0]), P(outs[1]), P(outs[2]), P(outs[3]),
                        P(outs[4]), channels, convRows, width, dk, kHeads, vHeads, rows, eps, qkvPitch, abPitch, cuda.Stream.Handle);
                }
                long[][] shapes = { new long[] { rows, kHeads, dk }, new long[] { rows, kHeads, dk }, new long[] { rows, vHeads, dv },
                    new long[] { rows, vHeads, 1 }, new long[] { rows, vHeads, 1 } };
                long[] counts = { qkFloats, qkFloats, vFloats, gFloats, gFloats };
                for (int j = 0; j < n; j++)
                {
                    ((CudaStorage)inputs[per * j + 4].Storage).MarkDeviceModified();
                    long[] at = PlaneAt(j);
                    for (int o = 0; o < 5; o++)
                    {
                        Tensor home = OutOf(j, o);
                        ((CudaStorage)home.Storage).MarkDeviceModified();
                        using Tensor flat = home.View(home.ElementCount());
                        using Tensor part = flat.Narrow(0, at[o], counts[o]);
                        results[5 * j + o] = part.View(shapes[o]);
                    }
                }
            }
            finally
            {
                if (outs != null) foreach (Tensor t in outs) t.Dispose();
            }
            if (planes) PrepIntoSavedInputs++;
            PrepSequenceLaunches++;
            return true;
        }

        /// <summary>Several sequences' preps that wrote their q, k, v and gates into their windows' saved-input planes (the scan then
        /// saves nothing), and those that ran a block a head over every row (tests check them).</summary>
        internal long PrepIntoSavedInputs { get; private set; }

        internal long PrepSequence2Launches { get; private set; }

        /// <summary>
        /// Several sequences' gated norms of one layer and their rows' concatenation (<see cref="GraphFusion.GatedRmsNorms"/>) in
        /// one launch into the concatenation: each row's values are those of its sequence's own norm (ts_graph_gated_rms_norm_f32).
        /// False (the ops run) unless every sequence's rows have the same shape and z pitch.
        /// </summary>
        private bool TryGatedRmsNorms(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            CudaGraphKernels kernels = Kernels;
            int n = ip != null && ip.Length >= 2 ? (int)ip[1] : 0;
            if (kernels is not { TakesPrepSequences: true } || n < 1 || n > CudaGraphKernels.PrepSequences || inputs.Length != 2 * n + 1
                || results.Length != 1)
                return false;
            var cuda = (CudaAllocator)Allocator;
            if (Array.Exists(inputs, t => t == null || t.Storage is not CudaStorage st || st.DeviceId != cuda.DeviceId || t.ElementType != DType.Float32))
                return false;
            bool sigmoidGate = ip[0] != 0;
            float eps = fp != null && fp.Length > 0 ? fp[0] : 1e-6f;
            Tensor w = inputs[2 * n];
            int d = (int)w.ElementCount();
            Tensor y0 = inputs[0];
            int heads = y0.DimensionCount >= 2 ? (int)y0.Sizes[^2] : 1;
            if (d % 32 != 0 || d > 1024 || !w.IsContiguous() || y0.ElementCount() % d != 0)
                return false;
            int rows = (int)(y0.ElementCount() / d);
            long zPitch = 0;
            for (int j = 0; j < n; j++)
            {
                Tensor y = inputs[2 * j], z = inputs[2 * j + 1];
                if (!y.IsContiguous() || y.ElementCount() != (long)rows * d || y.Sizes[^1] != d || (y.DimensionCount >= 2 ? (int)y.Sizes[^2] : 1) != heads
                    || z.ElementCount() != y.ElementCount() || !TryRows(z, (long)heads * d, out long jz) || (j > 0 && jz != zPitch))
                    return false;
                zPitch = jz;
            }
            if (rows % heads != 0) return false;
            IntPtr P(Tensor t) => ((CudaStorage)t.Storage).DevicePtrAtElement(t.StorageOffset);
            foreach (Tensor t in inputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            long tokens = rows / heads;
            results[0] = new Tensor(Allocator, DType.Float32, n * tokens, (long)heads * d);
            ((CudaStorage)results[0].Storage).EnsureDeviceCurrent();
            var args = new CudaGraphKernels.GatedNormSequencesArgs();
            unsafe
            {
                for (int j = 0; j < n; j++)
                {
                    args.Y[j] = (long)P(inputs[2 * j]);
                    args.Z[j] = (long)P(inputs[2 * j + 1]);
                }
            }
            cuda.Context.MakeCurrent();
            kernels.LaunchGatedRmsNormSequences(args, n, P(w), P(results[0]), rows, d, eps, heads, zPitch, sigmoidGate, cuda.Stream.Handle);
            ((CudaStorage)results[0].Storage).MarkDeviceModified();
            GatedNormSequenceLaunches++;
            return true;
        }

        /// <summary>
        /// Several sequences' verify-window scans of one layer (<see cref="GraphFusion.DeltaNetScans"/>) in one launch: each
        /// sequence's window as <see cref="GatedDeltaNetWindow"/> runs it alone (its rows' outputs on the scan kernel, its inputs
        /// saved, its state read and left), the sequences' buffers by value, so every value is its own launch's. Four
        /// Qwen3.8-27B sequences' 8-row windows had taken a launch each: 192 of a verify step's kernels, 3.0 of its 28 ms on an
        /// RTX PRO 4500, where the direct engine's one scan over the sequences took 1.6. False (the ops run) unless every
        /// sequence is one window of the same shape the window form takes.
        /// </summary>
        private bool TryDeltaNetScans(Tensor[] inputs, long[] ip, Tensor[] results)
        {
            int n = ip != null && ip.Length > 0 ? (int)ip[0] : 0;
            CudaGraphKernels kernels = Kernels;
            if (kernels is not { TakesGdnScanSequences: true } || n < 1 || inputs.Length != 7 * n || results.Length != n || ip.Length < 1 + n)
                return false;
            var cuda = (CudaAllocator)Allocator;
            int s = 0, heads = 0, keyHeads = 0, tokens = 0;
            bool kda = false;
            for (int j = 0; j < n; j++)
            {
                Tensor q = inputs[7 * j], v = inputs[7 * j + 2], g = inputs[7 * j + 3], save = inputs[7 * j + 6];
                long[] nq = Ne(q), nv = Ne(v), ng = Ne(g);
                int js = (int)nv[0], jh = (int)nv[1], jt = (int)nv[2], jk = (int)nq[1], inputRows = (int)ip[1 + j];
                bool jkda = ng[0] == js && js > 1;
                if (j == 0) (s, heads, tokens, keyHeads, kda) = (js, jh, jt, jk, jkda);
                if (js != s || jh != heads || jt != tokens || jk != keyHeads || jkda != kda || nv[3] != 1 || s % 32 != 0 || s > 256
                    || nq[0] != s || keyHeads < 1 || heads % keyHeads != 0 || tokens < 2 || tokens > inputRows)
                    return false;
                for (int i = 0; i < 7; i++)
                {
                    Tensor t = inputs[7 * j + i];
                    if (t?.Storage is not CudaStorage st || st.DeviceId != cuda.DeviceId || !t.IsContiguous() || t.ElementType != DType.Float32)
                        return false;
                }
                if (save.ElementCount() < CudaGraphKernels.GatedDeltaNetInputFloats(inputRows, s, heads, keyHeads, kda))
                    return false;
            }
            // Every sequence's saved inputs hold the same rows (the kernel's planar regions are that many tokens long).
            for (int j = 1; j < n; j++)
                if (ip[1 + j] != ip[1]) return false;
            long rowFloats = (long)tokens * heads * s;
            IntPtr P(Tensor t) => ((CudaStorage)t.Storage).DevicePtrAtElement(t.StorageOffset);
            // Sequence j's q, k, v, g and beta at the starts of its saved-input planes (scalar gates; planes ip[1 + j] rows tall).
            bool InSavedPlanes(int j)
            {
                if (kda) return false;
                long rows = ip[1 + j], q = rows * keyHeads * s, v = rows * heads * s, g = rows * heads;
                Tensor save = inputs[7 * j + 6];
                if (!ReferenceEquals(save.Storage, inputs[7 * j].Storage)) return false;
                long[] at = { 0, q, 2 * q, 2 * q + v, 2 * q + v + g };
                for (int i = 0; i < 5; i++)
                    if (!ReferenceEquals(inputs[7 * j + i].Storage, save.Storage) || inputs[7 * j + i].StorageOffset != save.StorageOffset + at[i])
                        return false;
                return true;
            }
            foreach (Tensor t in inputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            for (int j = 0; j < n; j++)
            {
                results[j] = new Tensor(Allocator, DType.Float32, rowFloats);
                ((CudaStorage)results[j].Storage).EnsureDeviceCurrent();
            }
            cuda.Context.MakeCurrent();
            for (int first = 0; first < n; first += CudaGraphKernels.GdnScanSequences)
            {
                int count = Math.Min(CudaGraphKernels.GdnScanSequences, n - first);
                var args = new CudaGraphKernels.GdnScanSequencesArgs();
                unsafe
                {
                    for (int z = 0; z < count; z++)
                    {
                        int j = first + z;
                        args.Q[z] = (long)P(inputs[7 * j]);
                        args.K[z] = (long)P(inputs[7 * j + 1]);
                        args.V[z] = (long)P(inputs[7 * j + 2]);
                        args.G[z] = (long)P(inputs[7 * j + 3]);
                        args.Beta[z] = (long)P(inputs[7 * j + 4]);
                        args.State[z] = (long)P(inputs[7 * j + 5]);
                        args.Out[z] = (long)P(results[j]);
                        // Inputs already in the saved-input planes (the prep region wrote them there): nothing to save.
                        args.Save[z] = InSavedPlanes(j) ? 0 : (long)P(inputs[7 * j + 6]);
                    }
                }
                kernels.LaunchGatedDeltaNetScanSequences(args, count, s, heads, keyHeads, tokens, kda, (int)ip[1], cuda.Stream.Handle);
            }
            for (int j = 0; j < n; j++)
            {
                ((CudaStorage)results[j].Storage).MarkDeviceModified();
                ((CudaStorage)inputs[7 * j + 6].Storage).MarkDeviceModified();
            }
            DeltaNetScanRegions++;
            return true;
        }

        /// <summary>Regions of several sequences' scans run in one launch (<see cref="TryDeltaNetScans"/>; tests check it ran).</summary>
        internal long DeltaNetScanRegions { get; private set; }

        /// <param name="snapshots">0: the rows' outputs alone (a verify window saving its inputs), no state written.</param>
        private Tensor DeviceGatedDeltaNet(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots, bool rowKernels,
            Tensor saveInputs, int inputRows)
        {
            long[] nq = Ne(q), nv = Ne(v), ng = Ne(g);
            int s = (int)nv[0], heads = (int)nv[1], tokens = (int)nv[2], sequences = (int)nv[3], keyHeads = (int)nq[1];
            int slots = saveInputs != null ? 0 : Math.Max(1, snapshots);
            bool kda = ng[0] == s && s > 1;
            CudaGraphKernels kernels = s % 32 == 0 && s <= 256 && nq[0] == s && heads % keyHeads == 0 ? Kernels : null;
            Tensor[] inputs = { q, k, v, g, beta, state };
            if (kernels == null || Array.Exists(inputs, t => t.Storage is not CudaStorage || !t.IsContiguous() || t.ElementType != DType.Float32))
                return null;
            var cuda = (CudaAllocator)Allocator;
            bool saving = saveInputs != null;
            if (saving && (sequences != 1 || tokens > inputRows || tokens < 2
                || saveInputs.Storage is not CudaStorage si || si.DeviceId != cuda.DeviceId || !saveInputs.IsContiguous()
                || saveInputs.ElementType != DType.Float32
                || saveInputs.ElementCount() < CudaGraphKernels.GatedDeltaNetInputFloats(inputRows, s, heads, keyHeads, kda)))
                return null;

            long rowFloats = (long)sequences * tokens * heads * s;
            long total = rowFloats + (long)slots * sequences * heads * s * s;
            // A decode row whose state is the tail of a [row outputs | state] buffer (a slot's backing): the result goes
            // there, the new state over the old (each warp reads its state row before writing it back), and the alias
            // that follows finds it in place - a 1 MB state copy per layer and token otherwise (Qwen3.5-0.8B: 32% of
            // the decode GPU time).
            bool inPlace = slots == 1 && tokens == 1 && sequences == 1 && state.Storage is CudaStorage held
                && state.StorageOffset == rowFloats && held.ElementCount == total && held.DeviceId == cuda.DeviceId;
            // A verify window's result goes where its alias names (the request's verify buffer): the window had copied its
            // rows and its state after every row there, 12.7 MB a layer of a 4-row window of Qwen3.8 Flash Next (1.05 ms).
            // A commit's re-step of a window's kept rows on the live state (one slot, one sequence) runs over the state where
            // the alias puts the result's state part: each warp reads its state rows before it writes them.
            Tensor into = inPlace || slots == 0 ? null : AliasDestination(total);
            if (into != null && (into.Storage is not CudaStorage target || target.DeviceId != cuda.DeviceId
                || Array.Exists(inputs, t => ReferenceEquals(t.Storage, into.Storage)
                    && !(ReferenceEquals(t, state) && slots == 1 && sequences == 1 && t.StorageOffset == into.StorageOffset + rowFloats))))
            {
                into.Dispose();
                into = null;
            }
            Tensor result = inPlace
                ? new Tensor(new[] { total }, new[] { 1L }, state.Storage, 0)
                : into ?? new Tensor(Allocator, DType.Float32, total);
            foreach (Tensor t in inputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            var output = (CudaStorage)result.Storage;
            output.EnsureDeviceCurrent();
            IntPtr P(Tensor t) => ((CudaStorage)t.Storage).DevicePtrAtElement(t.StorageOffset);
            cuda.Context.MakeCurrent();
            // A prompt chunk of 128-wide heads with one state slot runs in chunks of 16 rows on the tensor cores (the WY
            // form; 2.9 ms a layer for 3.6K rows on the rows4 kernel, Qwen3.8-27B on an RTX PRO 4500).
            IntPtr inputsAt = saving ? P(saveInputs) : IntPtr.Zero;
            if (saving) ((CudaStorage)saveInputs.Storage).EnsureDeviceCurrent();
            if (!rowKernels && tokens > 1 && slots == 1 && !kda && s == CudaSsmPrefillKernels.GdnHeadDim
                && cuda.SsmPrefillKernels is { RunsGatedDeltaNetChunks: true } ssm)
                ssm.LaunchGatedDeltaNetChunks(P(q), P(k), P(v), P(g), P(beta), P(state), output.DevicePtrAtElement(result.StorageOffset + rowFloats),
                    P(result), keyHeads, heads, tokens, sequences, cuda.Stream.Handle);
            // A chunk of rows reads each token's q and k once per four state rows; a decode row keeps the one-row kernel.
            else if (tokens > 1)
                kernels.LaunchGatedDeltaNetRows4(P(q), P(k), P(v), P(g), P(beta), P(state), P(result),
                    s, heads, keyHeads, tokens, sequences, slots, kda, cuda.Stream.Handle, IntPtr.Zero, inputsAt, inputRows);
            else
                kernels.LaunchGatedDeltaNet(P(q), P(k), P(v), P(g), P(beta), P(state), P(result),
                    s, heads, keyHeads, tokens, sequences, slots, kda, cuda.Stream.Handle, IntPtr.Zero, inputsAt, inputRows);
            output.MarkDeviceModified();
            if (saving) ((CudaStorage)saveInputs.Storage).MarkDeviceModified();
            return result;
        }

        /// <summary>
        /// A SwiGLU feed-forward with a fused gate|up weight (<see cref="GraphFusion.SwigluFfn"/>): the gate|up product, then
        /// silu(gate) * up read from its rows in place (the region's ops copied both halves whole first: 0.5 GB a layer
        /// for a 3.6K-token prompt of Qwen3.8-27B), and the down product. An NVFP4 down projection on the FP4 tensor cores
        /// takes the activation straight into its quantized planes; prompt rows of an NVFP4 gate|up on the TMA-fed GEMM
        /// get the activation from its epilogue instead of the [rows, 2 ff] product. False (the ops run) for separate gate
        /// and up weights.
        /// </summary>
        private bool TrySwigluFfn(Tensor[] inputs, IGraphWeight[] weights, long[] ip, Tensor[] results)
        {
            if (ip != null && ip.Length > 0 && ip[0] == 1) return false;
            // The biased form (ip[1] = 1) runs as its ops: the kernels have no bias terms.
            if (ip != null && ip.Length > 1 && ip[1] != 0) return false;
            if (weights.Length < 3 || weights[1] is not { } gateUp || weights[2] is not { } down) return false;
            Tensor x = inputs[0];
            long ff = gateUp.Ne1 / 2;
            if (x?.Storage is not CudaStorage || x.ElementType != DType.Float32 || !x.IsContiguous() || gateUp.Ne2 > 1 || down.Ne2 > 1
                || gateUp.Ne1 % 2 != 0 || down.Ne0 != ff || x.ElementCount() % gateUp.Ne0 != 0 || ff > int.MaxValue)
                return false;
            var cuda = (CudaAllocator)Allocator;
            long rows = x.ElementCount() / gateUp.Ne0;
            using Tensor x2 = x.View(rows, gateUp.Ne0);
            // Rows of an NVFP4 gate|up on the FP4 tensor cores (prompt rows on the TMA GEMM, a batched verify's on the cp.async
            // GEMM's paired tiles): the activation straight from the GEMM's epilogue, half the bytes a [rows, 2 ff] product
            // writes and its SwiGLU reads back (and x's planes straight from the add and norm that make x, where they were
            // deferred). Four Qwen3.8-27B requests' 32-row verify: 64 SwiGLU passes over 2 ff, 0.59 ms of the step, where
            // 038fb303's engine quantized the down projection's input from its gate|up GEMM's SwiGLU epilogue.
            if (cuda.Nvfp4ActivationRows(rows) && cuda.Fp4Kernels != null)
            {
                Tensor swiglu = DeferredNormProduct(gateUp, x2, swiGluFfn: true);
                if (swiglu == null)
                {
                    ReadNow(x2);
                    swiglu = new Tensor(Allocator, DType.Float32, rows, ff);
                    if (!CudaQuantizedOps.TryAddmmGateUpSwiGluNvfp4(swiglu, x2, gateUp.CacheKey, gateUp.Data, gateUp.Format, gateUp.Ne0,
                            gateUp.Ne1, gateUp.Bytes))
                    {
                        swiglu.Dispose();
                        swiglu = null;
                    }
                }
                if (swiglu != null)
                {
                    results[0] = QuantizedMatMul(down, swiglu);
                    swiglu.Dispose();
                    return true;
                }
            }
            using Tensor gu = QuantizedMatMul(gateUp, x2);   // [rows, 2 ff], gate first (x2 read there)
            var y = new Tensor(Allocator, DType.Float32, rows, down.Ne1);
            if (CudaQuantizedOps.TryAddmmSwiGluNvfp4(y, gu, down.CacheKey, down.Data, down.Format, down.Ne0, down.Ne1, down.Bytes))
            {
                results[0] = y;
                return true;
            }
            y.Dispose();
            using var act = new Tensor(Allocator, DType.Float32, rows, ff);
            Launch(new[] { gu }, act, (_, stream) => cuda.Kernels.LaunchSiLUMulSplitF32(Ptr(gu), Ptr(act), checked((int)rows), (int)ff, stream));
            results[0] = QuantizedMatMul(down, act);
            return true;
        }

        /// <summary>Rotary regions this executor served itself (tests).</summary>
        internal long DitRopesServedForTests;

        // The half tables of the last rotary table pair served (cos[j] and sin[j] of a row's first half; NeoX tables repeat
        // them in the second), keyed by the host arrays a run binds (every region of the run reads the same ones), or null
        // where the pair is not NeoX.
        private float[] _ropeCosKey, _ropeSinKey;
        private Tensor _ropeCosHalf, _ropeSinHalf;
        private bool _ropeNeox;

        /// <summary>
        /// <see cref="GraphFusion.TableRopeQkNorm"/> with the attention it feeds (Ip[2] = 1), where the executor serves that
        /// attention (<see cref="TensorGraphExecutor.ServesDitAttention"/>), as the retired direct CUDA DiT ran its q/k prep:
        /// each of q and k copied out of the projection, RMS-normed with its weight over each head (one kernel), and rotated in
        /// place on its first rot dims (ts_neox_rope_flat_f32, the half tables of a NeoX table pair: cos and sin repeat over
        /// a row's two halves, checked on the tables' host values), then <see cref="TryDitAttention"/>. A table pair whose
        /// halves differ is rotated on the host instead (no family emits one), so the attention is never left to the region's
        /// ops. The region's ops normed, multiplied by the weight, swapped the halves and multiplied and added the tables as
        /// tensors of their own: about 0.04 s a step at 2,250 tokens. False (the ops run) for the form without the attention
        /// (it holds none) or any other layout.
        /// </summary>
        private bool TryTableRopeQkNormAttention(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            if (ip == null || ip.Length < 3 || ip[2] != 1 || fp == null || fp.Length < 3 || results.Length < 1) return false;
            long norms = ip[1];
            if (inputs.Length != 5 + ((norms & 1) != 0 ? 1 : 0) + ((norms & 2) != 0 ? 1 : 0)) return false;
            int at = 0;
            Tensor q = inputs[at++], k = inputs[at++];
            Tensor qNorm = (norms & 1) != 0 ? inputs[at++] : null, kNorm = (norms & 2) != 0 ? inputs[at++] : null;
            int cosAt = at++, sinAt = at++;
            if (at != inputs.Length - 1) return false;
            Tensor cos = inputs[cosAt], sinSigned = inputs[sinAt], v = inputs[at];
            using Tensor q3 = Rows3(q), k3 = Rows3(k);
            if (q3 == null || k3 == null || v == null || q3.ElementType != DType.Float32 || k3.ElementType != DType.Float32
                || cos == null || sinSigned == null || cos.ElementType != DType.Float32 || sinSigned.ElementType != DType.Float32)
                return false;
            long rows = q3.Sizes[0], heads = q3.Sizes[1], d = q3.Sizes[2], rot = ip[0];
            if (k3.Sizes[0] != rows || k3.Sizes[1] != heads || k3.Sizes[2] != d || rot <= 0 || rot % 2 != 0 || rot > d
                || cos.ElementCount() != rows * rot || sinSigned.ElementCount() != rows * rot
                || (qNorm != null && qNorm.ElementCount() != d) || (kNorm != null && kNorm.ElementCount() != d)
                || rows > int.MaxValue || heads > int.MaxValue || d > int.MaxValue)
                return false;
            float[] hostCos = RegionInputFloats(cosAt) ?? cos.GetElementsAsFloat(checked((int)(rows * rot)));
            float[] hostSin = RegionInputFloats(sinAt) ?? sinSigned.GetElementsAsFloat(checked((int)(rows * rot)));
            if (hostCos.LongLength != rows * rot || hostSin.LongLength != rows * rot) return false;
            HalfTables(hostCos, hostSin, rows, (int)rot);
            // q or k normed and rotated [rows, heads, d]; null where a kernel declines (the region's ops run).
            Tensor Prepared(Tensor x3, Tensor weight)
            {
                using Tensor x = x3.IsContiguous() ? x3.CopyRef() : Ops.NewContiguous(x3);
                using Tensor flat = x.View(rows * heads, d);
                var normed = new Tensor(Allocator, DType.Float32, rows, heads, d);
                try
                {
                    bool done;
                    using (Tensor normedFlat = normed.View(rows * heads, d))
                        done = CudaKernelOps.TryRMSNorm(normedFlat, flat, weight, null, fp[0]);
                    if (done && _ropeNeox)
                        done = CudaKernelOps.TryNeoxRopeFlat(normed, _ropeCosHalf, _ropeSinHalf, (int)heads, (int)rows, (int)d, (int)(rot / 2));
                    else if (done)
                        RotateOnHost(normed, hostCos, hostSin, rows, heads, d, rot);
                    if (done) return normed;
                    normed.Dispose();
                    return null;
                }
                catch { normed.Dispose(); throw; }
            }
            using Tensor qr = Prepared(q3, qNorm);
            if (qr == null) return false;
            using Tensor kr = Prepared(k3, kNorm);
            if (kr == null || !TryDitAttention(new[] { qr, kr, v }, new[] { fp[1], fp[2] }, results)) return false;
            DitRopesServedForTests++;
            return true;
        }

        /// <summary>The device half tables of a NeoX rotary pair (see <see cref="TryTableRopeQkNormAttention"/>), made once a pair
        /// of host arrays; <see cref="_ropeNeox"/> false where the halves differ.</summary>
        private void HalfTables(float[] cos, float[] sinSigned, long rows, int rot)
        {
            if (ReferenceEquals(cos, _ropeCosKey) && ReferenceEquals(sinSigned, _ropeSinKey)) return;
            _ropeCosHalf?.Dispose();
            _ropeSinHalf?.Dispose();
            (_ropeCosHalf, _ropeSinHalf, _ropeCosKey, _ropeSinKey) = (null, null, cos, sinSigned);
            int half = rot / 2;
            var c = new float[rows * half];
            var sn = new float[rows * half];
            bool neox = true;
            for (long r = 0; r < rows && neox; r++)
                for (int j = 0; j < half; j++)
                {
                    long a = r * rot + j, b = a + half;
                    // cos repeats over the halves, and the signed sine is [-sin, sin] of one angle (bit for bit: -0 for +0).
                    if (BitConverter.SingleToInt32Bits(cos[a]) != BitConverter.SingleToInt32Bits(cos[b])
                        || BitConverter.SingleToInt32Bits(sinSigned[a]) != BitConverter.SingleToInt32Bits(-sinSigned[b]))
                    {
                        neox = false;
                        break;
                    }
                    c[r * half + j] = cos[a];
                    sn[r * half + j] = sinSigned[b];
                }
            _ropeNeox = neox;
            if (!neox) return;
            _ropeCosHalf = new Tensor(Allocator, DType.Float32, rows, half);
            _ropeCosHalf.SetElementsAsFloat(c);
            _ropeSinHalf = new Tensor(Allocator, DType.Float32, rows, half);
            _ropeSinHalf.SetElementsAsFloat(sn);
        }

        /// <summary>The region ops' rotation on the host, for a table pair that is not NeoX: x * cos + [x2, x1] * sinSigned on
        /// each head's first rot dims of x [rows, heads, d] (contiguous), in place.</summary>
        private static void RotateOnHost(Tensor x, float[] cos, float[] sinSigned, long rows, long heads, long d, long rot)
        {
            float[] values = x.GetElementsAsFloat(checked((int)x.ElementCount()));
            long half = rot / 2;
            var rotated = new float[rot];
            for (long r = 0; r < rows; r++)
                for (long h = 0; h < heads; h++)
                {
                    long at = (r * heads + h) * d, table = r * rot;
                    for (long i = 0; i < rot; i++)
                    {
                        float swapped = i < half ? values[at + i + half] : values[at + i - half];
                        rotated[i] = values[at + i] * cos[table + i] + swapped * sinSigned[table + i];
                    }
                    Array.Copy(rotated, 0, values, at, rot);
                }
            x.SetElementsAsFloat(values);
        }

        /// <summary>
        /// <see cref="GraphFusion.AdaLnModulate"/> where the executor serves it (<see cref="TensorGraphExecutor.ServesDitModulation"/>)
        /// as the retired direct CUDA DiT ran it: the RMS norm with its weight (one kernel), then each segment's rows
        /// x (1 + scale) + shift in place (ts_wan_modulate_f32). False (the region's ops run) for any other layout.
        /// </summary>
        private bool TryAdaLnModulate(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            if (ip is { Length: > 2 } && ip[2] == 1) return TryLayerNormModulate(inputs, ip, fp, results);
            if (inputs.Length != 4 || ip == null || ip.Length < 2 || fp == null || fp.Length < 1 || results.Length < 1) return false;
            Tensor w = inputs[1];
            if (w == null || inputs[2] == null || w.ElementCount() == 0) return false;
            long hidden = w.ElementCount();
            using Tensor x = Rows2(inputs[0], hidden), mods = Rows2(inputs[2], hidden);
            if (x == null || mods == null || !w.IsContiguous()) return false;
            long rows = x.Sizes[0];
            if (!TryRegionSegments(3, rows, mods.Sizes[0], Math.Max(ip[0], ip[1]), out var segments)) return false;
            var y = new Tensor(Allocator, DType.Float32, rows, hidden);
            try
            {
                if (!CudaKernelOps.TryRMSNorm(y, x, w, null, fp[0])) { y.Dispose(); return false; }
                foreach (var (start, count, column) in segments)
                {
                    using Tensor shift = mods.Narrow(0, column + ip[0], 1), scale = mods.Narrow(0, column + ip[1], 1);
                    if (!CudaWanOps.TryModulateRows(y, y, shift, scale, start, count)) { y.Dispose(); return false; }
                }
            }
            catch { y.Dispose(); throw; }
            results[0] = y;
            DitModulationsServedForTests++;
            return true;
        }

        /// <summary>
        /// <see cref="GraphFusion.AdaLnModulate"/>'s layer-norm form (Ip[2] = 1: inputs x, mods and the segment table) as the
        /// retired direct Wan DiT ran it: the layer norm over the rows with a gain of ones (DirectOps.LayerNorm), then each
        /// segment's rows x (1 + scale) + shift in place (ts_wan_modulate_rows).
        /// </summary>
        private bool TryLayerNormModulate(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            if (inputs.Length != 3 || ip.Length < 3 || fp == null || fp.Length < 1 || results.Length < 1 || inputs[0] == null) return false;
            long hidden = inputs[0].Sizes[^1];
            using Tensor x = Rows2(inputs[0], hidden), mods = Rows2(inputs[1], hidden);
            if (x == null || mods == null || x.ElementType != DType.Float32 || mods.ElementType != DType.Float32) return false;
            long rows = x.Sizes[0];
            if (!TryRegionSegments(2, rows, mods.Sizes[0], Math.Max(ip[0], ip[1]), out var segments)) return false;
            var y = new Tensor(Allocator, DType.Float32, rows, hidden);
            try
            {
                Ops.LayerNorm(y, x, OnesOf(hidden), null, fp[0]);
                foreach (var (start, count, column) in segments)
                {
                    using Tensor shift = mods.Narrow(0, column + ip[0], 1), scale = mods.Narrow(0, column + ip[1], 1);
                    if (!CudaWanOps.TryModulateRows(y, y, shift, scale, start, count)) { y.Dispose(); return false; }
                }
            }
            catch { y.Dispose(); throw; }
            results[0] = y;
            DitModulationsServedForTests++;
            return true;
        }

        /// <summary>
        /// <see cref="GraphFusion.GatedResidual"/> without a bias or a delta where the executor serves it
        /// (<see cref="TensorGraphExecutor.ServesDitModulation"/>), as the retired direct CUDA DiTs ran it: each segment's rows
        /// += mm * gate in place (ts_wan_gate_add_f32), on the residual stream itself where the step reads it nowhere after
        /// (<see cref="TensorGraphExecutor.RegionInputDonated"/>: the retired Wan DiT's in-place residual), else on a copy of
        /// it. False (the region's ops run) for any other form.
        /// </summary>
        private bool TryGatedResidual(Tensor[] inputs, long[] ip, Tensor[] results)
        {
            if (inputs.Length != 4 || ip == null || ip.Length < 1 || (ip.Length > 1 && ip[1] != 0) || (ip.Length > 2 && ip[2] != 0)
                || results.Length < 1 || inputs[0] == null)
                return false;
            long hidden = inputs[0].Sizes[^1];
            using Tensor residual = Rows2(inputs[0], hidden), mm = Rows2(inputs[1], hidden), mods = Rows2(inputs[2], hidden);
            if (residual == null || mm == null || mods == null || mm.Sizes[0] != residual.Sizes[0]) return false;
            long rows = residual.Sizes[0];
            if (!TryRegionSegments(3, rows, mods.Sizes[0], ip[0], out var segments)) return false;
            bool inPlace = RegionInputDonated(0);
            Tensor y = inPlace ? residual.CopyRef() : Ops.NewContiguous(residual);
            try
            {
                bool first = true;
                foreach (var (start, count, column) in segments)
                {
                    using Tensor gate = mods.Narrow(0, column + ip[0], 1);
                    if (!CudaWanOps.TryGateAddRows(y, mm, gate, start, count))
                    {
                        // A refused launch writes nothing; one after another segment's in place cannot fall back to the ops.
                        if (inPlace && !first) throw new InvalidOperationException("The gated residual was refused after it began in place.");
                        y.Dispose();
                        return false;
                    }
                    first = false;
                }
            }
            catch { y.Dispose(); throw; }
            results[0] = y;
            DitModulationsServedForTests++;
            if (inPlace) ResidualsInPlaceForTests++;
            return true;
        }

        /// <summary>Gated residuals added on the residual stream itself (tests).</summary>
        internal long ResidualsInPlaceForTests { get; private set; }

        /// <summary>Score elements a chunk of query rows holds, over a group of heads, in <see cref="TryDitAttention"/> (256 MB of
        /// F32: the retired direct DiT's per-head chunk).</summary>
        private const long DitAttentionChunkScores = 64L << 20;

        /// <summary>Heads <see cref="TryDitAttention"/> takes a batched product over at once on its F32 route; past 100 GFLOP
        /// (the half-operand route) it takes one head at a time. Measured on the A40 against one head at a time: groups of eight
        /// 1-2% faster a step at 1,768 tokens (F32 products), the same at 2,250 (half operands), where one head's scores are
        /// 20 MB of scratch against eight heads' 162 MB.</summary>
        private const int DitAttentionHeadGroup = 8;

        /// <summary>
        /// A diffusion transformer's full attention (<see cref="GraphFusion.DitAttention"/>) where the executor serves it
        /// (<see cref="TensorGraphExecutor.ServesDitAttention"/>: MiniMax-H3's denoiser on direct CUDA) as batched GEMMs over
        /// groups of heads (<see cref="DitAttentionHeadGroup"/>) in chunks of query rows, at most 64M scores a chunk: scale q k^T, the row softmax and its
        /// product with v, all F32 (past 100 GFLOP the two products take IEEE-half operands, as the retired direct DiT's
        /// long-sequence route did). The products read a group's heads where they lie in q, k and v (strided-batched cuBLAS:
        /// a head's rows a row of heads apart) and write the result into the group's columns of the output, so the scratch is
        /// the chunk's scores at any length. Copying each group head-major and the result back, as this did first, cost 0.3 s
        /// a step at 2,250 tokens (an F32 copy kernel at a tenth of the device's bandwidth). The region's ops (F16 K and V,
        /// then the generic attention) held every head's scores of the whole sequence at once: 0.7 GB at 1,768 tokens, 1.1 GB
        /// at 2,250 (8% slower a step there than the retired DiT), and a 1280x768x107 clip's 35K tokens would need 274 GB.
        /// The retired DiT's own route below 100 GFLOP, a scalar streaming kernel, took 0.9 s more a step at 1,768 tokens than
        /// these products. The V scale and F16 narrowing of the region are the ggml flash path's headroom; F32 attention needs
        /// neither.
        /// </summary>
        private bool TryDitAttention(Tensor[] inputs, float[] fp, Tensor[] results)
        {
            if (inputs.Length != 3 || fp == null || fp.Length < 1 || results.Length < 1) return false;
            // [rows, heads, d] each, as a view (an operand may arrive with ggml's leading unit extent, and v as a view of the
            // stacked qkv product: RegionReadsStridedInputs).
            using Tensor q = Rows3(inputs[0]), k = Rows3(inputs[1]), v = Rows3(inputs[2]);
            if (q == null || k == null || v == null
                || q.Storage is not CudaStorage || k.Storage is not CudaStorage || v.Storage is not CudaStorage
                || q.ElementType != DType.Float32 || k.ElementType != DType.Float32 || v.ElementType != DType.Float32)
                return false;
            long sq = q.Sizes[0], sk = k.Sizes[0], heads = q.Sizes[1], hd = q.Sizes[2];
            if (k.Sizes[1] != heads || v.Sizes[1] != heads || k.Sizes[2] != hd || v.Sizes[2] != hd || v.Sizes[0] != sk
                || sq <= 0 || sk <= 0 || heads <= 0 || Math.Min(heads, DitAttentionHeadGroup) * sk > DitAttentionChunkScores)
                return false;
            float scale = fp[0];
            bool half = 4.0 * sq * sk * heads * hd > 100e9;
            // result = alpha a b over the group: in place where cuBLAS reads the layouts, else on packed copies.
            void Product(Tensor result, float alpha, Tensor a, Tensor b)
            {
                if (CudaBlas.TryAddmmBatchStrided(result, alpha, a, b, half ? CublasApi.CUBLAS_COMPUTE_32F_FAST_16F : CudaBlas.Unnamed))
                    return;
                using Tensor ac = a.IsContiguous() ? a.CopyRef() : Ops.NewContiguous(a);
                using Tensor bc = b.IsContiguous() ? b.CopyRef() : Ops.NewContiguous(b);
                using Tensor rc = result.IsContiguous() ? result.CopyRef() : new Tensor(Allocator, DType.Float32, result.Sizes);
                if (!half || !CudaHalfOperandGemm.TryAddmmBatch(rc, 0f, rc, alpha, ac, bc)) Ops.AddmmBatch(rc, 0f, rc, alpha, ac, bc);
                if (!ReferenceEquals(rc.Storage, result.Storage) || rc.StorageOffset != result.StorageOffset) Ops.Copy(result, rc);
            }
            var output = new Tensor(Allocator, DType.Float32, sq, heads * hd);
            try
            {
                using Tensor rowsOut = output.View(sq, heads, hd);
                long group = half ? 1 : DitAttentionHeadGroup;
                for (long h0 = 0; h0 < heads; h0 += group)
                {
                    long g = Math.Min(group, heads - h0);
                    // The group's heads: [group, rows, d] views (k as [group, d, keys]) and their columns of the output.
                    using Tensor qGroup = q.Narrow(1, h0, g), kGroup = k.Narrow(1, h0, g), vGroup = v.Narrow(1, h0, g);
                    using Tensor qh = qGroup.Permute(1, 0, 2), kt = kGroup.Permute(1, 2, 0), vh = vGroup.Permute(1, 0, 2);
                    using Tensor outGroup = rowsOut.Narrow(1, h0, g);
                    using Tensor outHeads = outGroup.Permute(1, 0, 2);
                    long chunk = Math.Max(1, Math.Min(sq, DitAttentionChunkScores / (g * sk)));
                    for (long q0 = 0; q0 < sq; q0 += chunk)
                    {
                        long n = Math.Min(chunk, sq - q0);
                        using Tensor qc = qh.Narrow(1, q0, n), oc = outHeads.Narrow(1, q0, n);
                        using var scores = new Tensor(Allocator, DType.Float32, g, n, sk);
                        Product(scores, scale, qc, kt);
                        Ops.Softmax(scores, scores);
                        Product(oc, 1f, scores, vh);
                    }
                }
            }
            catch
            {
                output.Dispose();
                throw;
            }
            results[0] = output;
            DitAttentionsServedForTests++;
            return true;
        }

        // ---------------------------------------------------------------- host experts

        private CudaExpertDoorbell _doorbell;

        /// <summary>A stack of offloaded experts as the device reads its tier: one pointer table per projection (an expert
        /// outside the tier keeps a null entry no kernel reads) and the tier as a byte per expert.</summary>
        private sealed class HostedTables
        {
            public Tensor Gate, Up, Down, OnDevice;
            /// <summary>The experts' own entries (device copies, mapped host bytes, or null): what a staging copy reads.</summary>
            public Tensor RestGate, RestUp, RestDown;
            /// <summary>
            /// The resting entries of Gate/Up/Down: a device expert's own, every other one a zeroed expert (the direct engines'
            /// rule), so the decode kernels take the router's ids as they are and a host route adds nothing on the device. A
            /// call's staged host experts point at staging slots until the layer's wait restores them from here.
            /// </summary>
            public Tensor HomeGate, HomeUp, HomeDown;
            /// <summary>The zeroed expert's device address (0: none; the host experts rest at their own entries).</summary>
            public long Zero;
            /// <summary>An expert's bytes per matrix, or null where they differ between experts.</summary>
            public long[] ExpertBytes;
            /// <summary>The layer's routes counted on the device since the last harvest ([experts] uint).</summary>
            public Tensor Counts;
            public IGraphExpertHost Host;
            public int Layer, Experts;
            /// <summary>The layer's stacks, and the tables' host copies (pointer words per matrix, the on-device flags):
            /// an adaptive trade rewrites them and uploads them again.</summary>
            public IGraphExpertWeights[] Sets;
            public int[][] Words;
            public byte[] Mask;
            /// <summary>A long prompt chunk's staged-ahead path (CudaGraphExecutor.PromptPrefetch): the host experts in
            /// slot order, their matrices' bytes, the tables per arena half and the generation they were built for, and
            /// the routes counted on the device since the last harvest.</summary>
            public int[] HostList;
            public long PerExpert;
            public long[] MemberBytes;
            public Tensor[][] Half;
            public long[] HalfGeneration;
            public Tensor PromptCounts;
            /// <summary>A byte per expert (in int words), 1 where the tier does not hold it (Mask not 1): the experts a
            /// prompt chunk's device plan stages (CudaGraphExecutor.PromptStage).</summary>
            public Tensor IsHost;
            /// <summary>The page locks this layer's unmapped host experts were last tried against (-1: never).</summary>
            public long MappedAtPins = -1;
            /// <summary>The layer's host experts packed in pinned host memory (the model's, <see cref="IGraphExpertHost.Copies"/>),
            /// or null: each at its place in its stack's mapping.</summary>
            public HostExpertCopies Copies;
        }

        /// <summary>A layer's tables and flags as their host copies stand, on the stream before the next step.</summary>
        private void UploadTables(HostedTables t)
        {
            var cuda = (CudaAllocator)Allocator;
            cuda.Context.MakeCurrent();
            int[][] home = HomeWords(t.Words, t.Mask, t.Zero);
            Tensor[] tables = { t.Gate, t.Up, t.Down, t.RestGate, t.RestUp, t.RestDown, t.HomeGate, t.HomeUp, t.HomeDown };
            for (int m = 0; m < tables.Length; m++)
            {
                if (tables[m] == null) continue;
                tables[m].SetElementsAsInt(m is >= 3 and < 6 ? t.Words[m % 3] : home[m % 3]);
                ((CudaStorage)tables[m].Storage).EnsureDeviceCurrent();
            }
            if (t.IsHost != null)
            {
                t.IsHost.SetElementsAsInt(HostFlagWords(t.Mask));
                ((CudaStorage)t.IsHost.Storage).EnsureDeviceCurrent();
            }
            unsafe
            {
                fixed (byte* mask = t.Mask)
                    CudaDriverApi.cuMemcpyHtoDAsync(Ptr(t.OnDevice), (IntPtr)mask, new UIntPtr((ulong)t.Mask.Length), cuda.Stream.Handle).ThrowOnError();
            }
            ((CudaStorage)t.OnDevice.Storage).MarkDeviceModified();
        }

        /// <summary>The page locks the tables' host entries were mapped against (<see cref="MapHostExpert"/>).</summary>
        private long _mappedAtPins = -1;

        /// <summary>
        /// Host experts the tables left to the host alone because their pages were not yet locked (the load locks them in the
        /// background) mapped once they are: checked between steps whenever the locked total changed, never on a recording.
        /// </summary>
        private void MapNewlyLockedExperts(HostedTables[] layers)
        {
            if (GpuMisses <= 0) return;
            long pins = CudaHostPins.PinnedBytes;
            if (pins == _mappedAtPins) return;
            _mappedAtPins = pins;
            foreach (HostedTables t in layers)
            {
                if (t.Sets == null) continue;
                bool changed = false;
                for (int e = 0; e < t.Experts; e++)
                    if (t.Mask[e] == 0)
                    {
                        MapHostExpert(t.Sets, t.Copies, e, t.Words, t.Mask);
                        changed |= t.Mask[e] != 0;
                    }
                if (changed) UploadTables(t);
            }
        }

        /// <summary>
        /// The routes the doorbell layers counted on the device, handed to their expert hosts (the routing profile and the
        /// adaptive tiers) and zeroed, at a step boundary outside a recording (<see cref="StepBoundary"/>, every
        /// <see cref="AdaptEvery"/> steps, and at disposal): every route counts, the device's as the host's, though a step
        /// whose routes all stay on the device never rings. Every layer's counts come back in one wait (a read a layer waited
        /// for the device once a layer, 48 times a round on Qwen3.8 Flash Next, and rounds now come three times as often).
        /// True when the executor has host-expert layers.
        /// </summary>
        private bool HarvestRouteCounts()
        {
            var cuda = (CudaAllocator)Allocator;
            if (CudaGraphCapture.IsCapturing(cuda)) return false;
            HarvestPromptCounts();
            HostedTables[] layers = HostedLayers();
            if (layers.Length == 0) return false;
            MapNewlyLockedExperts(layers);
            var tensors = new Tensor[layers.Length];
            var experts = new int[layers.Length];
            for (int i = 0; i < layers.Length; i++)
            {
                tensors[i] = layers[i].Counts;
                experts[i] = layers[i].Experts;
            }
            int[][] counts = TakeCounts(tensors, experts);
            var ids = new List<int>();
            for (int i = 0; i < layers.Length; i++)
                RecordCounts(layers[i], counts[i], 1f, ids);
            return true;
        }

        /// <summary>
        /// Route counts ([experts] each; a null tensor is skipped) read back and zeroed on the stream: every one in one wait
        /// through the page-locked buffer (a read a layer waited for the device once a layer, 48 times a round on Qwen3.8 Flash
        /// Next), or without that buffer a wait a layer. Outside a recording.
        /// </summary>
        private unsafe int[][] TakeCounts(Tensor[] tensors, int[] experts)
        {
            var cuda = (CudaAllocator)Allocator;
            long need = 0;
            for (int i = 0; i < tensors.Length; i++)
                if (tensors[i] != null) need += 4L * experts[i];
            cuda.Context.MakeCurrent();
            if (need > _countsHostBytes)
            {
                if (_countsHost != IntPtr.Zero) CudaDriverApi.cuMemFreeHost(_countsHost);
                _countsHostBytes = CudaDriverApi.cuMemHostAlloc(out _countsHost, new UIntPtr((ulong)need), 0) == 0 ? need : 0;
                if (_countsHostBytes == 0) _countsHost = IntPtr.Zero;
            }
            var counts = new int[tensors.Length][];
            long at = 0;
            for (int i = 0; i < tensors.Length; i++)
            {
                Tensor t = tensors[i];
                if (t == null) continue;
                ((CudaStorage)t.Storage).MarkDeviceModified();
                if (_countsHost != IntPtr.Zero)
                {
                    CudaDriverApi.cuMemcpyDtoHAsync(_countsHost + (nint)at, Ptr(t), new UIntPtr((ulong)experts[i] * 4), cuda.Stream.Handle)
                        .ThrowOnError();
                    at += 4L * experts[i];
                }
                else counts[i] = t.GetElementsAsInt(experts[i]);   // (no page-locked buffer: a wait a layer)
                cuda.Context.MakeCurrent();
                CudaDriverApi.cuMemsetD32Async(Ptr(t), 0, new UIntPtr((ulong)experts[i]), cuda.Stream.Handle).ThrowOnError();
                ((CudaStorage)t.Storage).MarkDeviceModified();
            }
            if (_countsHost != IntPtr.Zero)
            {
                CudaDriverApi.cuStreamSynchronize(cuda.Stream.Handle).ThrowOnError();
                at = 0;
                for (int i = 0; i < tensors.Length; i++)
                {
                    if (tensors[i] == null) continue;
                    counts[i] = new ReadOnlySpan<int>((void*)(_countsHost + (nint)at), experts[i]).ToArray();
                    at += 4L * experts[i];
                }
            }
            return counts;
        }

        /// <summary>A layer's device route counts handed to its expert host as routes (each <paramref name="adaptWeight"/> in
        /// the adaptive tier's recent counts); <paramref name="ids"/> is scratch.</summary>
        private static void RecordCounts(HostedTables t, int[] counts, float adaptWeight, List<int> ids)
        {
            if (counts == null) return;
            ids.Clear();
            for (int e = 0; e < counts.Length; e++)
                for (int c = 0; c < counts[e]; c++) ids.Add(e);
            if (ids.Count > 0)
                t.Host.Record(t.Layer, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(ids), adaptWeight);
        }

        /// <summary>A page-locked buffer the route counts of every layer come back to in one wait.</summary>
        private IntPtr _countsHost;
        private long _countsHostBytes;

        private readonly Dictionary<IGraphHostedExperts, HostedTables> _hostedTables = new(ReferenceEqualityComparer.Instance);

        /// <summary>
        /// A decode row's host experts on the device's stream (<see cref="CudaExpertDoorbell"/>): the routes the layer's tier
        /// holds run on the MoE kernels through device tables; the others are rung to the host, which computes them while
        /// the device works and the wait kernel adds them. Nothing returns to the host, so the step can be recorded. Other
        /// steps (prompt chunks, verify windows, routes read on the host) take the executor's own path.
        /// </summary>
        protected override Tensor HostExperts(Tensor x, Value selected, Value weightValue, Value gateValue, Value upValue, Value downValue,
            int layer, RunState run, int activation = 0, bool fusedGateUp = false, Value upScales = default, ExpertBiases biases = null,
            float clampLimit = 0f)
        {
            // The doorbell's and the staged paths' kernels run SwiGLU over separate gate and up stacks, DeepSeek V4.1's clamped
            // SwiGLU (activation 4: the MoE engine's clamp, as the direct DeepSeek V4 engine ran it: the gate clamped from above,
            // the up product on both sides, CudaMoe's clamp), or GPT-OSS's biased clamped SwiGLU on the MoE engine (CudaMoe's
            // oai); a fused GeGLU layer (Gemma 4) takes the executor's own path: its device routes through the generic ops, the
            // host's through the host kernel at that activation.
            CudaOaiExperts oai = activation == 1 && !fusedGateUp ? OaiExpertsOf(biases) : null;
            float clamp = activation == 4 && clampLimit > 0f && ClampedExpertKernels ? clampLimit : 0f;
            if ((activation == 0 || clamp > 0f || oai != null) && !fusedGateUp && gateValue.Weight is IGraphHostedExperts gate
                && upValue.Weight is IGraphExpertWeights up && downValue.Weight is IGraphExpertWeights down)
            {
                // Every MoE layer the executor meets is remembered, so a long prompt chunk stages each next layer ahead.
                if (!_moeLayers.ContainsKey(layer) && gate.Format == up.Format)
                    _moeLayers[layer] = Tables(gate, up, down, layer);
                SizeStagingArenas(gate, up, down);
                if (TryDoorbellExperts(x, selected, weightValue, gate, up, down, layer, oai, clamp, out Tensor result))
                {
                    DoorbellCalls++;
                    return result;
                }
                // The other paths stage experts through the arenas an adaptive round borrows, or read the tier by its
                // resident copies: a round in flight finishes first.
                FlushTrades();
                if (TryStagedExperts(x, selected, weightValue, gate, up, down, layer, oai, clamp, out result))
                    return result;
            }
            FlushTrades();
            HostExpertFallbacks++;
            // DeepSeek V4.1's clamped SwiGLU (activation 4) where the clamped expert kernels are off (TS_CUDA_CLAMPED_HOST_EXPERTS=0):
            // its layers take the executor's own path (device routes through the generic ops, host routes on the host kernel).
            if (activation == 4 && clamp == 0f && !_clampedHostExpertsWarned)
            {
                _clampedHostExpertsWarned = true;
                Console.Error.WriteLine("[cuda] host experts with the clamped SwiGLU (DeepSeek V4.1) take the executor's generic path "
                    + "(TS_CUDA_CLAMPED_HOST_EXPERTS=0).");
            }
            return base.HostExperts(x, selected, weightValue, gateValue, upValue, downValue, layer, run, activation, fusedGateUp, upScales, biases,
                clampLimit);
        }

        /// <summary>The executor's one warning that clamped SwiGLU host experts take its generic path.</summary>
        private bool _clampedHostExpertsWarned;

        /// <summary>Whether DeepSeek V4.1's clamped host experts take the doorbell and the staged expert paths (the MoE engine's
        /// clamped SwiGLU: CudaMoe.Experts' clamp, the host's ComputeClamped). TS_CUDA_CLAMPED_HOST_EXPERTS=0 keeps the generic
        /// path (every route of a prompt chunk one expert at a time through the generic ops, a decode row's host routes read
        /// back to the host while the device waits). Read per executor.</summary>
        internal bool ClampedExpertKernels { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_CLAMPED_HOST_EXPERTS") != "0";

        /// <summary>GPT-OSS's expert biases as the MoE engine reads them (device F32 rows, [ff, E], [ff, E], [hidden, E]), or
        /// null: no biases, or biases the device does not hold as such (the executor's own path then runs the layer).</summary>
        private CudaOaiExperts OaiExpertsOf(ExpertBiases biases)
        {
            if (biases == null || ((CudaAllocator)Allocator).Kernels is not { HasMoeOaiKernels: true }) return null;
            foreach (Tensor t in new[] { biases.Gate, biases.Up, biases.Down })
            {
                if (t?.Storage is not CudaStorage storage || t.ElementType != DType.Float32 || !t.IsContiguous()) return null;
                storage.EnsureDeviceCurrent();
            }
            return new CudaOaiExperts(Ptr(biases.Gate), Ptr(biases.Up), Ptr(biases.Down), biases.Alpha, biases.Limit);
        }

        /// <summary>Host-expert calls the doorbell served, and calls that fell to the base executor's host path (routes read
        /// back, the host computing while the device waits); tests check the route.</summary>
        internal long DoorbellCalls { get; private set; }

        /// <inheritdoc cref="DoorbellCalls"/>
        internal long HostExpertFallbacks { get; private set; }

        private IntPtr _stagingArena;
        private long _stagingBytes;

        /// <summary>
        /// A prompt chunk's routed experts (rows past what the host computes). A long chunk stages every host expert of each
        /// next layer ahead (<see cref="TryPrefetchedExperts"/>); a shorter one keeps its routes on the device, which stages
        /// the host experts they select (<see cref="TryDeviceStagedExperts"/>). Where neither serves the layer, the routes
        /// come back to the host: each selected expert run once over its rows, from its tier copy where the device holds one
        /// and otherwise from a staging arena the expert's bytes are copied into from the model file's mapping (page-locked
        /// at load where the host allows: DMA speed). The arena holds as many experts as device memory allows; a layer whose
        /// staged experts do not fit runs in batches. Every route is computed (the route-tail skip is for decode rows).
        /// </summary>
        private bool TryStagedExperts(Tensor x, Value selected, Value weightValue, IGraphHostedExperts gate, IGraphExpertWeights up,
            IGraphExpertWeights down, int layer, CudaOaiExperts oai, float clamp, out Tensor result)
        {
            result = null;
            var cuda = (CudaAllocator)Allocator;
            int hidden = (int)gate.Ne0, ff = (int)gate.Ne1, experts = (int)gate.Ne2;
            if (x.Storage is not CudaStorage || x.ElementType != DType.Float32 || selected.Tensor == null && selected.Ints == null
                || cuda.Kernels == null || !CudaQuantizedOps.SupportsMatmulType(gate.Format) || !CudaQuantizedOps.SupportsMatmulType(up.Format)
                || !CudaQuantizedOps.SupportsMatmulType(down.Format) || up.Ne0 != hidden || up.Ne1 != ff || down.Ne0 != ff || down.Ne1 != hidden)
                return false;
            long[] nid = Ne(selected.Tensor);
            int k = (int)nid[0], rows = (int)nid[1];
            if ((long)rows * hidden != x.ElementCount() || !gate.Host.StreamsStep(layer, rows))
                return false;
            // A prompt's routes teach the tiers what its answer will route: a round after it (BeginDueRound).
            _afterPrompt = true;
            if (TryPrefetchedExperts(x, selected, weightValue, gate, up, down, layer, rows, k, oai, clamp, out result)
                || TryDeviceStagedExperts(x, selected, weightValue, gate, up, down, layer, rows, k, oai, clamp, out result))
                return true;
            // GPT-OSS's experts run on the grouped kernels only (below; the per-row and per-expert routes run plain SwiGLU).
            if (oai != null && !GroupedTakes(new IGraphExpertWeights[] { gate, up, down }, rows, (int)gate.Ne0, (int)gate.Ne1, warp: true))
                return false;
            HostPlannedLayers++;
            int[] ids = Ints(selected);
            float[] weights = weightValue.Floats ?? weightValue.Tensor.GetElementsAsFloat(rows * k);
            gate.Host.Record(layer, ids, GraphExpertAdapt.Weight(rows));

            // The routes grouped by expert: rowOf / weightOf from start[e], count[e] of them.
            var count = new int[experts];
            foreach (int e in ids) if (e >= 0 && e < experts) count[e]++;
            var start = new int[experts + 1];
            for (int e = 0; e < experts; e++) start[e + 1] = start[e] + count[e];
            var rowOf = new int[start[experts]];
            var weightOf = new float[rowOf.Length];
            var fill = (int[])start.Clone();
            for (int i = 0; i < ids.Length; i++)
            {
                int e = ids[i];
                if (e < 0 || e >= experts) continue;
                rowOf[fill[e]] = i / k;
                weightOf[fill[e]++] = weights[i];
            }

            // Where each selected expert's three matrices are read: the device tier, or staged.
            IGraphExpertWeights[] sets = { gate, up, down };
            var resident = new IntPtr[3 * experts];
            var staged = new List<int>();
            long[] memberBytes = new long[3];
            for (int e = 0; e < experts; e++)
            {
                if (count[e] == 0) continue;
                bool all = true;
                for (int m = 0; m < 3; m++)
                {
                    IGraphWeight member = sets[m].Expert(e);
                    memberBytes[m] = member.Bytes;
                    if (!CudaQuantizedOps.TryGetResidentDevicePtr(cuda, member.CacheKey, out IntPtr p, out int type) || type != sets[m].Format)
                        all = false;
                    else resident[3 * e + m] = p;
                }
                if (!all) staged.Add(e);
            }
            long perExpert = memberBytes[0] + memberBytes[1] + memberBytes[2];
            // A staged expert's bytes: its place in the stack's host mapping (a member's own host copy may be released).
            HostExpertCopies copies = Tables(gate, up, down, layer).Copies;
            IntPtr Source(int m, int e)
            {
                // Its packed host copy (pinned: the copy runs at DMA speed), else its place in the stack's mapping.
                if (copies?.Bytes(m, e) is { } packed && packed != IntPtr.Zero) return packed;
                IGraphExpertWeights set = sets[m];
                return set.Data != IntPtr.Zero ? set.Data + (nint)(set.Bytes / set.Ne2 * e) : sets[m].Expert(e).Data;
            }
            bool Packed(int m, int e) => copies?.Bytes(m, e) is { } packedAt && packedAt != IntPtr.Zero;
            foreach (int e in staged)
                for (int m = 0; m < 3; m++)
                    if (Source(m, e) == IntPtr.Zero) return false;
            if (staged.Count > 0 && !EnsureStagingArena(perExpert, staged.Count))
                return false;

            using Tensor x2 = x.View(rows, hidden);
            using var rowIdx = new Tensor(Allocator, DType.Int32, Math.Max(1, rowOf.Length));
            using var routeWeights = new Tensor(Allocator, DType.Float32, Math.Max(1, rowOf.Length));
            if (rowOf.Length > 0)
            {
                rowIdx.SetElementsAsInt(rowOf);
                routeWeights.SetElementsAsFloat(weightOf);
            }
            var output = new Tensor(Allocator, DType.Float32, rows, hidden);
            Ops.Fill(output, 0f);
            void Run(int e, IntPtr g, IntPtr u, IntPtr d)
            {
                int n = count[e];
                using Tensor at = rowIdx.Narrow(0, start[e], n), w = routeWeights.Narrow(0, start[e], n);
                using Tensor xs = Ops.IndexSelect(null, x2, at);
                using var gateOut = new Tensor(Allocator, DType.Float32, n, ff);
                using var upOut = new Tensor(Allocator, DType.Float32, n, ff);
                CudaQuantizedOps.AddmmResidentToFloat32(gateOut, xs, g, gate.Format, hidden, ff);
                CudaQuantizedOps.AddmmResidentToFloat32(upOut, xs, u, up.Format, hidden, ff);
                if (clamp > 0f) Ops.SiLUMulClamp(gateOut, gateOut, upOut, clamp);
                else Ops.SiLUMul(gateOut, gateOut, upOut);
                using var downOut = new Tensor(Allocator, DType.Float32, n, hidden);
                CudaQuantizedOps.AddmmResidentToFloat32(downOut, gateOut, d, down.Format, ff, hidden);
                if (!CudaFusedOps.TryMoEScatterAddWeightedRows(output, downOut, at, w))
                    throw new InvalidOperationException($"layer {layer}: the weighted scatter of expert {e}'s rows failed");
            }
            // Staged experts that fit the arena at once: every route through the grouped MoE kernels (the engines' routes:
            // tensor-core grouped GEMMs for a long chunk, per-slot kernels for a short one) over tables of the step's expert
            // copies, else the batched per-row kernels; a handful of launches an expert only where neither takes them.
            if ((long)staged.Count * perExpert <= _stagingBytes
                && TryStagedTables(selected, weightValue, sets, resident, staged, memberBytes, perExpert, Source, Packed, gate.Host, experts, layer))
            {
                if (TryGroupedMoe(x2, output, selected.Tensor, weightValue.Tensor, sets, _stepTables, rows, k, hidden, ff, experts, oai: oai,
                        clamp: clamp)
                    || (oai == null && clamp == 0f && rows <= StagedPerRowMaxRows
                        && TryStagedPerRow(x2, output, selected, weightValue, sets, rows, k, hidden, ff, experts)))
                {
                    result = output;
                    return true;
                }
            }
            if (oai != null)
            {
                output.Dispose();
                return false;
            }
            try
            {
                for (int e = 0; e < experts; e++)
                    if (count[e] > 0 && resident[3 * e] != IntPtr.Zero && staged.IndexOf(e) < 0)
                        Run(e, resident[3 * e], resident[3 * e + 1], resident[3 * e + 2]);
                // The staged experts, as many at a time as the arena holds: copied in on the stream (after the previous
                // batch's kernels read the arena), then run.
                int perBatch = (int)Math.Max(1, _stagingBytes / perExpert);
                cuda.Context.MakeCurrent();
                for (int b = 0; b < staged.Count; b += perBatch)
                {
                    int batch = Math.Min(perBatch, staged.Count - b);
                    StageExperts(staged, b, batch, perExpert, memberBytes, Source, Packed, gate.Host, resident, cuda.Stream.Handle, layer);
                    for (int j = 0; j < batch; j++)
                    {
                        int e = staged[b + j];
                        Run(e, resident[3 * e], resident[3 * e + 1], resident[3 * e + 2]);
                    }
                }
            }
            catch
            {
                output.Dispose();
                throw;
            }
            result = output;
            return true;
        }

        /// <summary>Rows a staged step runs through the batched per-row MoE kernels; longer chunks run each expert once over
        /// its rows (the weights read once for all of them).</summary>
        private const int StagedPerRowMaxRows = 64;

        private Tensor[] _stepTables;

        /// <summary>
        /// The staged experts copied in at once and this step's pointer tables built over them and the tier's copies
        /// (<see cref="_stepTables"/>). False, with nothing launched, where the routes are not on the device.
        /// </summary>
        private bool TryStagedTables(Value selected, Value weightValue, IGraphExpertWeights[] sets, IntPtr[] resident, List<int> staged,
            long[] memberBytes, long perExpert, Func<int, int, IntPtr> source, Func<int, int, bool> packed, IGraphExpertHost host, int experts,
            int layer)
        {
            var cuda = (CudaAllocator)Allocator;
            Tensor sel = selected.Tensor, w = weightValue.Tensor;
            if (sel?.Storage is not CudaStorage || w?.Storage is not CudaStorage || sel.ElementType != DType.Int32 || w.ElementType != DType.Float32
                || !sel.IsContiguous() || !w.IsContiguous())
                return false;
            cuda.Context.MakeCurrent();
            StageExperts(staged, 0, staged.Count, perExpert, memberBytes, source, packed, host, resident, cuda.Stream.Handle, layer);
            _stepTables ??= new[] { new Tensor(Allocator, DType.Int32, 2L * experts), new Tensor(Allocator, DType.Int32, 2L * experts),
                new Tensor(Allocator, DType.Int32, 2L * experts) };
            for (int m = 0; m < 3; m++)
            {
                if (_stepTables[m].ElementCount() < 2L * experts)
                {
                    _stepTables[m].Dispose();
                    _stepTables[m] = new Tensor(Allocator, DType.Int32, 2L * experts);
                }
                var words = new int[_stepTables[m].ElementCount()];
                for (int e = 0; e < experts; e++)
                {
                    long p = resident[3 * e + m].ToInt64();
                    words[2 * e] = unchecked((int)p);
                    words[2 * e + 1] = unchecked((int)(p >> 32));
                }
                _stepTables[m].SetElementsAsInt(words);
                ((CudaStorage)_stepTables[m].Storage).EnsureDeviceCurrent();
            }
            return true;
        }

        /// <summary>
        /// Experts <paramref name="staged"/>[<paramref name="from"/> ..+ <paramref name="count"/>] copied into the staging arena's
        /// slots 0.. on <paramref name="stream"/>, each slot <paramref name="perExpert"/> bytes with the three matrices in a row, and
        /// their places written to <paramref name="resident"/>. A pageable source (a mapping the host could not page-lock, no
        /// packed copy) goes through the conveyor (<see cref="CudaExpertConveyor"/>: read from the model's files in parallel into
        /// page-locked halves, then DMA) where <see cref="ExpertConveyor"/> is on; page-locked ones go as they are.
        /// </summary>
        private void StageExperts(List<int> staged, int from, int count, long perExpert, long[] memberBytes, Func<int, int, IntPtr> source,
            Func<int, int, bool> packed, IGraphExpertHost host, IntPtr[] resident, IntPtr stream, int layer)
        {
            var copies = new List<(IntPtr Destination, IntPtr Source, long Bytes, bool Pinned)>(3 * count);
            for (int j = 0; j < count; j++)
            {
                int e = staged[from + j];
                long offset = (long)j * perExpert;
                for (int m = 0; m < 3; m++)
                {
                    IntPtr dst = _stagingArena + (nint)offset;
                    copies.Add((dst, source(m, e), memberBytes[m], packed(m, e)));
                    resident[3 * e + m] = dst;
                    offset += memberBytes[m];
                }
            }
            CopyExperts(copies, host, stream, layer);
        }

        /// <summary>Host experts' matrices copied to the device on <paramref name="stream"/>: through the conveyor where
        /// <see cref="ExpertConveyor"/> is on, else each as it is (<see cref="CudaHostPins.CopyToDevice"/>).</summary>
        private void CopyExperts(List<(IntPtr Destination, IntPtr Source, long Bytes, bool Pinned)> copies, IGraphExpertHost host, IntPtr stream,
            int layer)
        {
            if (ExpertConveyor)
            {
                try
                {
                    (_conveyor ??= new CudaExpertConveyor((CudaAllocator)Allocator)).Stage(copies, host, stream);
                    return;
                }
                catch (InvalidOperationException ex)
                {
                    throw new InvalidOperationException($"layer {layer}: staging host experts failed: {ex.Message}", ex);
                }
            }
            foreach (var (dst, src, bytes, _) in copies)
            {
                int rc = CudaHostPins.CopyToDevice(dst, src, bytes, stream);
                if (rc != 0)
                    throw new InvalidOperationException($"layer {layer}: staging {bytes} bytes from 0x{src.ToInt64():x} failed (CUDA error {rc}); "
                        + $"{CudaHostPins.PinnedBytes} bytes page-locked");
            }
        }

        /// <summary>Whether host experts whose bytes are pageable are staged through <see cref="CudaExpertConveyor"/>
        /// (TS_CUDA_EXPERT_CONVEYOR=0: each copied from its mapping as it is). Read per executor.</summary>
        internal bool ExpertConveyor { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_EXPERT_CONVEYOR") != "0";

        private CudaExpertConveyor _conveyor;

        /// <summary>Bytes the conveyor moved through its halves, from locked sources as they are, and through the mapping where the
        /// expert host could not read its files (tests).</summary>
        internal (long Conveyed, long Direct, long MappedFallback) ConveyorCountsForTests
            => _conveyor == null ? default : (_conveyor.ConveyedBytes, _conveyor.DirectBytes, _conveyor.MappedFallbackBytes);

        /// <summary>The chunk's routes through the batched per-row MoE kernels over this step's tables (one launch a
        /// projection).</summary>
        private bool TryStagedPerRow(Tensor x2, Tensor output, Value selected, Value weightValue, IGraphExpertWeights[] sets, int rows,
            int k, int hidden, int ff, int experts)
        {
            int gateType = sets[0].Format, downType = sets[2].Format;
            if (sets[1].Format != gateType || !CudaQuantizedOps.SupportsQuantizedType(gateType) || !CudaQuantizedOps.SupportsQuantizedType(downType))
                return false;
            long routes = (long)rows * k;
            bool gateUpDp4a = CudaQuantizedOps.IsMoeDp4aEnabledForType(gateType) && CudaFusedOps.IsMoeDp4aDimensionSupported(gateType, hidden);
            bool downDp4a = CudaQuantizedOps.IsMoeDp4aEnabledForType(downType) && CudaFusedOps.IsMoeDp4aDimensionSupported(downType, ff);
            using Tensor ids = selected.Tensor.View(routes), routeWeights = weightValue.Tensor.View(routes);
            using var devSel = Ops.NewContiguous(ids);   // the kernels' scratch for the routes they run (the router's ids kept)
            using var gateOut = new Tensor(Allocator, DType.Float32, routes, ff);
            using var upOut = new Tensor(Allocator, DType.Float32, routes, ff);
            using Tensor inputQ8 = gateUpDp4a ? new Tensor(Allocator, DType.UInt8, (long)rows * (hidden / 32) * CudaFusedOps.Q81BlockBytes) : null;
            using Tensor gateQ8 = downDp4a ? new Tensor(Allocator, DType.UInt8, routes * (ff / 32) * CudaFusedOps.Q81BlockBytes) : null;
            return CudaFusedOps.TryMoEExpertFFNPrefillSwiGLU(null, x2, output, devSel, routeWeights, gateOut, upOut, IntPtr.Zero,
                Ptr(_stepTables[0]), Ptr(_stepTables[1]), Ptr(_stepTables[2]), gateType, downType, experts, k, hidden, ff, rows, null,
                IntPtr.Zero, inputQ8, gateQ8, gateUpDp4a, downDp4a);
        }

        private Dsv4Kernels _moeKernels;
        private bool _moeKernelsMissing;
        private readonly object _moeKernelsSync = new();

        /// <summary>The grouped MoE kernels' module (the direct engines' expert kernels) in this allocator's context, or
        /// null (reported once) where it cannot load. Loaded once, by the first caller (a model's load may preload it on a
        /// thread of its own: <see cref="PreloadKernels"/>).</summary>
        private Dsv4Kernels MoeKernels
        {
            get
            {
                if (_moeKernels != null || _moeKernelsMissing) return _moeKernels;
                lock (_moeKernelsSync)
                {
                    if (_moeKernels != null || _moeKernelsMissing) return _moeKernels;
                    try
                    {
                        ((CudaAllocator)Allocator).Context.MakeCurrent();
                        _moeKernels = Dsv4Kernels.Create();
                    }
                    catch (Exception ex) when (ex is InvalidOperationException or CudaException or System.IO.IOException)
                    {
                        _moeKernelsMissing = true;
                        Console.Error.WriteLine($"[cuda] the grouped MoE kernels are unavailable ({ex.Message}); prompt experts run per expert.");
                    }
                    return _moeKernels;
                }
            }
        }

        /// <summary>
        /// The modules this executor's first steps load (its allocator's flash-prefill kernels; the grouped MoE kernels where the
        /// model has routed experts), loaded now on the calling thread in this executor's context. A direct-CUDA layer split's
        /// startup warm-up loaded them inside each stage's first run, one device after another: GLM-5.3 Flash over four A40s,
        /// 153-175 ms a device; loaded beside the weight upload, its decode warm-up took 303-333 ms against 595-640.
        /// </summary>
        /// <summary>Whether the grouped MoE kernels' module was loaded (or refused) yet (tests).</summary>
        internal bool MoeKernelsLoadedForTests => _moeKernels != null || _moeKernelsMissing;

        public override void PreloadKernels(bool experts)
        {
            var cuda = (CudaAllocator)Allocator;
            cuda.Context.MakeCurrent();
            _ = cuda.FlashPrefillKernels;
            if (experts) _ = MoeKernels;
        }

        /// <summary>
        /// A chunk's routed experts on the grouped MoE kernels (CudaMoe: the routes grouped by expert on the device, then
        /// tensor-core grouped GEMMs, F16 operands and F32 accumulation, for a long chunk, the per-slot kernels for a short
        /// one, and the weighted scatter) over this step's pointer tables, the router's ids and weights as they are.
        /// With a <paramref name="stage"/>, the selected experts <paramref name="stageLayer"/> flags as host experts are
        /// planned into its slots and copied there by kernels first, and the tables restored after (CudaMoe.Experts).
        /// False, with nothing launched, for a layout or width the kernels do not take.
        /// </summary>
        private bool TryGroupedMoe(Tensor x2, Tensor output, Tensor sel, Tensor w, IGraphExpertWeights[] sets, Tensor[] tables, int rows,
            int k, int hidden, int ff, int experts, CudaExpertStage stage = null, CudaExpertStageLayer stageLayer = default,
            CudaOaiExperts oai = null, float clamp = 0f)
        {
            var cuda = (CudaAllocator)Allocator;
            Dsv4Kernels dk = MoeKernels;
            int gateType = sets[0].Format, upType = sets[1].Format, downType = sets[2].Format;
            if (!GroupedTakes(sets, rows, hidden, ff, warp: oai != null))
                return false;
            var owned = new List<Tensor>();
            try
            {
                var scratch = new CudaMoeScratch((type, sizes) =>
                {
                    var t = new Tensor(Allocator, type, sizes);
                    owned.Add(t);
                    return t;
                }, rows, experts, k, hidden, ff);
                long routes = (long)rows * k;
                using (Tensor ids = sel.View(routes), weights = w.View(routes))
                using (Tensor selDst = scratch.Sel.View(routes), wDst = scratch.SelW.View(routes))
                {
                    Ops.Copy(selDst, ids);
                    Ops.Copy(wDst, weights);
                }
                long RowBytes(IGraphExpertWeights set) => set.Expert(0).Bytes / set.Ne1;
                var gate = new DeviceWeight { Type = gateType, Ne0 = hidden, Ne1 = ff, RowBytes = RowBytes(sets[0]), Table = Ptr(tables[0]) };
                var up = new DeviceWeight { Type = upType, Ne0 = hidden, Ne1 = ff, RowBytes = RowBytes(sets[1]), Table = Ptr(tables[1]) };
                var down = new DeviceWeight { Type = downType, Ne0 = ff, Ne1 = hidden, RowBytes = RowBytes(sets[2]), Table = Ptr(tables[2]) };
                foreach (Tensor t in new[] { x2, output }) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                CudaMoe.Experts(dk, cuda.Kernels, scratch, gate, up, down, x2, null, output, rows, k, experts, hidden, ff, clamp,
                    GroupedPerSlotMaxRows, cuda.Stream.Handle, stage: stage, stageLayer: stageLayer, oai: oai);
                ((CudaStorage)output.Storage).MarkDeviceModified();
                return true;
            }
            finally
            {
                // The kernels are queued on the allocator's stream: the scratch returns to its pool for later work there.
                foreach (Tensor t in owned) t.Dispose();
            }
        }

        /// <summary>Whether the grouped MoE kernels take a chunk of <paramref name="rows"/> rows of these experts. The
        /// warp-per-row grouped kernels (widths the tensor-core and staged kernels do not take) serve only where
        /// <paramref name="warp"/>: GPT-OSS's biased experts, which no other kernel of the executor runs (gpt-oss-20b's 2880
        /// is neither a multiple of 128 nor of 256).</summary>
        private bool GroupedTakes(IGraphExpertWeights[] sets, int rows, int hidden, int ff, bool warp = false)
        {
            Dsv4Kernels dk = MoeKernels;
            int gateType = sets[0].Format, downType = sets[2].Format;
            return dk != null && ((CudaAllocator)Allocator).Kernels != null && gateType == sets[1].Format
                && CudaMoe.GroupedSupportsType(gateType, dk.DecodesLowBitIqExperts, dk.DecodesLegacyQuants)
                && CudaMoe.GroupedSupportsType(downType, dk.DecodesLowBitIqExperts, dk.DecodesLegacyQuants)
                && (warp || CudaMoe.SelectRoute(rows, GroupedPerSlotMaxRows, dk.HasMoeMma, dk.DecodesLowBitIqExperts, gateType, downType,
                    hidden, ff, dk.DecodesLegacyQuants) != CudaMoe.ExpertRoute.Warp);
        }

        /// <summary>Rows the grouped MoE path runs on its per-slot kernels (the engines' decode-window bound).</summary>
        private const int GroupedPerSlotMaxRows = 16;

        /// <summary>Most bytes the staging arena takes (the placement's reserve for it: one layer's experts at most).</summary>
        private const long StagingArenaCapBytes = 2L << 30;

        /// <summary>
        /// Device memory the staging arenas (this one and the prompt prefetch's halves) leave free: 1 GiB for the step's own
        /// buffers, or what the model sets, the room its requests' slots are admitted with (StandardDecoderModel: the headroom, the
        /// narrowest prompt step and a slot's reserve). The arenas are sized at the load's warm-up, while the device is still free:
        /// beside 1 GiB, DeepSeek V4.1's 2 GiB arena on an A40 (34.9 GB of tiered experts) left 0.17 GB past the headroom and a
        /// prompt step, and every 8K-token prompt's slot was refused.
        /// </summary>
        public long StagingFreeFloorBytes { get; set; } = 1L << 30;

        /// <summary>A staging arena for at least one and up to <paramref name="wanted"/> experts of
        /// <paramref name="perExpert"/> bytes, within <see cref="StagingArenaCapBytes"/> and the device's free memory less
        /// <see cref="StagingFreeFloorBytes"/>; false when not even one fits.</summary>
        private bool EnsureStagingArena(long perExpert, int wanted)
        {
            long need = perExpert * wanted;
            // Big enough, or as big as the device allowed (a later layer then runs in batches rather than re-asking).
            if (_stagingBytes >= need || (_stagingCapped && _stagingBytes >= perExpert)) return true;
            var cuda = (CudaAllocator)Allocator;
            cuda.Context.MakeCurrent();
            cuda.Stream.Synchronize();
            if (_stagingArena != IntPtr.Zero)
            {
                CudaDriverApi.cuMemFree(_stagingArena);
                _stagingArena = IntPtr.Zero;
                _stagingBytes = 0;
            }
            long free = cuda.FreeDeviceBytes();   // dedicated memory (DeviceMemoryView), not WDDM shared memory
            long shortfall = Math.Min(need, StagingArenaCapBytes) - (free - StagingFreeFloorBytes);
            if (shortfall > 0)
            {
                // The memory pool keeps the blocks earlier steps returned: release what the arena lacks, the least
                // recently used first, before settling for a smaller arena (a capped arena runs a long chunk's staged
                // experts one at a time). The blocks the steps rent again stay cached.
                cuda.TrimLargeCache(shortfall);
                cuda.Context.MakeCurrent();
                free = cuda.FreeDeviceBytes();
            }
            long room = Math.Min(StagingArenaCapBytes, free - StagingFreeFloorBytes);
            if (ShortChunkArenaSlotsForTests > 0) room = Math.Min(room, ShortChunkArenaSlotsForTests * perExpert);
            long bytes = Math.Min(need, room) / perExpert * perExpert;
            if (bytes < perExpert) return false;
            if (CudaDriverApi.cuMemAlloc(out IntPtr arena, new UIntPtr((ulong)bytes)) != 0) return false;
            _stagingArena = arena;
            _stagingBytes = bytes;
            _stagingCapped = bytes < need;
            return true;
        }

        private bool _stagingCapped;
        private Action _onLaunching, _onTradeBoundary;

        // Host work waiting for the next recorded step's launch (RunWhileNextRecordedStepRuns), and the handler that runs it.
        private readonly List<Action> _whileStepRuns = new();
        private Action _onLaunched;

        /// <summary>Queues <paramref name="work"/> for the next recorded step's launch (<see cref="RuntimeDecodeCapture.TryLaunch"/>),
        /// where it runs on this thread while the device runs the step, before anything reads the step's outputs. Work that
        /// throws is dropped: the step it rides on must not fail with it.</summary>
        public override bool RunWhileNextRecordedStepRuns(Action work)
        {
            ArgumentNullException.ThrowIfNull(work);
            var cuda = (CudaAllocator)Allocator;
            if (_onLaunched == null)
            {
                _onLaunched = () =>
                {
                    if (_whileStepRuns.Count == 0) return;
                    Action[] due = _whileStepRuns.ToArray();
                    _whileStepRuns.Clear();
                    foreach (Action a in due)
                    {
                        try { a(); }
                        catch (Exception e) when (e is CudaException or OutOfMemoryException or InvalidOperationException)
                        {
                            Console.Error.WriteLine($"[cuda-graph] work beside a recorded step failed: {e.Message}");
                        }
                    }
                };
                cuda.RecordedStepLaunched += _onLaunched;
            }
            _whileStepRuns.Add(work);
            return true;
        }

        /// <summary>
        /// The model's resources this executor holds on the device and the host, released with the model (before its
        /// mappings and tiers go: a table outliving them would serve the next model mapped at the same addresses): the
        /// doorbell stopped and unsubscribed, the last route counts handed to the routing profile, the staging arena and the
        /// expert tables freed.
        /// </summary>
        public void Dispose()
        {
            var cuda = (CudaAllocator)Allocator;
            ReleaseGroupedNvfp4Input();
            DiscardExpertRowOrders();
            DisposeNvfp4ExpertGemvTables();
            _ones?.Dispose();
            _ones = null;
            foreach (Tensor t in _retiredOnes) t.Dispose();
            _retiredOnes.Clear();
            lock (_noSinks)
            {
                foreach (Tensor t in _noSinks.Values) t.Dispose();
                _noSinks.Clear();
                _latentCells?.Dispose();
                _latentZeros?.Dispose();
                _latentCells = _latentZeros = null;
                foreach ((Tensor cells, Tensor zeros) in _retiredLatentCells)
                {
                    cells.Dispose();
                    zeros.Dispose();
                }
                _retiredLatentCells.Clear();
            }
            if (_onLaunching != null) cuda.RecordedStepLaunching -= _onLaunching;
            _onLaunching = null;
            if (_onTradeBoundary != null) cuda.RecordedStepLaunched -= _onTradeBoundary;
            _onTradeBoundary = null;
            if (_onLaunched != null) cuda.RecordedStepLaunched -= _onLaunched;
            _onLaunched = null;
            _whileStepRuns.Clear();
            try
            {
                // A round in flight lands (the resident copies were handed to its incoming experts' keys at its start).
                if (!CudaGraphCapture.IsCapturing(cuda)) AdvanceTrades(force: true);
                HarvestRouteCounts();
            }
            catch (CudaException) { }
            DisposeTrades();
            if (_countsHost != IntPtr.Zero)
            {
                cuda.Context.MakeCurrent();
                CudaDriverApi.cuMemFreeHost(_countsHost);
            }
            _countsHost = IntPtr.Zero;
            _countsHostBytes = 0;
            _doorbell?.Dispose();
            _doorbell = null;
            DisposePrefetch();
            DisposeDirect();
            DisposeStageLinks();
            cuda.Context.MakeCurrent();
            if (_stagingArena != IntPtr.Zero)
            {
                cuda.Stream.Synchronize();
                CudaDriverApi.cuMemFree(_stagingArena);
            }
            _stagingArena = IntPtr.Zero;
            _stagingBytes = 0;
            if (_stepTables != null)
                foreach (Tensor t in _stepTables) t.Dispose();
            _stepTables = null;
            _promptStagePlan?.Dispose();
            _promptStagePlan = null;
            foreach (Tensor t in _decodeScratchTensors) t.Dispose();
            _decodeScratchTensors.Clear();
            _missSlots?.Dispose();
            _missPlan?.Dispose();
            foreach (Tensor t in _oldMissSlots) t.Dispose();
            _oldMissSlots.Clear();
            _missSlots = _missPlan = null;
            if (_sideStream != null)
            {
                CudaDriverApi.cuEventDestroy(_forkEvent);
                CudaDriverApi.cuEventDestroy(_joinEvent);
                _sideStream.Dispose();
                _sideStream = null;
            }
            foreach (Tensor t in _narrowF32.Values) t.Dispose();
            _narrowF32.Clear();
            _gemvScratch?.Dispose();
            _gemvScratch = null;
            _decodeScratch.Clear();
            _moeKernels?.Dispose();
            _moeKernels = null;
            lock (_hostedTables)
            {
                foreach (HostedTables t in _hostedTables.Values)
                    foreach (Tensor tensor in new[] { t.Gate, t.Up, t.Down, t.OnDevice, t.Counts, t.RestGate, t.RestUp, t.RestDown, t.HomeGate,
                                 t.HomeUp, t.HomeDown, t.IsHost })
                        tensor?.Dispose();
                _hostedTables.Clear();
            }
            foreach (Tensor z in _zeroExperts) z.Dispose();
            _zeroExperts.Clear();
        }

        private bool TryDoorbellExperts(Tensor x, Value selected, Value weightValue, IGraphHostedExperts gate, IGraphExpertWeights up,
            IGraphExpertWeights down, int layer, CudaOaiExperts oai, float clamp, out Tensor result)
        {
            result = null;
            var cuda = (CudaAllocator)Allocator;
            Tensor sel = selected.Tensor, w = weightValue.Tensor;
            if (Kernels == null || cuda.Kernels == null || sel?.Storage is not CudaStorage || w?.Storage is not CudaStorage
                || x.Storage is not CudaStorage || sel.ElementType != DType.Int32 || w.ElementType != DType.Float32
                || x.ElementType != DType.Float32 || !sel.IsContiguous() || !w.IsContiguous() || !x.IsContiguous())
                return false;
            long[] nid = Ne(sel);
            int k = (int)nid[0], rows = (int)nid[1];
            int hidden = (int)gate.Ne0, ff = (int)gate.Ne1, experts = (int)gate.Ne2;
            if (rows < 1 || rows > CudaExpertDoorbell.MaxRows || x.ElementCount() != (long)rows * hidden || w.ElementCount() != (long)rows * k
                || up.Ne1 != ff
                || down.Ne0 != ff || down.Ne1 != hidden || gate.Format != up.Format
                || !CudaQuantizedOps.SupportsQuantizedType(gate.Format) || !CudaQuantizedOps.SupportsQuantizedType(down.Format))
                return false;
            HostedTables tables = Tables(gate, up, down, layer);
            if (_doorbell != null && (_doorbell.Hidden != hidden || _doorbell.RoutesPerRow != k))
                return false;   // another shape already has the executor's mailbox
            // GPT-OSS's experts: the device's routes on the grouped kernels with the host's at the zeroed expert, whose rows
            // then carry each route's down bias alone (the device adds it for every route; the host leaves it out).
            bool grouped = tables.Zero != 0 && GroupedTakes(tables.Sets, rows, hidden, ff, warp: oai != null);
            // DeepSeek V4.1's clamped experts as GPT-OSS's: the grouped kernels clamp (the fused decode kernels do not).
            if ((oai != null || clamp > 0f) && !grouped)
                return false;
            // The mailbox holds one request: the previous layer's host sum is added before this layer rings.
            FinishJoins();
            if (_doorbell == null)
            {
                _doorbell = new CudaExpertDoorbell(cuda, hidden, k);
                // The doorbell is armed before a recorded step runs (its kernels ring it).
                _onLaunching = () => _doorbell?.Arm();
                cuda.RecordedStepLaunching += _onLaunching;
                // A recorded step's launch is a step boundary of a decode-size step: a due round begins beside it. Its host
                // work (the route counts' harvest, the round's proposals and table rewrites) runs once the step is launched,
                // its device work queued behind the step: before the launch it held the device idle, 0.24-0.62 ms of every
                // Qwen3.8 Flash Next UD-Q2_K_XL decode step on an A40.
                _onTradeBoundary = () =>
                {
                    StepBoundary(launch: true);
                    BeginDueRound();
                    if (_tradePhase != 0)
                    {
                        StepsBesideTrades++;
                        RecordedStepsBesideTrades++;
                    }
                };
                cuda.RecordedStepLaunched += _onTradeBoundary;
            }
            // A decode-size step run as it comes: a due round begins beside it (the run's start counted it, BeginRun).
            if (!CudaGraphCapture.IsCapturing(cuda) && BeginDueRound()) StepsBesideTrades++;
            _doorbell.Register(layer, gate.Host, oai, clamp);
            _doorbell.Arm();

            bool gateUpDp4a = CudaQuantizedOps.IsMoeDp4aEnabledForType(gate.Format) && CudaFusedOps.IsMoeDp4aDimensionSupported(gate.Format, hidden);
            bool downDp4a = CudaQuantizedOps.IsMoeDp4aEnabledForType(down.Format) && CudaFusedOps.IsMoeDp4aDimensionSupported(down.Format, ff);
            long routes = (long)rows * k;
            using var devSel = new Tensor(Allocator, DType.Int32, routes);
            using var gateOut = new Tensor(Allocator, DType.Float32, routes, ff);
            using var upOut = new Tensor(Allocator, DType.Float32, routes, ff);
            using Tensor inputQ8 = gateUpDp4a ? new Tensor(Allocator, DType.UInt8, (long)rows * (hidden / 32) * CudaFusedOps.Q81BlockBytes) : null;
            using Tensor gateQ8 = downDp4a ? new Tensor(Allocator, DType.UInt8, routes * (ff / 32) * CudaFusedOps.Q81BlockBytes) : null;
            using Tensor x2 = x.View(rows, hidden);
            using Tensor w1 = w.View(routes);   // the fused kernels take the routes' weights as one vector
            var output = new Tensor(Allocator, DType.Float32, rows, hidden);
            CudaExpertDoorbell bell = _doorbell;
            int tailRank = gate.Host.TailSkipRank(layer);
            CudaGraphKernels.MoeStaging staging = Staging(tables, oai != null);
            Launch(new[] { x, sel, w, tables.OnDevice }, new[] { devSel, tables.Counts, tables.Gate, tables.Up, tables.Down },
                (kn, stream) => kn.LaunchMoeRouteSplit(Ptr(x), Ptr(sel), Ptr(w), Ptr(tables.OnDevice), hidden, rows, k, layer, tailRank,
                    Ptr(devSel), Ptr(tables.Counts), bell.Box, bell.MissDev, stream, staging));
            if (staging.Capacity > 0)
                Launch(new[] { tables.RestGate, tables.RestUp, tables.RestDown }, Array.Empty<Tensor>(), (kn, stream) => kn.LaunchMoeStageCopy(staging, stream));
            // The device's routes: on the decode kernels the router's ids as they are (the host's rest at the zeroed expert, so
            // they add nothing), as the direct engines run them (UD-Q2_K_XL on an A40: 3.16 -> 2.77 ms a step's experts);
            // else on the fused kernels, the host's ids read -1. The router's weights; a decode row, or a verify window's rows.
            bool ran = grouped ? TryGroupedMoe(x2, output, sel, w, tables.Sets, new[] { tables.Gate, tables.Up, tables.Down }, rows, k, hidden, ff,
                    experts, oai: oai, clamp: clamp)
                : rows == 1
                ? CudaFusedOps.TryMoEExpertFFNDecodeSwiGLU(null, x2, output, devSel, w1, gateOut, upOut, IntPtr.Zero, Ptr(tables.Gate),
                    Ptr(tables.Up), Ptr(tables.Down), gate.Format, down.Format, experts, k, hidden, ff, null, IntPtr.Zero, inputQ8, gateQ8,
                    gateUpDp4a, downDp4a)
                : CudaFusedOps.TryMoEExpertFFNPrefillSwiGLU(null, x2, output, devSel, w1, gateOut, upOut, IntPtr.Zero, Ptr(tables.Gate),
                    Ptr(tables.Up), Ptr(tables.Down), gate.Format, down.Format, experts, k, hidden, ff, rows, null, IntPtr.Zero, inputQ8,
                    gateQ8, gateUpDp4a, downDp4a);
            int sum = rows * hidden;
            if (!ran)
            {
                // The split rang already: answer the host's computation so the stream does not wait on a flag later.
                Launch(Array.Empty<Tensor>(), output, (kn, stream) => kn.LaunchMoeWaitAdd(bell.Box, Ptr(output), sum, bell.MissDev, stream, staging));
                output.Dispose();
                throw new NotSupportedException($"layer {layer}: the CUDA MoE kernels do not take these experts ({experts} experts, top-{k}, "
                    + $"types {gate.Format}/{down.Format}, {hidden}x{ff}, {rows} row(s))");
            }
            // The host's sum joins when something first reads the output: the work the program emits before that (a shared
            // expert reading the same input) runs on the device while the host computes, ahead of the wait.
            _joins.Add(((CudaStorage)output.Storage, () =>
            {
                Launch(Array.Empty<Tensor>(), output, (kn, stream) => kn.LaunchMoeWaitAdd(bell.Box, Ptr(output), sum, bell.MissDev, stream, staging));
                if (bell.Error is { } error)
                    throw new InvalidOperationException($"layer {layer}: the host experts failed", error);
            }));
            PendingWrites = true;
            result = output;
            return true;
        }

        /// <summary>Doorbell sums not yet added (the output's storage, the wait-add that finishes it).</summary>
        private readonly List<(CudaStorage Storage, Action Finish)> _joins = new();

        protected override void BeforeRead(Tensor t)
        {
            if (t.Storage is not CudaStorage storage) return;
            for (int i = 0; i < _joins.Count; i++)
            {
                if (!ReferenceEquals(_joins[i].Storage, storage)) continue;
                Action finish = _joins[i].Finish;
                _joins.RemoveAt(i);
                PendingWrites = _joins.Count > 0 || AnyDeferred;
                finish();
                return;
            }
            if (_deferredNorms.Count > 0 && DeferredOf(t) is { } d)
                FinishDeferred(d, t);
            else if (_deferredScatters.Count > 0 && _deferredScatters.TryGetValue(t.Storage, out DeferredScatter ds))
                FinishScatter(ds);
            else if (_expertRowOrders.TryGetValue(storage, out var expert))
                FinishExpertRowOrder(t, expert.Order, expert.Width);
        }

        /// <summary>The doorbell sums join; deferred norms stay deferred (an output that reads one finishes it).</summary>
        protected override void FinishWrites()
        {
            FinishJoins();
            PendingWrites = AnyDeferred;
        }

        protected override void EndRun()
        {
            ReleaseDevicePrefillPlan();
            ReleaseGroupedNvfp4Input();
            DiscardExpertRowOrders();
            _nvfp4SelectionExperts.Clear();
            foreach (Tensor t in _quantized.Values) t.Dispose();
            _quantized.Clear();
            foreach ((Tensor q, Tensor d) in _splitQuantized.Values)
            {
                q.Dispose();
                d.Dispose();
            }
            _splitQuantized.Clear();
            foreach (DeferredNorm d in _deferredNorms) d.Dispose();
            _deferredNorms.Clear();
            _deferredBy.Clear();
            // A scatter nothing read (the step's last streams, unread): nothing needs it.
            foreach (DeferredScatter d in _deferredScatters.Values) d.Dispose();
            _deferredScatters.Clear();
            PendingWrites = _joins.Count > 0;
        }

        private void FinishJoins()
        {
            while (_joins.Count > 0)
            {
                Action finish = _joins[0].Finish;
                _joins.RemoveAt(0);
                PendingWrites = _joins.Count > 0 || AnyDeferred;
                finish();
            }
            _pendingJoin?.Invoke();
            PendingWrites = AnyDeferred;
        }

        /// <summary>Tests: a layer's tier members its expert host names are made resident when its tables are built, as a
        /// planned tier is at load (a test names its tier after the load, which uploaded none of an offloaded layer's experts).</summary>
        internal bool UploadsTierForTests { get; set; }

        /// <summary>Tests: the page locks a layer's load made on its tier members (a test names its tier after the load, which
        /// locked every expert) released when its tables are built, before any step read its host pages - as a planned
        /// tier's load never locked them, so a trade's outgoing experts must be locked before they leave the tier.</summary>
        internal bool UnlocksTierAtLoadForTests { get; set; }

        /// <summary><see cref="UnlocksTierAtLoadForTests"/>: each of the layer's locks within its stacks replaced by the pages its
        /// host experts need (CudaHostPins.Split, which must not run while anything reads the range).</summary>
        private void UnlockTierForTests(IGraphExpertWeights[] sets, IGraphExpertHost host, int layer)
        {
            const long Page = 4096;
            _tradedPins ??= new CudaHostPins();
            ((CudaAllocator)Allocator).Context.MakeCurrent();
            foreach (IGraphExpertWeights set in sets)
            {
                if (set.Data == IntPtr.Zero) continue;
                long per = set.Bytes / set.Ne2, s = set.Data.ToInt64(), ps = s / Page * Page, pe = (s + per * set.Ne2 + Page - 1) / Page * Page;
                var needed = new List<(long Start, long End)>();
                for (int e = 0; e < set.Ne2; e++)
                    if (!host.IsResident(layer, e))
                        needed.Add(((s + e * per) / Page * Page, (s + (e + 1) * per + Page - 1) / Page * Page));
                foreach ((long rs, long re) in CudaHostPins.RegistrationsIn(ps, pe))
                {
                    if (rs < ps || re > pe) continue;   // (it holds pages of other tensors' too)
                    var keep = new List<(long Start, long End)>();
                    foreach ((long ns, long ne) in needed)
                    {
                        long a = Math.Max(ns, rs), b = Math.Min(ne, re);
                        if (a >= b) continue;
                        if (keep.Count > 0 && a <= keep[^1].End) keep[^1] = (keep[^1].Start, Math.Max(keep[^1].End, b));
                        else keep.Add((a, b));
                    }
                    if (keep.Count == 1 && keep[0].Start == rs && keep[0].End == re) continue;
                    _tradedPins.Split(rs, re, keep);
                }
            }
        }

        /// <summary>Tests: the bytes locked within this executor's expert stacks (page-rounded, each page once).</summary>
        internal long LockedExpertBytesForTests()
        {
            const long Page = 4096;
            var spans = new List<(long Start, long End)>();
            lock (_hostedTables)
                foreach (HostedTables t in _hostedTables.Values)
                    if (t.Sets != null)
                        foreach (IGraphExpertWeights set in t.Sets)
                            if (set.Data != IntPtr.Zero)
                                spans.Add((set.Data.ToInt64() / Page * Page, (set.Data.ToInt64() + set.Bytes + Page - 1) / Page * Page));
            spans.Sort((a, b) => a.Start.CompareTo(b.Start));
            long locked = 0, covered = long.MinValue;
            foreach ((long s, long e) in spans)
            {
                long from = Math.Max(s, covered);
                if (e > from) locked += CudaHostPins.LockedBytesIn(from, e);
                covered = Math.Max(covered, e);
            }
            return locked;
        }

        /// <summary>The device tables of a stack of offloaded experts: tier members (resident on this device) by their
        /// resident copies, the rest left null and marked off the device.</summary>
        private HostedTables Tables(IGraphHostedExperts gate, IGraphExpertWeights up, IGraphExpertWeights down, int layer)
        {
            lock (_hostedTables)
            {
                if (_hostedTables.TryGetValue(gate, out HostedTables t)) return t;
                if (UnlocksTierAtLoadForTests) UnlockTierForTests(new IGraphExpertWeights[] { gate, up, down }, gate.Host, layer);
                var cuda = (CudaAllocator)Allocator;
                int experts = (int)gate.Ne2;
                var words = new int[3][];
                for (int m = 0; m < 3; m++) words[m] = new int[2 * experts];
                var onDevice = new byte[experts];
                IGraphExpertWeights[] sets = { gate, up, down };
                for (int e = 0; e < experts; e++)
                {
                    if (!gate.Host.IsResident(layer, e)) continue;
                    var ptrs = new long[3];
                    bool resident = true;
                    for (int m = 0; m < 3 && resident; m++)
                    {
                        IGraphWeight member;
                        try { member = sets[m].Expert(e); }
                        catch (NotSupportedException) { member = null; }
                        resident = member != null && (CudaQuantizedOps.TryGetResidentDevicePtr(cuda, member.CacheKey, out IntPtr p, out int type)
                                || UploadsTierForTests && CudaQuantizedOps.TryEnsureResident(cuda, member.CacheKey, HostBytes(sets[m], e),
                                    sets[m].Format, member.Ne0, member.Ne1, member.Bytes, out p, out type))
                            && type == sets[m].Format && (ptrs[m] = p.ToInt64()) != 0;
                    }
                    if (!resident) continue;   // the host computes it
                    onDevice[e] = 1;
                    for (int m = 0; m < 3; m++)
                    {
                        words[m][2 * e] = unchecked((int)ptrs[m]);
                        words[m][2 * e + 1] = unchecked((int)(ptrs[m] >> 32));
                    }
                }
                HostExpertCopies copies = gate.Host.Copies(layer);
                for (int e = 0; e < experts; e++)
                    if (onDevice[e] == 0) MapHostExpert(sets, copies, e, words, onDevice);
                Tensor Upload(int[] values)
                {
                    var table = new Tensor(Allocator, DType.Int32, values.Length);
                    table.SetElementsAsInt(values);
                    ((CudaStorage)table.Storage).EnsureDeviceCurrent();
                    return table;
                }
                var mask = new Tensor(Allocator, DType.UInt8, experts);
                var maskInts = new int[(experts + 3) / 4];
                Buffer.BlockCopy(onDevice, 0, maskInts, 0, experts);
                long[] expertBytes = new long[3];
                for (int m = 0; m < 3 && expertBytes != null; m++)
                {
                    try { expertBytes[m] = sets[m].Expert(0).Bytes; }
                    catch (NotSupportedException) { expertBytes = null; }
                }
                long zero = expertBytes == null ? 0 : ZeroExpert(Math.Max(expertBytes[0], Math.Max(expertBytes[1], expertBytes[2])));
                int[][] home = HomeWords(words, onDevice, zero);
                t = new HostedTables
                {
                    Gate = Upload(home[0]), Up = Upload(home[1]), Down = Upload(home[2]), OnDevice = mask, Counts = Upload(new int[experts]),
                    RestGate = Upload(words[0]), RestUp = Upload(words[1]), RestDown = Upload(words[2]), ExpertBytes = expertBytes,
                    HomeGate = Upload(home[0]), HomeUp = Upload(home[1]), HomeDown = Upload(home[2]), Zero = zero,
                    Host = gate.Host, Layer = layer, Experts = experts, Sets = sets, Words = words, Mask = onDevice, Copies = copies,
                    IsHost = Upload(HostFlagWords(onDevice)),
                };
                using (Tensor bytes = Upload(maskInts))
                {
                    // The mask as bytes: the int words carry them in order.
                    cuda.Context.MakeCurrent();
                    CudaDriverApi.cuMemcpyDtoD(Ptr(mask), Ptr(bytes), new UIntPtr((ulong)experts)).ThrowOnError();
                    ((CudaStorage)mask.Storage).MarkDeviceModified();
                }
                return _hostedTables[gate] = t;
            }
        }

        /// <summary>A byte per expert of <paramref name="mask"/>, 1 where the device's tier does not hold it, packed in order
        /// into int words (the layout <see cref="HostedTables.IsHost"/> takes).</summary>
        private static int[] HostFlagWords(byte[] mask)
        {
            var flags = new byte[mask.Length];
            for (int e = 0; e < mask.Length; e++) flags[e] = mask[e] != 1 ? (byte)1 : (byte)0;
            var words = new int[(mask.Length + 3) / 4];
            Buffer.BlockCopy(flags, 0, words, 0, flags.Length);
            return words;
        }

        /// <summary>The resting words of the main tables: <paramref name="words"/> with every expert the device does not hold
        /// (<paramref name="mask"/> not 1) at the zeroed expert <paramref name="zero"/> (none when zero).</summary>
        private static int[][] HomeWords(int[][] words, byte[] mask, long zero)
        {
            if (zero == 0) return words;
            var home = new int[3][];
            for (int m = 0; m < 3; m++)
            {
                home[m] = (int[])words[m].Clone();
                for (int e = 0; e < mask.Length; e++)
                    if (mask[e] != 1)
                    {
                        home[m][2 * e] = unchecked((int)zero);
                        home[m][2 * e + 1] = unchecked((int)(zero >> 32));
                    }
            }
            return home;
        }

        /// <summary>Zeroed device bytes, at least <paramref name="bytes"/>, that a host expert's entries rest at: any block
        /// layout of zero bytes decodes to zeros (every scale zero). One buffer serves every table it is large enough for.</summary>
        private long ZeroExpert(long bytes)
        {
            foreach (Tensor z in _zeroExperts)
                if (z.Storage.ByteLength >= bytes) return Ptr(z).ToInt64();
            var cuda = (CudaAllocator)Allocator;
            if (CudaGraphCapture.IsCapturing(cuda)) return 0;
            var zero = new Tensor(Allocator, DType.UInt8, (bytes + 255) / 256 * 256);
            ((CudaStorage)zero.Storage).EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            CudaDriverApi.cuMemsetD8(Ptr(zero), 0, new UIntPtr((ulong)zero.Storage.ByteLength)).ThrowOnError();
            _zeroExperts.Add(zero);
            return Ptr(zero).ToInt64();
        }

        private readonly List<Tensor> _zeroExperts = new();

        /// <summary>
        /// A host expert's table entries at its place in the layer's packed host copies (<see cref="HostExpertCopies"/>: pinned
        /// host memory the device addresses), or else at its bytes in the stack's mapping where every byte of its three matrices
        /// is page-locked and mapped into the device's address space (<see cref="CudaHostPins.DevicePointer"/>): the split may
        /// then give it to the device's kernels, which read it over the link (onDevice 2). Otherwise the entries stay null and
        /// only the host computes it (onDevice 0).
        /// </summary>
        private static void MapHostExpert(IGraphExpertWeights[] sets, HostExpertCopies copies, int e, int[][] words, byte[] onDevice)
        {
            var ptrs = new long[3];
            for (int m = 0; m < 3; m++)
            {
                long bytes;
                try { bytes = sets[m].Expert(e).Bytes; }
                catch (NotSupportedException) { bytes = 0; }
                IntPtr device = copies?.DeviceBytes(m, e) ?? IntPtr.Zero;
                if (device == IntPtr.Zero)
                {
                    IntPtr host = bytes > 0 ? HostBytes(sets[m], e) : IntPtr.Zero;
                    device = bytes % 16 == 0 && host.ToInt64() % 16 == 0 ? CudaHostPins.DevicePointer(host, bytes) : IntPtr.Zero;
                }
                // The staging copy moves 16-byte words.
                ptrs[m] = bytes > 0 && bytes % 16 == 0 && device.ToInt64() % 16 == 0 ? device.ToInt64() : 0;
                if (ptrs[m] == 0) break;
            }
            bool mapped = ptrs[0] != 0 && ptrs[1] != 0 && ptrs[2] != 0;
            onDevice[e] = mapped ? (byte)2 : (byte)0;
            for (int m = 0; m < 3; m++)
            {
                long p = mapped ? ptrs[m] : 0;
                words[m][2 * e] = unchecked((int)p);
                words[m][2 * e + 1] = unchecked((int)(p >> 32));
            }
        }

        /// <summary>
        /// The staging a layer's call takes for up to <see cref="GpuMisses"/> of its host experts (none: capacity 0): slots of the
        /// largest layer's expert seen so far, shared by the layers (one layer's call at a time, its wait restoring its tables
        /// before the next layer splits), grown on an unrecorded step; older slot buffers stay allocated (a recording binds
        /// them).
        /// </summary>
        private CudaGraphKernels.MoeStaging Staging(HostedTables t, bool oai = false)
        {
            int misses = oai ? Math.Min(GpuMisses, OaiGpuMisses) : GpuMisses;
            if (misses <= 0 || t.ExpertBytes == null) return default;
            static long Align(long b) => (b + 255) / 256 * 256;
            long offUp = Align(t.ExpertBytes[0]), offDown = offUp + Align(t.ExpertBytes[1]), stride = offDown + Align(t.ExpertBytes[2]);
            int capacity = Math.Min(misses, 16);
            var cuda = (CudaAllocator)Allocator;
            if (_missSlots == null || _missStride < stride || _missCapacity < capacity)
            {
                if (CudaGraphCapture.IsCapturing(cuda)) return default;
                if (_missSlots != null) _oldMissSlots.Add(_missSlots);
                _missStride = Math.Max(stride, _missStride);
                _missCapacity = capacity;
                _missSlots = new Tensor(Allocator, DType.UInt8, _missStride * _missCapacity);
                ((CudaStorage)_missSlots.Storage).EnsureDeviceCurrent();
                if (_missPlan == null)
                {
                    _missPlan = new Tensor(Allocator, DType.Int32, 32);
                    _missPlan.SetElementsAsInt(new int[32]);
                    ((CudaStorage)_missPlan.Storage).EnsureDeviceCurrent();
                }
            }
            return new CudaGraphKernels.MoeStaging
            {
                HomeGate = t.Zero != 0 ? Ptr(t.HomeGate) : IntPtr.Zero, HomeUp = t.Zero != 0 ? Ptr(t.HomeUp) : IntPtr.Zero,
                HomeDown = t.Zero != 0 ? Ptr(t.HomeDown) : IntPtr.Zero,
                Capacity = capacity, Gate = Ptr(t.Gate), Up = Ptr(t.Up), Down = Ptr(t.Down), SrcGate = Ptr(t.RestGate), SrcUp = Ptr(t.RestUp),
                SrcDown = Ptr(t.RestDown), Slots = Ptr(_missSlots), Stride = _missStride, OffUp = offUp, OffDown = offDown,
                BytesGate = t.ExpertBytes[0], BytesUp = t.ExpertBytes[1], BytesDown = t.ExpertBytes[2], List = Ptr(_missPlan),
                Count = Ptr(_missPlan) + 16 * sizeof(int),
            };
        }

        private Tensor _missSlots, _missPlan;
        private readonly List<Tensor> _oldMissSlots = new();
        private long _missStride;
        private int _missCapacity;

        /// <summary>Host experts a layer's call stages into device slots at most (<see cref="Staging"/>), the rest going to the
        /// host: the removed Qwen3.8 direct engine's default. On an A40, Qwen3.8 Flash Next UD-Q2_K_XL rang the host
        /// for 287 routes of a 4-request run against 1,870, and decoded 54.4 / 50.5 tok/s (short, after a 4K prompt) against
        /// 52.5-52.6 / 49.5-49.6 with the host computing every miss.</summary>
        internal const int DefaultGpuMisses = 4;

        /// <summary>The misses a GPT-OSS layer's call stages (its biased experts, CudaOaiExperts): an expert of gpt-oss-20b is
        /// 13.2 MB of MXFP4, ten times a Qwen3.8 Flash Next expert, and its four routes over the link cost more than the host
        /// computing them. A40, 12 of 24 layers offloaded, a 7.6-CPU container (5 host-expert threads), decode tok/s: 14.0 at
        /// four misses (every route staged, the host idle), 28.7 at two, 31.6 at one, 29.7 at none.</summary>
        internal const int OaiGpuMisses = 1;

        private int _gpuMisses = DefaultGpuMisses;

        /// <summary>Tests: <see cref="DefaultGpuMisses"/> for this executor (0: the host computes every miss).</summary>
        internal int GpuMissesForTests { get => _gpuMisses; set => _gpuMisses = value; }

        private int GpuMisses => _gpuMisses;

        // ---------------------------------------------------------------- routed experts

        /// <summary>Most rows the per-row MoE kernels take; a longer chunk groups its rows by expert (each expert's
        /// weights read once for all its rows), as the per-op prefill does.</summary>
        private const int PerRowExpertRows = 32;

        /// <summary>
        /// A routed-experts region (<see cref="GraphFusion.RoutedExperts"/>) with the per-op path's kernels: the router
        /// (top-K of the logits, softmax over the selected: the renormalized routing) and each row's experts through
        /// device tables of the members' resident copies, all on the device for decode and verify rows; a prompt chunk
        /// routes on the host and runs each selected expert once over its rows. False (the region's ops run) for the
        /// unnormalized routing, members that are not resident, or a geometry the kernels do not take.
        /// </summary>
        private bool TryRoutedExperts(Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
        {
            if (ip == null || ip.Length < 2) return false;
            // Another router than the softmax top K, or clamped experts (GraphMoeRoutingParams): the direct engines' keyed
            // selection and experts where they run it, else the region's ops.
            if (ip.Length > 2) return TryRouterExperts(inputs, weights, ip, fp, results);
            if (ip[1] != 1) return false;
            if (weights[2] is not IGraphExpertWeights gate || weights[3] is not IGraphExpertWeights up
                || weights[4] is not IGraphExpertWeights down) return false;
            Tensor x = inputs[0], logits = inputs[1];
            if (x?.Storage is not CudaStorage || logits?.Storage is not CudaStorage
                || x.ElementType != DType.Float32 || logits.ElementType != DType.Float32) return false;
            int experts = (int)gate.Ne2, k = (int)ip[0], hidden = (int)gate.Ne0, ff = (int)gate.Ne1;
            if (up.Ne0 != hidden || up.Ne1 != ff || up.Ne2 != experts || down.Ne0 != ff || down.Ne1 != hidden
                || down.Ne2 != experts || gate.Format != up.Format
                || !CudaFusedOps.IsMoERouterConfigurationSupported(experts, k)) return false;
            long count = x.ElementCount() / hidden;
            if (count < 1 || count > 65535 || x.ElementCount() != count * hidden || logits.ElementCount() != count * experts)
                return false;
            int rows = (int)count;
            var cuda = (CudaAllocator)Allocator;
            RequireDevice(x, cuda.DeviceId, "input", 0);
            RequireDevice(logits, cuda.DeviceId, "input", 1);
            using Tensor x2 = x.View(rows, hidden);
            using Tensor logits2 = logits.View(rows, experts);
            var output = new Tensor(Allocator, DType.Float32, rows, hidden);
            bool ok = TryDecodeExperts(x2, logits2, output, gate, up, down, experts, k, hidden, ff, rows)
                || (rows <= PerRowExpertRows
                    ? PerRowExperts(x2, logits2, output, gate, up, down, experts, k, hidden, ff, rows)
                    : TryChunkExperts(x2, logits2, output, gate, up, down, experts, k, hidden, ff, rows)
                      || GroupedExperts(x2, logits2, output, gate, up, down, experts, k));
            if (!ok)
            {
                output.Dispose();
                return false;
            }
            results[0] = output;
            return true;
        }

        /// <summary>
        /// A routed-experts region of another router than the softmax top K (<see cref="GraphMoeRoutingParams"/>: DeepSeek V4 /
        /// V4.1's sqrt-softplus gating, a selection bias [E], the weights' scale, the clamped SwiGLU) on the direct DeepSeek
        /// engine's kernels: ts_dsv4_moe_select_f32 (the top K of score + bias, the unbiased scores as the weights, renormalized
        /// with the sum floored at 6.1035e-5 and scaled) and CudaMoe.Experts with the clamp, the selection and the experts the
        /// legacy direct-CUDA engine ran (its MoeFfn, deleted in stage S11). Decode steps and verify windows (up to <see cref="DecodeExpertRows"/>
        /// rows) take the per-(token, expert) decode kernels through a scratch kept per geometry, so a recorded step replays
        /// them and a row computes what it computes alone; a prompt chunk groups its slots by expert on the device. Nothing
        /// is read back (the region's ops read the routes back three times a layer). False (the region's ops run) for given
        /// routes (a hash layer's: not among the region's inputs), a bias per row, softmax gating, members that are not
        /// resident, or a format or geometry the kernels do not take.
        /// </summary>
        private bool TryRouterExperts(Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
        {
            var cuda = (CudaAllocator)Allocator;
            if (RouterExpertsDisabledForTests || ip.Length < 5 || fp == null || fp.Length < 2 || ip[GraphMoeRoutingParams.GivenRoutes] != 0
                || cuda.Kernels == null) return false;
            int gating = (GraphMoeGating)ip[GraphMoeRoutingParams.Gating] switch
            {
                GraphMoeGating.SqrtSoftplus => Dsv4Kernels.RouterSqrtSoftplus,
                GraphMoeGating.Sigmoid => Dsv4Kernels.RouterSigmoid,
                _ => -1,
            };
            if (gating < 0) return false;
            if (weights[2] is not IGraphExpertWeights gate || weights[3] is not IGraphExpertWeights up
                || weights[4] is not IGraphExpertWeights down) return false;
            Tensor x = inputs[0], logits = inputs[1];
            bool biased = ip[GraphMoeRoutingParams.SelectionBias] != 0;
            Tensor bias = biased ? (inputs.Length > 5 ? inputs[5] : null) : null;
            if (!AllF32OnDevice(x, logits) || !x.IsContiguous() || !logits.IsContiguous() || (biased && (!AllF32OnDevice(bias) || !bias.IsContiguous())))
                return false;
            int experts = (int)gate.Ne2, k = (int)ip[0], hidden = (int)gate.Ne0, ff = (int)gate.Ne1;
            float scale = fp[GraphMoeRoutingParams.WeightScale], clamp = fp[GraphMoeRoutingParams.SwigluLimit];
            if (up.Ne0 != hidden || up.Ne1 != ff || up.Ne2 != experts || down.Ne0 != ff || down.Ne1 != hidden || down.Ne2 != experts
                || gate.Format != up.Format || hidden % 32 != 0 || ff % 32 != 0 || k < 1 || k > 16 || experts > 512 || k > experts
                || (biased && bias.ElementCount() != experts) || !(clamp >= 0f)) return false;
            long count = x.ElementCount() / hidden;
            if (count < 1 || count > 65535 || x.ElementCount() != count * hidden || logits.ElementCount() != count * experts) return false;
            int rows = (int)count;
            // The module and the decode scratch are made on an uncaptured step: a recording binds what the unrecorded steps use.
            if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing(cuda))) return false;
            Dsv4Kernels dk = MoeKernels;
            if (dk == null || !ChunkKernelsRead(dk, gate.Format) || !ChunkKernelsRead(dk, down.Format)) return false;
            bool decode = rows <= DecodeExpertRows;
            if (!decode && (CudaGraphCapture.IsCapturing(cuda) || !GroupedTakes(new[] { gate, up, down }, rows, hidden, ff))) return false;
            Tensor gateTable = ExpertTable(gate), upTable = ExpertTable(up), downTable = ExpertTable(down);
            if (gateTable == null || upTable == null || downTable == null) return false;
            if (!TryExpertRowBytes(gate, out long gateRow) || !TryExpertRowBytes(up, out long upRow) || !TryExpertRowBytes(down, out long downRow))
                return false;
            RequireDevice(x, cuda.DeviceId, "input", 0);
            RequireDevice(logits, cuda.DeviceId, "input", 1);
            var owned = new List<Tensor>();
            try
            {
                CudaMoeScratch s;
                int slotRows;
                if (decode)
                {
                    var shape = (experts, k, hidden, ff);
                    if (!_decodeScratch.TryGetValue(shape, out s))
                    {
                        if (CudaGraphCapture.IsCapturing(cuda)) return false;
                        s = new CudaMoeScratch((type, sizes) =>
                        {
                            var t = new Tensor(Allocator, type, sizes);
                            ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                            _decodeScratchTensors.Add(t);
                            return t;
                        }, GroupedPerSlotMaxRows, experts, k, hidden, ff);
                        _decodeScratch[shape] = s;
                    }
                    slotRows = GroupedPerSlotMaxRows;
                }
                else
                {
                    s = new CudaMoeScratch((type, sizes) =>
                    {
                        var t = new Tensor(Allocator, type, sizes);
                        owned.Add(t);
                        return t;
                    }, rows, experts, k, hidden, ff);
                    slotRows = rows;
                }
                using Tensor x2 = x.View(rows, hidden);
                using Tensor logits2 = logits.View(rows, experts);
                var output = new Tensor(Allocator, DType.Float32, rows, hidden);
                foreach (Tensor t in new[] { x, logits, output, bias })
                    if (t != null) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                IntPtr stream = cuda.Stream.Handle;
                var gw = new DeviceWeight { Type = gate.Format, Ne0 = hidden, Ne1 = ff, RowBytes = gateRow, Table = Ptr(gateTable) };
                var uw = new DeviceWeight { Type = up.Format, Ne0 = hidden, Ne1 = ff, RowBytes = upRow, Table = Ptr(upTable) };
                var dw = new DeviceWeight { Type = down.Format, Ne0 = ff, Ne1 = hidden, RowBytes = downRow, Table = Ptr(downTable) };
                IntPtr biasPtr = biased ? Ptr(bias) : IntPtr.Zero;
                int norm = ip[1] != 0 ? 1 : 0;
                for (int first = 0; first < rows; first += slotRows)
                {
                    int n = Math.Min(slotRows, rows - first);
                    using Tensor xs = x2.Narrow(0, first, n), ls = logits2.Narrow(0, first, n), outs = output.Narrow(0, first, n);
                    dk.MoeSelect(ls, biasPtr, IntPtr.Zero, null, s.Sel, s.SelW, experts, k, norm, scale, n, stream, gating);
                    CudaMoe.Experts(dk, cuda.Kernels, s, gw, uw, dw, xs, null, outs, n, k, experts, hidden, ff, clamp,
                        GroupedPerSlotMaxRows, stream);
                }
                ((CudaStorage)output.Storage).MarkDeviceModified();
                results[0] = output;
                RouterExpertCalls++;
                return true;
            }
            finally
            {
                // The kernels are queued on the allocator's stream: the scratch returns to its pool for later work there.
                foreach (Tensor t in owned) t.Dispose();
            }
        }

        /// <summary>Routed-expert regions of a non-default router <see cref="TryRouterExperts"/> served (tests, probes).</summary>
        internal long RouterExpertCalls { get; private set; }

        /// <summary>Tests: a non-default router's regions run as their ops (the reference <see cref="TryRouterExperts"/> is held to).</summary>
        internal bool RouterExpertsDisabledForTests { get; set; }

        /// <summary>
        /// GPT-OSS's routed experts (<see cref="GraphFusion.OaiRoutedExperts"/>) on the MoE engine (CudaMoe): the router's top-K of
        /// the logits with the softmax over them, then the experts with their biases and the clamped SwiGLU, every row on the
        /// device (decode rows and verify windows on the per-slot kernels through a scratch kept per geometry, so a recorded step
        /// replays them; prompt chunks grouped by expert). False (the region's ops run) for members that are not resident, a
        /// format or geometry the engine's kernels do not take, or a module without the kernels.
        /// </summary>
        private bool TryOaiRoutedExperts(Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
        {
            var cuda = (CudaAllocator)Allocator;
            if (ip == null || ip.Length < 2 || fp == null || fp.Length < 2 || cuda.Kernels is not { HasMoeOaiKernels: true }) return false;
            if (weights[2] is not IGraphExpertWeights gate || weights[3] is not IGraphExpertWeights up
                || weights[4] is not IGraphExpertWeights down) return false;
            Tensor x = inputs[0], logits = inputs[1], gateBias = inputs[5], upBias = inputs[6], downBias = ip[1] != 0 ? inputs[7] : null;
            foreach (Tensor t in new[] { x, logits, gateBias, upBias, ip[1] != 0 ? downBias : x })
                if (t?.Storage is not CudaStorage || t.ElementType != DType.Float32 || !t.IsContiguous()) return false;
            int experts = (int)gate.Ne2, k = (int)ip[0], hidden = (int)gate.Ne0, ff = (int)gate.Ne1;
            if (up.Ne0 != hidden || up.Ne1 != ff || up.Ne2 != experts || down.Ne0 != ff || down.Ne1 != hidden || down.Ne2 != experts
                || gate.Format != up.Format || hidden % 32 != 0 || ff % 32 != 0 || k > 32 || experts > 512
                || gateBias.ElementCount() != (long)experts * ff || upBias.ElementCount() != (long)experts * ff
                || (downBias != null && downBias.ElementCount() != (long)experts * hidden)
                || !CudaFusedOps.IsMoERouterConfigurationSupported(experts, k)) return false;
            long count = x.ElementCount() / hidden;
            if (count < 1 || count > 65535 || x.ElementCount() != count * hidden || logits.ElementCount() != count * experts) return false;
            int rows = (int)count;
            // The scratch is made on an uncaptured step: a recording binds the scratch the unrecorded steps already use.
            if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing(cuda))) return false;
            Dsv4Kernels dk = MoeKernels;
            if (dk == null || !ChunkKernelsRead(dk, gate.Format) || !ChunkKernelsRead(dk, down.Format)) return false;
            bool decode = rows <= DecodeExpertRows;
            if (decode && (!DecodeKernelsAsExact(gate.Format) || !DecodeKernelsAsExact(down.Format))) return false;
            if (!decode && (CudaGraphCapture.IsCapturing(cuda) || !GroupedTakes(new[] { gate, up, down }, rows, hidden, ff))) return false;
            Tensor gateTable = ExpertTable(gate), upTable = ExpertTable(up), downTable = ExpertTable(down);
            if (gateTable == null || upTable == null || downTable == null) return false;
            if (!TryExpertRowBytes(gate, out long gateRow) || !TryExpertRowBytes(up, out long upRow) || !TryExpertRowBytes(down, out long downRow))
                return false;
            RequireDevice(x, cuda.DeviceId, "input", 0);
            RequireDevice(logits, cuda.DeviceId, "input", 1);
            var owned = new List<Tensor>();
            try
            {
                CudaMoeScratch s;
                int slotRows;
                if (decode)
                {
                    var shape = (experts, k, hidden, ff);
                    if (!_decodeScratch.TryGetValue(shape, out s))
                    {
                        if (CudaGraphCapture.IsCapturing(cuda)) return false;
                        s = new CudaMoeScratch((type, sizes) =>
                        {
                            var t = new Tensor(Allocator, type, sizes);
                            ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                            _decodeScratchTensors.Add(t);
                            return t;
                        }, GroupedPerSlotMaxRows, experts, k, hidden, ff);
                        _decodeScratch[shape] = s;
                    }
                    slotRows = GroupedPerSlotMaxRows;
                }
                else
                {
                    s = new CudaMoeScratch((type, sizes) =>
                    {
                        var t = new Tensor(Allocator, type, sizes);
                        owned.Add(t);
                        return t;
                    }, rows, experts, k, hidden, ff);
                    slotRows = rows;
                }
                using Tensor x2 = x.View(rows, hidden);
                using Tensor logits2 = logits.View(rows, experts);
                var output = new Tensor(Allocator, DType.Float32, rows, hidden);
                foreach (Tensor t in new[] { x, logits, output, gateBias, upBias, downBias })
                    if (t != null) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                IntPtr stream = cuda.Stream.Handle;
                var gw = new DeviceWeight { Type = gate.Format, Ne0 = hidden, Ne1 = ff, RowBytes = gateRow, Table = Ptr(gateTable) };
                var uw = new DeviceWeight { Type = up.Format, Ne0 = hidden, Ne1 = ff, RowBytes = upRow, Table = Ptr(upTable) };
                var dw = new DeviceWeight { Type = down.Format, Ne0 = ff, Ne1 = hidden, RowBytes = downRow, Table = Ptr(downTable) };
                var oai = new CudaOaiExperts(Ptr(gateBias), Ptr(upBias), downBias != null ? Ptr(downBias) : IntPtr.Zero, fp[0], fp[1]);
                for (int first = 0; first < rows; first += slotRows)
                {
                    int n = Math.Min(slotRows, rows - first);
                    using Tensor xs = x2.Narrow(0, first, n), ls = logits2.Narrow(0, first, n), outs = output.Narrow(0, first, n);
                    dk.MoeSelect(ls, IntPtr.Zero, IntPtr.Zero, null, s.Sel, s.SelW, experts, k, 1, 1f, n, stream, Dsv4Kernels.RouterSoftmax, keys: true);
                    CudaMoe.Experts(dk, cuda.Kernels, s, gw, uw, dw, xs, null, outs, n, k, experts, hidden, ff, 0f,
                        decode ? GroupedPerSlotMaxRows : GroupedPerSlotMaxRows, stream, q80VecDecode: decode, oai: oai);
                }
                ((CudaStorage)output.Storage).MarkDeviceModified();
                results[0] = output;
                OaiRoutedExpertCalls++;
                return true;
            }
            finally
            {
                // The kernels are queued on the allocator's stream: the scratch returns to its pool for later work there.
                foreach (Tensor t in owned) t.Dispose();
            }
        }

        /// <summary>GPT-OSS routed-expert regions the MoE engine served (tests, probes).</summary>
        internal long OaiRoutedExpertCalls { get; private set; }

        /// <summary>The Gemma 4 MoE decode kernels' scratch for each expert geometry (never freed while recorded steps may bind it):
        /// the selected ids and weights, the gate|up products, the GeGLU rows and their q8_1 forms.</summary>
        private readonly Dictionary<(int Experts, int K, int Hidden, int Ff), Tensor[]> _gegluScratch = new();

        /// <summary>
        /// Gemma 4's routed experts (<see cref="GraphFusion.GegluRoutedExperts"/>) for decode rows and verify windows (up to
        /// <see cref="DecodeExpertRows"/> rows), a row at a time on the per-op path's on-device Gemma MoE kernels
        /// (CudaFusedOps.TryMoEExpertFFNDecode: the router's softmax, top-K renormalized and times the per-expert scale, the
        /// fused gate|up matvec, GeGLU, the down matvec accumulated by the route weights; q8_1 dp4a products for Q4_0 / Q4_K
        /// experts), the members read through device tables of their resident copies: no host read, so a recorded decode step
        /// replays it. A prompt chunk, or members that are not resident, run the region's ops.
        /// </summary>
        private bool TryGegluRoutedExperts(Tensor[] inputs, IGraphWeight[] weights, long[] ip, Tensor[] results)
        {
            if (ip == null || ip.Length < 2) return false;
            if (weights[2] is not IGraphExpertWeights gateUp || weights[3] is not IGraphExpertWeights down) return false;
            Tensor x = inputs[0], logits = inputs[1], scale = ip[1] != 0 && inputs.Length > 4 ? inputs[4] : null;
            if (x?.Storage is not CudaStorage || logits?.Storage is not CudaStorage || x.ElementType != DType.Float32
                || logits.ElementType != DType.Float32 || (ip[1] != 0 && (scale?.Storage is not CudaStorage || scale.ElementType != DType.Float32)))
                return false;
            int experts = (int)gateUp.Ne2, k = (int)ip[0], hidden = (int)gateUp.Ne0, ff = (int)(gateUp.Ne1 / 2);
            if (gateUp.Ne1 != 2L * ff || down.Ne0 != ff || down.Ne1 != hidden || down.Ne2 != experts
                || !CudaFusedOps.IsMoERouterConfigurationSupported(experts, k) || (scale != null && scale.ElementCount() < experts))
                return false;
            long count = x.ElementCount() / hidden;
            if (count < 1 || count > DecodeExpertRows || x.ElementCount() != count * hidden || logits.ElementCount() != count * experts)
                return false;
            var cuda = (CudaAllocator)Allocator;
            RequireDevice(x, cuda.DeviceId, "input", 0);
            RequireDevice(logits, cuda.DeviceId, "input", 1);
            Tensor gateUpTable = ExpertTable(gateUp), downTable = ExpertTable(down);
            if (gateUpTable == null || downTable == null) return false;
            var shape = (experts, k, hidden, ff);
            if (!_gegluScratch.TryGetValue(shape, out Tensor[] scratch))
            {
                // Made on an uncaptured step: a recording binds the scratch the unrecorded steps already use.
                if (CudaGraphCapture.IsCapturing(cuda)) return false;
                Tensor Make(DType type, params long[] sizes)
                {
                    var t = new Tensor(Allocator, type, sizes);
                    ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                    return t;
                }
                scratch = new[]
                {
                    Make(DType.Int32, k), Make(DType.Float32, k), Make(DType.Float32, k, 2L * ff), Make(DType.Float32, k, ff),
                    Make(DType.UInt8, (long)(hidden / 32) * CudaFusedOps.Q81BlockBytes),
                    Make(DType.UInt8, (long)k * (ff / 32) * CudaFusedOps.Q81BlockBytes),
                };
                _gegluScratch[shape] = scratch;
            }
            int rows = (int)count;
            IntPtr scalePtr = scale != null ? CudaFusedOps.GetDeviceResidentPtr(scale) : IntPtr.Zero;
            using Tensor x2 = x.View(rows, hidden);
            using Tensor logits2 = logits.View(rows, experts);
            var output = new Tensor(Allocator, DType.Float32, rows, hidden);
            bool dp4a = hidden % 32 == 0 && ff % 32 == 0;
            for (int r = 0; r < rows; r++)
            {
                using Tensor xr = x2.Narrow(0, r, 1), lr = logits2.Narrow(0, r, 1), yr = output.Narrow(0, r, 1);
                if (!CudaFusedOps.TryMoEExpertFFNDecode(lr, xr, yr, scratch[0], scratch[1], scratch[2], scratch[3], scalePtr,
                        Ptr(gateUpTable), Ptr(downTable), gateUp.Format, down.Format, experts, k, hidden, ff,
                        dp4a ? scratch[4] : null, dp4a ? scratch[5] : null, useDp4a: dp4a))
                {
                    output.Dispose();
                    return false;
                }
            }
            results[0] = output;
            return true;
        }

        /// <summary>Whether the loaded module's grouped expert kernels read experts of <paramref name="type"/> (an older module
        /// reads some layouts as Q8_0).</summary>
        private static bool ChunkKernelsRead(Dsv4Kernels dk, int type) => CudaMoe.SupportsExpertType(type) && type switch
        {
            7 => dk.DecodesQ5_1Experts,
            19 or 22 => dk.DecodesLowBitIqExperts,
            42 => dk.DecodesLegacyQuants,
            _ => true,
        };

        /// <summary>
        /// A prompt chunk's device-resident routed experts on the grouped kernels the tiered layers already take
        /// (CudaMoe.Experts: the routes grouped by expert on the device, then the tensor-core or int8 grouped GEMMs). The
        /// per-expert loop below them spent 3.0 of a 2048-row step's 3.6 s on 46K launches once every expert of Qwen3.8 Flash
        /// Next's ISTA pack fitted an A40 (its prompt then took 7.4 s against 1.8). The routing is the engines' selection (the K
        /// largest logits, softmax over them; every score NaN picks expert 0, where the executor's router wrote -1,
        /// which the grouped kernels index with).
        /// </summary>
        private bool TryChunkExperts(Tensor x, Tensor logits, Tensor output, IGraphExpertWeights gate, IGraphExpertWeights up,
            IGraphExpertWeights down, int experts, int k, int hidden, int ff, int rows)
        {
            var cuda = (CudaAllocator)Allocator;
            if (hidden % 32 != 0 || ff % 32 != 0 || gate.Format != up.Format || k > 32 || experts > 512 || cuda.Kernels == null
                || CudaGraphCapture.IsCapturing(cuda))
                return false;
            Dsv4Kernels dk = MoeKernels;
            if (dk == null || !ChunkKernelsRead(dk, gate.Format) || !ChunkKernelsRead(dk, down.Format)
                || !GroupedTakes(new[] { gate, up, down }, rows, hidden, ff))
                return false;
            Tensor gateTable = ExpertTable(gate), upTable = ExpertTable(up), downTable = ExpertTable(down);
            if (gateTable == null || upTable == null || downTable == null) return false;
            if (!TryExpertRowBytes(gate, out long gateRow) || !TryExpertRowBytes(up, out long upRow) || !TryExpertRowBytes(down, out long downRow))
                return false;
            var owned = new List<Tensor>();
            try
            {
                var s = new CudaMoeScratch((type, sizes) =>
                {
                    var t = new Tensor(Allocator, type, sizes);
                    owned.Add(t);
                    return t;
                }, rows, experts, k, hidden, ff);
                foreach (Tensor t in new[] { x, logits, output }) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                IntPtr stream = cuda.Stream.Handle;
                dk.MoeSelect(logits, IntPtr.Zero, IntPtr.Zero, null, s.Sel, s.SelW, experts, k, 1, 1f, rows, stream, Dsv4Kernels.RouterSoftmax, keys: true);
                var gw = new DeviceWeight { Type = gate.Format, Ne0 = hidden, Ne1 = ff, RowBytes = gateRow, Table = Ptr(gateTable) };
                var uw = new DeviceWeight { Type = up.Format, Ne0 = hidden, Ne1 = ff, RowBytes = upRow, Table = Ptr(upTable) };
                var dw = new DeviceWeight { Type = down.Format, Ne0 = ff, Ne1 = hidden, RowBytes = downRow, Table = Ptr(downTable) };
                CudaMoe.Experts(dk, cuda.Kernels, s, gw, uw, dw, x, null, output, rows, k, experts, hidden, ff, 0f, GroupedPerSlotMaxRows, stream);
                ((CudaStorage)output.Storage).MarkDeviceModified();
                return true;
            }
            finally
            {
                // The kernels are queued on the allocator's stream: the scratch returns to its pool for later work there.
                foreach (Tensor t in owned) t.Dispose();
            }
        }

        /// <summary>Bytes of one row of a stacked expert weight (every member alike).</summary>
        private static bool TryExpertRowBytes(IGraphExpertWeights set, out long rowBytes)
        {
            rowBytes = 0;
            IGraphWeight first;
            try { first = set.Expert(0); }
            catch (NotSupportedException) { return false; }
            if (first == null || first.Ne1 <= 0 || first.Bytes % first.Ne1 != 0) return false;
            rowBytes = first.Bytes / first.Ne1;
            return true;
        }

        /// <summary>Rows up to which the routed experts run on the direct engines' per-(token, expert) decode kernels, in
        /// pieces of <see cref="GroupedPerSlotMaxRows"/>.</summary>
        private const int DecodeExpertRows = 32;

        /// <summary>
        /// Expert formats the per-slot decode kernels read at least as close to the exact product as the executor's per-row
        /// kernels (the median relative L2 of a two-layer fixture's logits against the managed CPU, A40): Q8_0 8.0e-3 against
        /// 2.5e-2, MXFP4 8.9e-3 against 2.1e-2, IQ3_S 4.0e-2 against 4.9e-2, Q4_0 / IQ2_XXS / IQ2_S / IQ4_NL the same bits,
        /// Q5_1 / Q4_K / Q6_K / IQ2_XS / IQ3_XXS within a tenth. IQ4_XS (2.1e-2 against 8.8e-3) and IQ1_S (1.9e-2 against
        /// 8.6e-3) keep the per-row kernels.
        /// </summary>
        private static bool DecodeKernelsAsExact(int type) => type is not (19 or 23);

        /// <summary>The per-slot kernels' scratch for each expert geometry (never freed while recorded steps may bind it).</summary>
        private readonly Dictionary<(int Experts, int K, int Hidden, int Ff), CudaMoeScratch> _decodeScratch = new();
        private readonly List<Tensor> _decodeScratchTensors = new();

        /// <summary>
        /// The routed experts of decode steps and verify windows (up to <see cref="DecodeExpertRows"/> rows, several
        /// sequences' alike) on the direct engines' per-(token, expert) decode kernels (CudaMoe.Experts' per-slot route, the
        /// engines' own): each slot is computed as a lone token's decode step computes it, so a row's experts never depend
        /// on how many rows the step holds (a verify window's rows are a decode step's bit for bit, and a speculating
        /// request's are a plain one's however many share the step). The executor's batched kernels took 160 us a layer for
        /// a 4-row window of Qwen3.8 Flash Next's Q2_0 experts against these kernels' 83 (A40, nsys). The routing is the
        /// engines' selection (the K largest logits, softmax over them; never an expert -1, which these kernels would index
        /// with); Q8_0 experts are read in the dense matvec's row layout, as the engine reads them. A fixed choice by format
        /// and rows.
        /// </summary>
        private bool TryDecodeExperts(Tensor x, Tensor logits, Tensor output, IGraphExpertWeights gate, IGraphExpertWeights up,
            IGraphExpertWeights down, int experts, int k, int hidden, int ff, int rows)
        {
            var cuda = (CudaAllocator)Allocator;
            if (rows > DecodeExpertRows || hidden % 32 != 0 || ff % 32 != 0 || gate.Format != up.Format || k > 32 || experts > 512
                || cuda.Kernels == null)
                return false;
            // The module and the scratch are made on an uncaptured step (never inside a recording, which would then bind
            // another route than the unrecorded steps take: the first steps of a shape always run unrecorded).
            if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing(cuda))) return false;
            Dsv4Kernels dk = MoeKernels;
            if (dk == null || !ChunkKernelsRead(dk, gate.Format) || !ChunkKernelsRead(dk, down.Format)
                || !DecodeKernelsAsExact(gate.Format) || !DecodeKernelsAsExact(down.Format)) return false;
            Tensor gateTable = ExpertTable(gate), upTable = ExpertTable(up), downTable = ExpertTable(down);
            if (gateTable == null || upTable == null || downTable == null) return false;
            if (!TryExpertRowBytes(gate, out long gateRow) || !TryExpertRowBytes(up, out long upRow) || !TryExpertRowBytes(down, out long downRow))
                return false;
            var shape = (experts, k, hidden, ff);
            if (!_decodeScratch.TryGetValue(shape, out CudaMoeScratch s))
            {
                if (CudaGraphCapture.IsCapturing(cuda)) return false;
                s = new CudaMoeScratch((type, sizes) =>
                {
                    var t = new Tensor(Allocator, type, sizes);
                    ((CudaStorage)t.Storage).EnsureDeviceCurrent();
                    _decodeScratchTensors.Add(t);
                    return t;
                }, GroupedPerSlotMaxRows, experts, k, hidden, ff);
                _decodeScratch[shape] = s;
            }
            foreach (Tensor t in new[] { x, logits, output }) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            IntPtr stream = cuda.Stream.Handle;
            var gw = new DeviceWeight { Type = gate.Format, Ne0 = hidden, Ne1 = ff, RowBytes = gateRow, Table = Ptr(gateTable) };
            var uw = new DeviceWeight { Type = up.Format, Ne0 = hidden, Ne1 = ff, RowBytes = upRow, Table = Ptr(upTable) };
            var dw = new DeviceWeight { Type = down.Format, Ne0 = ff, Ne1 = hidden, RowBytes = downRow, Table = Ptr(downTable) };
            for (int first = 0; first < rows; first += GroupedPerSlotMaxRows)
            {
                int n = Math.Min(GroupedPerSlotMaxRows, rows - first);
                using Tensor xs = x.Narrow(0, first, n), ls = logits.Narrow(0, first, n), outs = output.Narrow(0, first, n);
                dk.MoeSelect(ls, IntPtr.Zero, IntPtr.Zero, null, s.Sel, s.SelW, experts, k, 1, 1f, n, stream, Dsv4Kernels.RouterSoftmax, keys: true);
                CudaMoe.Experts(dk, cuda.Kernels, s, gw, uw, dw, xs, null, outs, n, k, experts, hidden, ff, 0f, GroupedPerSlotMaxRows, stream,
                    q80VecDecode: true);
            }
            ((CudaStorage)output.Storage).MarkDeviceModified();
            return true;
        }

        /// <summary>
        /// The routed experts on the executor's fused kernels. Up to <see cref="DecodeExpertRows"/> rows each run as a lone
        /// decode row (the one-row kernel a row): the multi-row kernel rounds apart from it, so a verify window's rows had
        /// differed from the decode rows at their positions where the per-slot kernels do not take the format.
        /// </summary>
        private bool PerRowExperts(Tensor x, Tensor logits, Tensor output, IGraphExpertWeights gate, IGraphExpertWeights up,
            IGraphExpertWeights down, int experts, int k, int hidden, int ff, int rows)
        {
            if (rows > 1 && rows <= DecodeExpertRows)
            {
                for (int r = 0; r < rows; r++)
                {
                    using Tensor xr = x.Narrow(0, r, 1), lr = logits.Narrow(0, r, 1), outr = output.Narrow(0, r, 1);
                    if (!PerRowExperts(xr, lr, outr, gate, up, down, experts, k, hidden, ff, 1)) return false;
                }
                return true;
            }
            Tensor gateTable = ExpertTable(gate), upTable = ExpertTable(up), downTable = ExpertTable(down);
            if (gateTable == null || upTable == null || downTable == null) return false;
            bool gateUpDp4a = CudaQuantizedOps.IsMoeDp4aEnabledForType(gate.Format) && CudaFusedOps.IsMoeDp4aDimensionSupported(gate.Format, hidden);
            bool downDp4a = CudaQuantizedOps.IsMoeDp4aEnabledForType(down.Format) && CudaFusedOps.IsMoeDp4aDimensionSupported(down.Format, ff);
            long routed = (long)rows * k;
            using var selected = new Tensor(Allocator, DType.Int32, routed);
            using var routing = new Tensor(Allocator, DType.Float32, routed);
            using var gateOut = new Tensor(Allocator, DType.Float32, routed, ff);
            using var upOut = new Tensor(Allocator, DType.Float32, routed, ff);
            using Tensor inputQ8 = gateUpDp4a ? new Tensor(Allocator, DType.UInt8, (long)rows * (hidden / 32) * CudaFusedOps.Q81BlockBytes) : null;
            using Tensor gateQ8 = downDp4a ? new Tensor(Allocator, DType.UInt8, routed * (ff / 32) * CudaFusedOps.Q81BlockBytes) : null;
            return rows == 1
                ? CudaFusedOps.TryMoEExpertFFNDecodeSwiGLU(logits, x, output, selected, routing, gateOut, upOut, IntPtr.Zero,
                    Ptr(gateTable), Ptr(upTable), Ptr(downTable), gate.Format, down.Format, experts, k, hidden, ff,
                    null, IntPtr.Zero, inputQ8, gateQ8, gateUpDp4a, downDp4a)
                : CudaFusedOps.TryMoEExpertFFNPrefillSwiGLU(logits, x, output, selected, routing, gateOut, upOut, IntPtr.Zero,
                    Ptr(gateTable), Ptr(upTable), Ptr(downTable), gate.Format, down.Format, experts, k, hidden, ff, rows,
                    null, IntPtr.Zero, inputQ8, gateQ8, gateUpDp4a, downDp4a);
        }

        /// <summary>A prompt chunk's experts: the routing on the host (the device router's selection and weights), then
        /// each selected expert once over its rows (gathered), scattered back weighted.</summary>
        private bool GroupedExperts(Tensor x, Tensor logits, Tensor output, IGraphExpertWeights gate, IGraphExpertWeights up,
            IGraphExpertWeights down, int experts, int k)
        {
            int rows = (int)x.Sizes[0];
            float[] scores = logits.GetElementsAsFloat(rows * experts);
            var byExpert = new List<(int Row, float Weight)>[experts];
            var top = new float[k];
            var index = new int[k];
            for (int r = 0; r < rows; r++)
            {
                RouteRow(scores, r * experts, experts, k, top, index);
                for (int j = 0; j < k; j++)
                    if (index[j] >= 0) (byExpert[index[j]] ??= new()).Add((r, top[j]));
            }
            Ops.Fill(output, 0f);
            for (int e = 0; e < experts; e++)
            {
                var batch = byExpert[e];
                if (batch == null) continue;
                var rowIds = new int[batch.Count];
                var rowWeights = new float[batch.Count];
                for (int i = 0; i < rowIds.Length; i++) (rowIds[i], rowWeights[i]) = batch[i];
                using var ids = new Tensor(Allocator, DType.Int32, rowIds.Length);
                ids.SetElementsAsInt(rowIds);
                using var w = new Tensor(Allocator, DType.Float32, rowWeights.Length);
                w.SetElementsAsFloat(rowWeights);
                using Tensor xs = Ops.IndexSelect(null, x, ids);
                using Tensor g = ExpertMatMul(gate, e, xs);
                using Tensor u = ExpertMatMul(up, e, xs);
                Ops.SiLUMul(g, g, u);
                using Tensor d = ExpertMatMul(down, e, g);
                if (!CudaFusedOps.TryMoEScatterAddWeightedRows(output, d, ids, w)) return false;
            }
            return true;
        }

        /// <summary>ts_moe_router_f32 on the host: the K largest logits (a later equal logit does not displace an
        /// earlier one), softmax over them.</summary>
        private static void RouteRow(float[] logits, int offset, int experts, int k, float[] top, int[] index)
        {
            Array.Fill(top, float.MinValue);
            Array.Fill(index, -1);
            for (int e = 0; e < experts; e++)
            {
                float v = logits[offset + e];
                int min = 0;
                for (int j = 1; j < k; j++) if (top[j] < top[min]) min = j;
                if (v > top[min]) { top[min] = v; index[min] = e; }
            }
            float max = float.MinValue;
            for (int j = 0; j < k; j++) max = MathF.Max(max, top[j]);
            float sum = 0f;
            for (int j = 0; j < k; j++) { top[j] = MathF.Exp(top[j] - max); sum += top[j]; }
            float inv = sum > 0f ? 1f / sum : 0f;
            for (int j = 0; j < k; j++) top[j] *= inv;
        }

        private readonly Dictionary<IGraphExpertWeights, Tensor> _expertTables = new(ReferenceEqualityComparer.Instance);

        /// <summary>A stacked expert weight's table of its members' resident device copies ([experts] pointers, as
        /// int pairs), or null when a member is not resident on this device (then reported once).</summary>
        private Tensor ExpertTable(IGraphExpertWeights set)
        {
            lock (_expertTables)
            {
                if (_expertTables.TryGetValue(set, out Tensor table)) return table;
                var cuda = (CudaAllocator)Allocator;
                var words = new int[2 * set.Ne2];
                for (int e = 0; e < set.Ne2; e++)
                {
                    IGraphWeight member;
                    try { member = set.Expert(e); }
                    catch (NotSupportedException) { member = null; }
                    if (member == null || !CudaQuantizedOps.TryGetResidentDevicePtr(cuda, member.CacheKey, out IntPtr ptr, out int type)
                        || type != set.Format)
                    {
                        Console.Error.WriteLine($"WARNING: CUDA routed experts: expert {e} of a stacked weight is not resident on " +
                            $"device {cuda.DeviceId}; its layer's experts run as separate products.");
                        return _expertTables[set] = null;
                    }
                    long v = ptr.ToInt64();
                    words[2 * e] = unchecked((int)v);
                    words[2 * e + 1] = unchecked((int)(v >> 32));
                }
                table = new Tensor(Allocator, DType.Int32, words.Length);
                table.SetElementsAsInt(words);
                ((CudaStorage)table.Storage).EnsureDeviceCurrent();
                return _expertTables[set] = table;
            }
        }

        /// <summary>A streamed expert's device copy goes once the step used it: only the layer's tier stays resident.</summary>
        protected override void ReleaseStreamedExpert(IGraphWeight expert)
        {
            if (Allocator is CudaAllocator cuda && expert.CacheKey != IntPtr.Zero)
                CudaQuantizedOps.ReleaseQuantizedWeight(cuda, expert.CacheKey);
        }

        /// <summary>A step's activations quantized to q8_1 for the decode-size products (rows up to 16), by the storage and
        /// offset they were read from: the products of one activation (q, k and v; a block's gate and up) quantize it once.
        /// Released when the run ends (a storage object is never written again while it is a node's value), within a
        /// recorded run's capture.</summary>
        private readonly Dictionary<(CudaStorage Storage, long Offset, long InDim, long Rows), Tensor> _quantized = new();

        protected override void BeginRun()
        {
            foreach (Tensor t in _quantized.Values) t.Dispose();
            _quantized.Clear();
            _runOrdinal++;
            StepBoundary(launch: false);
            if (_tradePhase != 0 && !CudaGraphCapture.IsCapturing((CudaAllocator)Allocator)) StepsBesideTrades++;
        }

        /// <summary>The decode-once kernels' module where they take a decode-size product of this weight (up to 8 rows of a
        /// 2-D weight in one of their formats), else null.</summary>
        /// <summary>A q8_1 buffer for <paramref name="rows"/> rows of <paramref name="inDim"/> values.</summary>
        private Tensor Q81Rows(long rows, long inDim) => new Tensor(Allocator, DType.UInt8, rows * (inDim / 32) * CudaKernels.Q81BlockBytes);

        /// <summary><paramref name="q"/> (taken over) is <paramref name="x"/>'s rows as q8_1, written by the kernel that made x:
        /// the products that read x this run take it (<see cref="QuantizedOnce"/>).</summary>
        private void KeepQuantized(Tensor x, long inDim, long rows, Tensor q)
        {
            var key = ((CudaStorage)x.Storage, x.StorageOffset, inDim, rows);
            var cache = _branchQuantized ?? _quantized;
            if (cache.TryGetValue(key, out Tensor old)) old.Dispose();
            ((CudaStorage)q.Storage).MarkDeviceModified();
            cache[key] = q;
        }

        /// <summary>A drafter's activations as split q8_1 rows (int8 values, then a float scale a 32-value block) for the int8
        /// tensor-core products, by the storage and offset they were read from; released when the run ends.</summary>
        private readonly Dictionary<(CudaStorage Storage, long Offset, long InDim, long Rows), (Tensor Q, Tensor D)> _splitQuantized = new();

        /// <summary>The rows of x as split q8_1, once a run for every product that reads them.</summary>
        private (Tensor Q, Tensor D) SplitQuantizedOnce(CudaAllocator cuda, Tensor x, CudaStorage xs, long inDim, long rows)
        {
            var key = (xs, x.StorageOffset, inDim, rows);
            if (_splitQuantized.TryGetValue(key, out (Tensor Q, Tensor D) split)) return split;
            split = (new Tensor(Allocator, DType.UInt8, rows * inDim), new Tensor(Allocator, DType.Float32, rows * (inDim / 32)));
            xs.EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            cuda.Kernels.LaunchQuantizeQ81SplitRows(Ptr(x), Ptr(split.Q), Ptr(split.D), (int)inDim, (int)rows, cuda.Stream.Handle);
            ((CudaStorage)split.Q.Storage).MarkDeviceModified();
            ((CudaStorage)split.D.Storage).MarkDeviceModified();
            return _splitQuantized[key] = split;
        }

        /// <summary>The rows of x quantized to q8_1, once a run for every product that reads them.</summary>
        private Tensor QuantizedOnce(CudaAllocator cuda, Tensor x, CudaStorage xs, long inDim, long rows)
        {
            var key = (xs, x.StorageOffset, inDim, rows);
            if (_quantized.TryGetValue(key, out Tensor xq)) return xq;
            // A concurrent region keeps its copies to itself: the other stream would read them before they are written.
            if (_branchQuantized != null && _branchQuantized.TryGetValue(key, out xq)) return xq;
            xq = new Tensor(Allocator, DType.UInt8, rows * (inDim / 32) * CudaKernels.Q81BlockBytes);
            xs.EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            CudaQuantizedOps.QuantizeRowsQ81(cuda, Ptr(x), Ptr(xq), (int)inDim, (int)rows);
            ((CudaStorage)xq.Storage).MarkDeviceModified();
            (_branchQuantized ?? _quantized)[key] = xq;
            return xq;
        }

        // ---- concurrent regions (GraphFusion.ConcurrentBranch)

        /// <summary>Rows up to which a concurrent region runs on the second stream (decode steps and verify windows, whose
        /// kernels leave most of the device idle; a prompt chunk's fill it).</summary>
        private const int ConcurrentMaxRows = 16;
        private CudaStream _sideStream;
        private IntPtr _forkEvent, _joinEvent;
        private Dictionary<(CudaStorage Storage, long Offset, long InDim, long Rows), Tensor> _branchQuantized;
        private Action _pendingJoin;

        protected override bool RunsConcurrently(GraphFusion kind)
            => kind == GraphFusion.ConcurrentBranch && Kernels != null;

        /// <summary>
        /// A decode-size concurrent region (a shared expert beside the router and the routed experts, the Qwen3.8 engines'
        /// forked shared-expert stream) runs on a second stream: it starts after everything queued so far and the step's
        /// next work does not wait for it until its results are read (<see cref="BeforeRead"/>). A recorded step holds both
        /// branches. Every block returned in between is held back until the streams join, so neither stream is handed
        /// memory the other may still read.
        /// </summary>
        protected override bool BeginConcurrent(Tensor[] inputs)
        {
            if (_branchQuantized != null || inputs.Length == 0 || inputs[0] == null || inputs[0].Storage is not CudaStorage) return false;
            long width = inputs[0].Sizes[^1];
            if (width <= 0 || inputs[0].ElementCount() / width > ConcurrentMaxRows) return false;
            _pendingJoin?.Invoke();
            // Deferred norms run on this stream first: the other one would write them where this one never waits.
            while (_deferredNorms.Count > 0)
                FinishDeferred(_deferredNorms[0], _deferredNorms[0].Normed);
            var cuda = (CudaAllocator)Allocator;
            cuda.Context.MakeCurrent();
            if (_sideStream == null)
            {
                _sideStream = CudaStream.Create();
                CudaDriverApi.cuEventCreate(out _forkEvent, 2 /* CU_EVENT_DISABLE_TIMING */).ThrowOnError();
                CudaDriverApi.cuEventCreate(out _joinEvent, 2).ThrowOnError();
            }
            CudaDriverApi.cuEventRecord(_forkEvent, cuda.MainStream.Handle).ThrowOnError();
            CudaDriverApi.cuStreamWaitEvent(_sideStream.Handle, _forkEvent, 0).ThrowOnError();
            cuda.EnterSideStream(_sideStream);
            _branchQuantized = new();
            return true;
        }

        protected override void EndConcurrent(Tensor[] results)
        {
            var cuda = (CudaAllocator)Allocator;
            CudaDriverApi.cuEventRecord(_joinEvent, _sideStream.Handle).ThrowOnError();
            cuda.LeaveSideStream();
            foreach (Tensor t in _branchQuantized.Values) t.Dispose();
            _branchQuantized = null;
            bool joined = false;
            Action join = null;
            join = () =>
            {
                if (joined) return;
                joined = true;
                if (ReferenceEquals(_pendingJoin, join)) _pendingJoin = null;
                cuda.Context.MakeCurrent();
                CudaDriverApi.cuStreamWaitEvent(cuda.MainStream.Handle, _joinEvent, 0).ThrowOnError();
                cuda.EndDeferredReturns();
            };
            _pendingJoin = join;
            foreach (Tensor r in results)
                if (r?.Storage is CudaStorage storage) _joins.Add((storage, join));
            PendingWrites = _joins.Count > 0 || AnyDeferred;
            if (_joins.Count == 0) join();
        }

        /// <summary>
        /// A float weight's product at <see cref="GraphProductPrecision.ExactRows"/> (DeepSeek V4.1's F32 router and hyper-connection
        /// mixes, its BF16 compressors and indexer projections) on <see cref="CudaGraphKernels.LaunchRowsProduct"/>: every output
        /// reduced in one order fixed by the inputs (2,048-input parts, 32 fmaf lanes over input pairs, a shuffle tree, the parts in
        /// order) at any column count, the GGML backend's kernels and launch choices, so a request's row computes what it computes
        /// alone and the same bits ggml_cuda's ExactRows gives. F32 weight tensors and F32 / F16 / BF16 weights resident on this
        /// device; null (the usual product) for a row block of a weight, another format, or a module without the kernels.
        /// </summary>
        protected override Tensor ExactRowsProduct(Value weight, Tensor x, RunState run)
        {
            var cuda = (CudaAllocator)Allocator;
            if (weight.Weight is IGraphWeight { Format: GraphFormat.Q8_0 or Q6K } quantized) return ExactRowsQuantized(quantized, weight, x, run);
            CudaGraphKernels kernels = Kernels;
            if (ExactRowsDisabledForTests || kernels is not { TakesRowsProduct: true } || x.Storage is not CudaStorage || x.ElementType != DType.Float32)
                return null;
            IntPtr w;
            int type;
            long k, n;
            if (weight.Weight is IGraphWeight gw)
            {
                k = gw.Ne0;
                n = gw.Ne1;
                if (gw.Ne2 > 1 || (weight.Rows != 0 && (weight.FirstRow != 0 || weight.Rows != n)) || gw.Format is not (0 or 1 or 30)
                    || gw.CacheKey == IntPtr.Zero || CudaGraphCapture.IsCapturing(cuda) && !CudaQuantizedOps.TryGetResidentDevicePtr(cuda, gw.CacheKey, out _, out _))
                    return null;
                if (!CudaGraphCapture.IsCapturing(cuda))
                    CudaQuantizedOps.TryEnsureResident(cuda, gw.CacheKey, gw.Data, gw.Format, k, n, gw.Bytes, out _, out _);
                if (!CudaQuantizedOps.TryGetResidentDevicePtr(cuda, gw.CacheKey, out w, out type) || type != gw.Format) return null;
            }
            else if (weight.Tensor is { } wt && wt.DimensionCount == 2 && wt.ElementType == DType.Float32 && wt.IsContiguous()
                && wt.Storage is CudaStorage)
            {
                n = wt.Sizes[0];
                k = wt.Sizes[1];
                type = 0;
                ((CudaStorage)wt.Storage).EnsureDeviceCurrent();
                w = Ptr(wt);
            }
            else return null;
            long elem = type == 0 ? 4 : 2;
            if (k < 1 || n < 1 || x.Sizes[^1] != k || x.ElementCount() % k != 0) return null;
            long c = x.ElementCount() / k;
            Tensor xc = x.IsContiguous() ? x : run.Keep(Ops.NewContiguous(x));
            var output = new Tensor(Allocator, DType.Float32, CudaGraphKernels.RowsProductFloats(k, n, c));
            Launch(new[] { xc }, output, (kn, stream) => kn.LaunchRowsProduct(w, k * elem, type, Ptr(xc), Ptr(output), k, n, c, stream));
            ExactRowsProducts++;
            long[] sizes = x.Sizes.ToArray();
            sizes[^1] = n;
            using (output)
            using (Tensor head = output.Narrow(0, 0, n * c))
                return head.View(sizes);
        }

        private const int Q6K = 14;

        /// <summary>
        /// A Q8_0 or Q6_K weight's product at <see cref="GraphProductPrecision.ExactRows"/> (DeepSeek V4.1's Q8_0 and Q6_K
        /// matrices, through the family's ExactFloatRowProducts declaration) over decode rows (up to 16: decode steps, several
        /// sequences' steps, verify windows), on the legacy engine's own kernels: the shared routing's q8_1 kernels that compute
        /// each row as a one-row call does (CudaQuantizedOps.TryResidentMatmulQ81: the Q8_0 vec and Q6_K dp4a kernels the legacy's
        /// DenseMatMul takes with rowInvariant), over the step's q8_1 rows (quantized once). These products had taken the
        /// decode-once dense kernels (nsys, V4.1 over four A40s: 0.9 ms a decode step slower in all than the legacy's; the bench's
        /// decode 30.50 -> 30.80 tok/s). Null (the usual product) for more rows: a prompt's (MMQ up to 512 rows, then dequant + F16
        /// GEMM, as the legacy's; S5b decision (1)(b)), a row block, a program with F32 or direct products, or a weight not
        /// resident in ggml's blocks.
        /// </summary>
        private Tensor ExactRowsQuantized(IGraphWeight weight, Value value, Tensor x, RunState run)
        {
            var cuda = (CudaAllocator)Allocator;
            long k = weight.Ne0, n = weight.Ne1;
            if (ExactRowsDisabledForTests || ExactRowsQuantizedDisabledForTests || FloatProducts || DirectProducts || cuda.Kernels == null || x.Storage is not CudaStorage
                || x.ElementType != DType.Float32 || weight.Ne2 > 1 || (value.Rows != 0 && (value.FirstRow != 0 || value.Rows != n))
                || k % 32 != 0 || k > int.MaxValue || n > int.MaxValue || x.Sizes[^1] != k || x.ElementCount() % k != 0
                || weight.CacheKey == IntPtr.Zero)
                return null;
            long rows = x.ElementCount() / k;
            if (rows > CudaKernels.Q80VecMaxRows) return null;
            if (!CudaGraphCapture.IsCapturing(cuda))
                CudaQuantizedOps.TryEnsureResident(cuda, weight.CacheKey, weight.Data, weight.Format, k, n, weight.Bytes, out _, out _);
            if (!CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr wPtr, out int type) || type != weight.Format
                || !CudaQuantizedOps.ResidentMatmulTakesQ81(type, (int)k, (int)n, (int)rows))
                return null;
            ReadNow(x);
            Tensor xc = x.IsContiguous() ? x : run.Keep(Ops.NewContiguous(x));
            ((CudaStorage)xc.Storage).EnsureDeviceCurrent();
            var y = new Tensor(Allocator, DType.Float32, rows, n);
            ((CudaStorage)y.Storage).EnsureDeviceCurrent();
            Tensor xq = QuantizedOnce(cuda, xc, (CudaStorage)xc.Storage, k, rows);
            cuda.Context.MakeCurrent();
            if (!CudaQuantizedOps.TryResidentMatmulQ81(cuda, wPtr, type, Ptr(xq), Ptr(y), (int)k, (int)n, (int)rows))
            {
                y.Dispose();
                return null;
            }
            ((CudaStorage)y.Storage).MarkDeviceModified();
            ExactRowsQuantizedProducts++;
            long[] sizes = x.Sizes.ToArray();
            sizes[^1] = n;
            using (y)
                return y.View(sizes);
        }

        /// <summary>Products <see cref="ExactRowsProduct"/> ran (tests, probes).</summary>
        internal long ExactRowsProducts { get; private set; }

        /// <summary>Q8_0 / Q6_K products <see cref="ExactRowsQuantized"/> ran on the legacy's kernels (tests, probes).</summary>
        internal long ExactRowsQuantizedProducts { get; private set; }

        /// <summary>Tests: ExactRows products take the executor's usual products.</summary>
        internal bool ExactRowsDisabledForTests { get; set; }

        /// <summary>Tests and diagnosis: quantized decode rows take the usual product, not the one-row q8_1 kernels
        /// (<see cref="ExactRowsQuantized"/>).</summary>
        internal bool ExactRowsQuantizedDisabledForTests { get; set; }

        /// <summary>
        /// A weight in groups of its rows times each group's columns (DeepSeek's grouped output LoRA as one product: 8 groups of
        /// 1,024 rows over [4,096, rows, 8]) on the kernels each group's product takes as a weight of its own, into the groups'
        /// slices of one result: a decode-size product (up to 32 columns) on the decode-once kernels over the columns' q8_1 rows,
        /// quantized once for every group, with the group's row count (so each value is the group-weight product's, bit for
        /// bit); a prompt's on the shared routing (CudaQuantizedOps.RunResidentMatmul, as such a weight's product). The groups
        /// had run as weights of their own whose results a chain of seven joins put together (V4.1 decode: 15 device copies a
        /// layer, ~0.75 ms a step on four A40s). Elsewhere (a drafter's weight, F32 products, a weight not resident in ggml's
        /// layout, other formats at decode size) the base's group-by-group products.
        /// </summary>
        /// <summary>
        /// A grouped product that asks for F32 operands (<see cref="GraphProductPrecision.F32Operands"/>: GLM-5.3 Flash's latent head
        /// products attn_k_b and attn_v_b, a group a head, at decode size) over a Q8_0 weight's blocks as they are, each value
        /// dequantized exactly and the activations F32 (CudaGraphKernels.LaunchGroupedQ8Rows: a warp an output row, every row's
        /// products summed in one order whatever the row count). The family had taken them as F32 tensors (decision D19: the
        /// dequantized blocks, the same values) through cuBLAS's batched F32 mat-vec, 33.5 MB a product read at 52 us on an A40;
        /// the blocks are 8.9 MB. Null (the usual grouped product) past <see cref="CudaGraphKernels.GroupedQ8MaxRows"/> rows,
        /// for another format or shape, or a module without the kernels.
        /// </summary>
        private Tensor TryGroupedQ8F32(IGraphWeight weight, long groupRows, long groups, long columns, Tensor x, RunState run)
        {
            var cuda = (CudaAllocator)Allocator;
            CudaGraphKernels kernels = Kernels;
            long k = weight.Ne0;
            if (kernels is not { TakesGroupedQ8Rows: true } || weight.Format != 8 || columns > CudaGraphKernels.GroupedQ8MaxRows
                || k % 128 != 0 || groupRows > int.MaxValue || groups > 65535 || x.ElementCount() != groups * columns * k)
                return null;
            if (!CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr wPtr, out int type) || type != 8)
            {
                // Made resident at the eager run before a recording; a recording that finds it missing runs unrecorded (the
                // usual grouped product rounds the activations to q8_1: not the program's F32 operands).
                if (CudaGraphCapture.IsCapturing(cuda))
                    throw new CudaGraphCaptureAbortedException("a grouped F32-operand product's Q8_0 weight is made resident outside a recording");
                return null;
            }
            ReadNow(x);
            Tensor xc = x.IsContiguous() ? x : run.Keep(Ops.NewContiguous(x));
            var y = new Tensor(Allocator, DType.Float32, groups, columns, groupRows);
            Launch(new[] { xc }, y, (kn, stream) => kn.LaunchGroupedQ8Rows(wPtr, Ptr(xc), Ptr(y), (int)k, (int)groupRows, (int)groups, (int)columns, stream));
            GroupedQ8F32Products++;
            return y;
        }

        /// <summary>Grouped products run as <see cref="TryGroupedQ8F32"/> (tests, probes).</summary>
        internal long GroupedQ8F32Products { get; private set; }

        protected override Tensor GroupedWeightProduct(IGraphWeight weight, long groupRows, long groups, Tensor x, RunState run, bool exactRows)
        {
            var cuda = (CudaAllocator)Allocator;
            long k = weight.Ne0, columns = Ne(x)[1];
            if (GroupedProductsDisabledForTests || FloatProducts || DirectProducts || Drafting || _branchQuantized != null
                || x.Storage is not CudaStorage || x.ElementType != DType.Float32 || weight.Ne2 > 1 || weight.Ne1 != groupRows * groups
                || weight.Bytes % weight.Ne1 != 0 || k > int.MaxValue || groupRows > int.MaxValue || columns < 1 || columns > int.MaxValue
                || weight.CacheKey == IntPtr.Zero || _drafterWeights.Contains(weight.CacheKey) || cuda.Kernels == null)
                return base.GroupedWeightProduct(weight, groupRows, groups, x, run, exactRows);
            if (!CudaGraphCapture.IsCapturing(cuda))
                CudaQuantizedOps.TryEnsureResident(cuda, weight.CacheKey, weight.Data, weight.Format, k, weight.Ne1, weight.Bytes, out _, out _);
            if (ProductOperandsF32Requested && TryGroupedQ8F32(weight, groupRows, groups, columns, x, run) is { } f32Operands)
                return f32Operands;
            Dsv4Kernels dk = null;
            bool decode = columns <= DenseDecodeRows;
            if (!CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr wPtr, out int type) || type != weight.Format
                || !CudaQuantizedOps.SupportsMatmulType(type) || type is 0 or 1 or 30
                || (decode && (k % 32 != 0 || (dk = DecodeOnce(type, k, Math.Min(columns, DecodeOnceRows), weight)) == null)))
                return base.GroupedWeightProduct(weight, groupRows, groups, x, run, exactRows);
            ReadNow(x);
            Tensor xc = x.IsContiguous() ? x : run.Keep(Ops.NewContiguous(x));             // [groups, columns, k]
            var y = new Tensor(Allocator, DType.Float32, groups, columns, groupRows);
            ((CudaStorage)y.Storage).EnsureDeviceCurrent();
            ((CudaStorage)xc.Storage).EnsureDeviceCurrent();
            long rowBytes = weight.Bytes / weight.Ne1;
            IntPtr stream = cuda.Stream.Handle;
            if (decode)
            {
                Tensor xq = QuantizedOnce(cuda, xc, (CudaStorage)xc.Storage, k, groups * columns);
                cuda.Context.MakeCurrent();
                long qRow = k / 32 * CudaKernels.Q81BlockBytes;
                for (long g = 0; g < groups; g++)
                    for (long first = 0; first < columns; first += DecodeOnceRows)
                        dk.DenseQ81Rows(wPtr + (nint)(g * groupRows * rowBytes), Ptr(xq) + (nint)((g * columns + first) * qRow),
                            Ptr(y) + (nint)((g * columns + first) * groupRows * sizeof(float)), type, (int)groupRows, (int)k, rowBytes,
                            (int)Math.Min(DecodeOnceRows, columns - first), stream);
            }
            else
            {
                cuda.Context.MakeCurrent();
                for (long g = 0; g < groups; g++)
                    CudaQuantizedOps.RunResidentMatmul(cuda, cuda.Kernels, wPtr + (nint)(g * groupRows * rowBytes), type,
                        Ptr(xc) + (nint)(g * columns * k * sizeof(float)), Ptr(y) + (nint)(g * columns * groupRows * sizeof(float)),
                        (int)k, (int)groupRows, (int)columns);
            }
            ((CudaStorage)y.Storage).MarkDeviceModified();
            GroupedProducts++;
            return y;
        }

        /// <summary>Grouped products <see cref="GroupedWeightProduct"/> ran on its own kernels (tests, probes).</summary>
        internal long GroupedProducts { get; private set; }

        /// <summary>Tests: grouped products take the base's group-by-group products.</summary>
        internal bool GroupedProductsDisabledForTests { get; set; }

        /// <summary>
        /// A row block of a weight read alone (a draft head scoring the 151,643 ids of the Qwen2 base vocabulary out of
        /// Qwen3.8's 248,320) at decode size, on the decode-once kernels over the block's rows only. The whole product had
        /// read every row and the block was sliced from it: 975 us of each draft step against 600 for the block (Qwen3.8
        /// Flash Next's MTP head, A40). The kernel walks an output row with as many warps as the whole product's
        /// (Dsv4Kernels.DenseFastWarps), so each value is the whole product's bit for bit; otherwise the whole product runs.
        /// </summary>
        protected override Tensor QuantizedMatMulRows(IGraphWeight weight, Tensor x, long firstRow, long outRows)
        {
            ReadNow(x);
            var cuda = (CudaAllocator)Allocator;
            long rows = x.Sizes[0], inDim = weight.Ne0;
            if (rows < 1 || rows > DenseDecodeRows || weight.Ne2 > 1 || weight.Ne1 <= 0 || weight.Ne1 > int.MaxValue
                || weight.Bytes % weight.Ne1 != 0 || firstRow < 0 || outRows < 1 || firstRow + outRows > weight.Ne1
                || x.Storage is not CudaStorage xs || x.ElementType != DType.Float32 || !x.IsContiguous() || x.ElementCount() != rows * inDim
                || inDim % 32 != 0 || inDim > int.MaxValue || weight.CacheKey == IntPtr.Zero || cuda.Kernels == null)
                return null;
            if (!CudaGraphCapture.IsCapturing(cuda))
                CudaQuantizedOps.TryEnsureResident(cuda, weight.CacheKey, weight.Data, weight.Format, inDim, weight.Ne1, weight.Bytes, out _, out _);
            if (!CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr wPtr, out int type) || type == 30
                || DecodeOnce(type, inDim, Math.Min(rows, DecodeOnceRows), weight) is not { } dk
                || dk.DenseFastWarps((int)weight.Ne1) != dk.DenseFastWarps((int)outRows))
                return null;
            long rowBytes = weight.Bytes / weight.Ne1, qRow = inDim / 32 * CudaKernels.Q81BlockBytes;
            Tensor xq = QuantizedOnce(cuda, x, xs, inDim, rows);
            var product = new Tensor(Allocator, DType.Float32, rows, outRows);
            ((CudaStorage)product.Storage).EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            for (long first = 0; first < rows; first += DecodeOnceRows)
                dk.DenseQ81Rows(wPtr + (nint)(firstRow * rowBytes), Ptr(xq) + (nint)(first * qRow), Ptr(product) + (nint)(first * outRows * sizeof(float)),
                    type, (int)outRows, (int)inDim, rowBytes, (int)Math.Min(DecodeOnceRows, rows - first), cuda.Stream.Handle);
            ((CudaStorage)product.Storage).MarkDeviceModified();
            return product;
        }

        /// <summary>The dense row kernels over q8_1 rows for a decode-size product of the IQ2 formats: IQ2_XXS and IQ2_XS
        /// (Dsv4Kernels.DenseQ81RowsSupports), and IQ2_S where the module decodes the low-bit IQ formats; and of Q4_0 and Q5_0,
        /// whose rows are each the one-row call's there (Dsv4DenseRowInvarianceTests). Null otherwise, for
        /// any format DecodeOnce takes, and in a program whose products keep their activations in F32 (FloatProducts): these
        /// kernels read q8_1 rows, and such a program keeps the F32 route it had. The IQ3 formats take
        /// <see cref="DenseF32Rows"/>.</summary>
        private Dsv4Kernels DenseRows(int type, long inDim, IGraphWeight weight)
        {
            if (FloatProducts) return null;
            // Q4_0 and Q5_0 too (ISTA's Flash Next keeps shared-expert down projections in both): they had taken the general
            // resident product, whose kernel is chosen by the rows, so a batched decode step computed a sequence's row unlike the
            // same row alone (from Flash Next's first layer on, beside another sequence on an A40).
            if (type is not (2 or 6 or 16 or 17 or 22) || weight.Ne2 > 1 || weight.Bytes % weight.Ne1 != 0 || inDim > int.MaxValue) return null;
            if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing((CudaAllocator)Allocator))) return null;
            Dsv4Kernels dk = MoeKernels;
            if (dk == null) return null;
            bool reads = type == 22 ? dk.DecodesLowBitIqExperts && inDim % 256 == 0 : Dsv4Kernels.DenseQ81RowsSupports(type, (int)inDim);
            return reads ? dk : null;
        }

        /// <summary>The dense row kernels over F32 activations (Dsv4Kernels.DenseF32Rows) for a decode-size product of the IQ3
        /// formats, IQ3_XXS and IQ3_S. Null for other formats, where the module has no such kernel, and in a FloatProducts
        /// program (which keeps the F32 route it had).</summary>
        private Dsv4Kernels DenseF32Rows(int type, long inDim, IGraphWeight weight)
        {
            if (FloatProducts) return null;
            if (type is not (18 or 21) || weight.Ne2 > 1 || weight.Bytes % weight.Ne1 != 0 || inDim > int.MaxValue
                || !Dsv4Kernels.DenseF32RowsSupports(type, (int)inDim)) return null;
            if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing((CudaAllocator)Allocator))) return null;
            Dsv4Kernels dk = MoeKernels;
            return dk != null && dk.HasDenseF32Rows ? dk : null;
        }

        private Dsv4Kernels DecodeOnce(int type, long inDim, long rows, IGraphWeight weight)
        {
            if (rows > 8 || weight.Ne2 > 1 || weight.Bytes % weight.Ne1 != 0) return null;
            // The module loads on an uncaptured step (never inside a recording).
            if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing((CudaAllocator)Allocator))) return null;
            Dsv4Kernels dk = MoeKernels;
            return dk != null && dk.DenseFastReads(type, inDim) ? dk : null;
        }

        /// <summary>Narrow BF16 weights as F32 copies (by cache key), for the split-K GEMV; made on an uncaptured step.</summary>
        private readonly Dictionary<IntPtr, Tensor> _narrowF32 = new();
        private Tensor _gemvScratch;

        private unsafe Tensor NarrowF32(CudaAllocator cuda, IntPtr key, IntPtr bf16, long inDim, long outDim)
        {
            if (_narrowF32.TryGetValue(key, out Tensor copy)) return copy;
            if (CudaGraphCapture.IsCapturing(cuda) || key == IntPtr.Zero || inDim % 4 != 0) return null;
            long n = inDim * outDim;
            var bits = new ushort[n];
            cuda.Context.MakeCurrent();
            cuda.Stream.Synchronize();
            fixed (ushort* p = bits)
                CudaDriverApi.cuMemcpyDtoH((IntPtr)p, bf16, (UIntPtr)(ulong)(n * sizeof(ushort))).ThrowOnError();
            var values = new float[n];
            for (long i = 0; i < n; i++) values[i] = BitConverter.Int32BitsToSingle(bits[i] << 16);
            copy = new Tensor(Allocator, DType.Float32, outDim, inDim);
            copy.SetElementsAsFloat(values);
            ((CudaStorage)copy.Storage).EnsureDeviceCurrent();
            return _narrowF32[key] = copy;
        }

        private Tensor GemvScratch(CudaAllocator cuda)
        {
            if (_gemvScratch != null) return _gemvScratch;
            _gemvScratch = new Tensor(Allocator, DType.Float32, Dsv4Kernels.GemvScratchFloats);
            ((CudaStorage)_gemvScratch.Storage).EnsureDeviceCurrent();
            return _gemvScratch;
        }

        /// <summary>BF16 products of up to this many rows take the row-invariant kernels (decode steps and verify windows,
        /// several sequences' alike).</summary>
        private const int Bf16DecodeRows = 32;
        /// <summary>Rows the decode-once kernels take in one call, and quantized products of up to <see cref="DenseDecodeRows"/>
        /// rows run on them in pieces of that many.</summary>
        private const int DecodeOnceRows = 8, DenseDecodeRows = 32;

        /// <summary>
        /// A program whose products keep their activations in F32 (<see cref="TensorGraphExecutor.FloatProducts"/>, a vision tower
        /// held to its F32 oracle): a q8_0 weight's values as F32 (code * d, ggml's dequantize_row_q8_0) times the F32 rows on
        /// cuBLAS in F32, the arithmetic of a per-op tower that dequantized its weights at load. The weight stays resident in
        /// q8_0; its F32 copy lives for the call. The executor's own products quantize the activations to q8_1 (the int8
        /// tensor-core GEMM, up to 512 rows) or round them to half (the F16 GEMM past that): over the 50 layers of the
        /// Muse-Glimmer tower that left its rows at cosine 0.9975 (worst row 0.94) from the F32 per-op tower's on a 448 x 168
        /// image and 0.9999-0.99999 on 448 x 448 and larger ones; with the F32 copies, cosine 1.0000000 on all nine images
        /// (relative L2 1e-5 to 3e-5), in 0.1-0.35x the per-op tower's time (RTX PRO 4500 Blackwell).
        /// </summary>
        private Tensor FloatQ8Product(IGraphWeight weight, Tensor x)
        {
            var cuda = (CudaAllocator)Allocator;
            long rows = x.Sizes[0], inDim = weight.Ne0, outDim = weight.Ne1;
            if (Kernels == null || weight.Format != GraphFormat.Q8_0 || weight.Ne2 > 1 || inDim % 32 != 0 || inDim > int.MaxValue
                || outDim > int.MaxValue || rows < 1 || rows > int.MaxValue || weight.Bytes != outDim * (inDim / 32) * 34
                || x.Storage is not CudaStorage || x.ElementType != DType.Float32 || !x.IsContiguous() || x.ElementCount() != rows * inDim
                || weight.CacheKey == IntPtr.Zero || CudaGraphCapture.IsCapturing(cuda)
                || !CudaQuantizedOps.TryEnsureResident(cuda, weight.CacheKey, weight.Data, weight.Format, inDim, outDim, weight.Bytes, out _, out _)
                || !CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr wPtr, out int type) || type != GraphFormat.Q8_0)
                return null;
            using var values = new Tensor(Allocator, DType.Float32, outDim, inDim);
            var product = new Tensor(Allocator, DType.Float32, rows, outDim);
            Launch(new[] { x, values }, product, (k, stream) =>
            {
                k.LaunchQ8WeightToF32(wPtr, Ptr(values), outDim * (inDim / 32), stream);
                CudaQuantizedOps.RunF32Gemm(cuda, Ptr(values), Ptr(x), Ptr(product), (int)inDim, (int)outDim, (int)rows);
            });
            return product;
        }

        /// <summary>
        /// A diffusion transformer's step whose products keep their activations in F32 (a program with both
        /// <see cref="GraphProgram.FloatProducts"/> and <see cref="GraphProgram.WideTokenProducts"/>: MiniMax-H3's denoiser on
        /// direct CUDA) takes the products the retired direct MiniMax-H3 DiT took (<see cref="CudaMiniMaxH3Ops.TryLinear"/>): a
        /// block-format weight in bounded F32 bands (at most 64 MiB of it converted at a time) on a pedantic F32 cuBLAS GEMM,
        /// BF16 weights on pedantic F32 too, F32 and F16 ones on the F32 GEMM (TF32 past 16M multiply-adds). The activations and
        /// the result stay F32: no q8_1 or half rounding of the inputs. Null where that route does not take the product.
        /// </summary>
        private Tensor FloatDitProduct(IGraphWeight weight, Tensor x)
        {
            var cuda = (CudaAllocator)Allocator;
            if (weight.Ne2 > 1 || weight.Data == IntPtr.Zero || weight.CacheKey == IntPtr.Zero || CudaGraphCapture.IsCapturing(cuda)
                || x.Storage is not CudaStorage || x.ElementType != DType.Float32 || !x.IsContiguous() || x.DimensionCount != 2)
                return null;
            var result = new Tensor(Allocator, DType.Float32, x.Sizes[0], weight.Ne1);
            // The device copy under the weight's own key (a NetworkWeights block weight's differs from its bytes' address: the
            // Qwen-VL tower's MiniMax-H3 weights), which releasing the weight frees.
            if (CudaMiniMaxH3Ops.TryLinear(result, x, weight.Data, weight.Format, weight.Ne0, weight.Ne1, weight.Bytes, weight.CacheKey))
                return result;
            result.Dispose();
            return null;
        }

        /// <summary>Direct CUDA's element-by-element CPU fallback on this thread (CudaCpuFallback), for the path census.</summary>
        protected override long HostOpFallbacks => CudaCpuFallback.ThreadCalls;

        protected override string HostOpFallbackReason => CudaCpuFallback.ThreadLastOp;

        protected override Tensor QuantizedMatMul(IGraphWeight weight, Tensor x)
        {
            if (_deferredNorms.Count > 0 && DeferredNormProduct(weight, x) is { } normedProduct) return normedProduct;
            ReadNow(x);
            if (DirectProducts) return DirectProduct(weight, x);
            if (FloatProducts && WideTokenProducts && FloatDitProduct(weight, x) is { } ditProduct) return ditProduct;
            if (FloatProducts && FloatQ8Product(weight, x) is { } floatProduct) return floatProduct;
            var cuda = (CudaAllocator)Allocator;
            long rows = x.Sizes[0], inDim = weight.Ne0, outDim = weight.Ne1;
            // A decode-size product chooses its kernel by the weight's resident copy: made resident first, so a weight's first
            // product takes the kernel every later one takes (it had fallen to the uploading product once, which rounds
            // otherwise: a prompt's first logits then differed from the same prompt's in a later batch).
            if (rows <= 32 && !CudaGraphCapture.IsCapturing(cuda) && weight.CacheKey != IntPtr.Zero)
                CudaQuantizedOps.TryEnsureResident(cuda, weight.CacheKey, weight.Data, weight.Format, inDim, outDim, weight.Bytes, out _, out _);
            // BF16 weights (MoE routers, recurrent gates, sparse-attention indexer projections) at decode size, F32 activations,
            // with sums whose order never depends on the row count: a verify window's rows are then a plain decode step's bit
            // for bit, however many sequences share the step. A wide output (a router's 256+ experts) runs on the direct
            // engines' block GEMV (one block an output, every row of the call through it: 4.4 us a 4-row window's router on
            // an RTX 5090), a narrower one on the engines' split-K GEMV over an F32 copy. The multi-row product had gone to cuBLAS with the
            // activations rounded to BF16, so a window's router could pick other experts than the same row alone, and took
            // 113 us a product (Qwen3.8 Flash Next, 4-row windows on an A40); a row each then cost 55K launches for 192
            // tokens. A fixed choice by format, width and rows.
            if (rows >= 1 && rows <= Bf16DecodeRows && inDim % 8 == 0 && inDim <= int.MaxValue && outDim <= int.MaxValue
                && x.Storage is CudaStorage bs && x.ElementType == DType.Float32 && x.IsContiguous() && x.ElementCount() == rows * inDim
                && cuda.Kernels != null && CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr bPtr, out int bType)
                && bType == 30 && weight.Bytes == inDim * outDim * 2)
            {
                var product = new Tensor(Allocator, DType.Float32, rows, outDim);
                ((CudaStorage)product.Storage).EnsureDeviceCurrent();
                bs.EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                IntPtr input = Ptr(x), output = Ptr(product);
                Dsv4Kernels dsv4 = !(_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing(cuda))) ? MoeKernels : null;
                // A narrow output (a gated delta net's alpha and beta, a shared expert's gate): the engines' split-K GEMV over an
                // F32 copy (the BF16 widened exactly), an output's partial sums combined in one order whatever the row count. A
                // row each on the one-row matvec cost 2.6 ms of a 4-row window's 21.3 (691 launches; Qwen3.8 Flash Next, A40),
                // and the warp-per-output form left the device idle (27.3 ms a window against 23.7).
                Tensor narrow = dsv4 != null && outDim < 256 ? NarrowF32(cuda, weight.CacheKey, bPtr, inDim, outDim) : null;
                if (narrow != null)
                {
                    Tensor scratch = GemvScratch(cuda);
                    for (long first = 0; first < rows; first += Dsv4Kernels.GemvMaxRows)
                        dsv4.Gemv(input + (nint)(first * inDim * sizeof(float)), Ptr(narrow), output + (nint)(first * outDim * sizeof(float)),
                            (int)inDim, (int)outDim, (int)Math.Min(Dsv4Kernels.GemvMaxRows, rows - first), cuda.Stream.Handle, Ptr(scratch));
                }
                else if (dsv4 != null && outDim >= 256 && dsv4.HasGemvBf16)
                    for (long first = 0; first < rows; first += Dsv4Kernels.GemvMaxRows)
                        dsv4.GemvBf16(input + (nint)(first * inDim * sizeof(float)), bPtr, output + (nint)(first * outDim * sizeof(float)),
                            (int)inDim, (int)outDim, (int)Math.Min(Dsv4Kernels.GemvMaxRows, rows - first), cuda.Stream.Handle);
                else
                    for (long r = 0; r < rows; r++)
                        cuda.Kernels.LaunchMatvecBf16(bPtr, input + (nint)(r * inDim * sizeof(float)), output + (nint)(r * outDim * sizeof(float)),
                            (int)inDim, (int)outDim, cuda.Stream.Handle);
                ((CudaStorage)product.Storage).MarkDeviceModified();
                return product;
            }
            // A drafter's Q4_K and Q6_K products (IGraphExecutor.Drafting) on the int8 tensor cores, as the direct engines ran
            // theirs: a Qwen3.8 27B DFlash2 draft block's 45 Q4_K products took 5.0 ms a step on the row-invariant decode
            // kernels, the engine's 2.6 (RTX PRO 4000); its four Q6_K matrices (blk.2 / blk.4 ffn_down and attn_v) took 1.63 ms
            // of four requests' 8.0 ms lanes block on the decode kernels in 8-row pieces, the engine's Q6_K product 0.62 (RTX
            // PRO 4500). Only a drafter's weights take them: a target's product stays a decode row's sums, so a verify window
            // answers as plain decode does. A drafter's last bits need not match anything: its proposals are verified. A
            // drafter's weight takes them in any step (IGraphExecutor.MarkDrafterWeight): the trunk's prompt step that writes a
            // block drafter's ring had dequantized each of its weights to F16 for cuBLAS (Qwen3.8-27B DFlash2, a 62-token prompt
            // on an RTX PRO 6000 slice: 3.7 of the ring's 4.2 ms of device time, 1.6 ms now; the direct engine's ring took 1.2).
            if ((Drafting || (_drafterWeights.Count > 0 && _drafterWeights.Contains(weight.CacheKey))) && _branchQuantized == null && rows >= 2 && rows <= CudaGraphKernels.Q4kMmaMaxRows && inDim % 256 == 0 && inDim <= int.MaxValue
                && outDim <= int.MaxValue && weight.Ne2 <= 1 && weight.Bytes % outDim == 0 && x.Storage is CudaStorage ds
                && x.ElementType == DType.Float32 && x.IsContiguous() && x.ElementCount() == rows * inDim && cuda.Kernels != null
                && Kernels is { TakesQ4kMma: true } q4k && CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr qPtr,
                    out int qType) && (qType == 12 || (qType == 14 && q4k.TakesQ6kMma)))
            {
                (Tensor xq, Tensor xd) = SplitQuantizedOnce(cuda, x, ds, inDim, rows);
                var product = new Tensor(Allocator, DType.Float32, rows, outDim);
                ((CudaStorage)product.Storage).EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                if (qType == 12)
                    q4k.LaunchGemmQ4k(qPtr, weight.Bytes / outDim, (int)outDim, (int)inDim, Ptr(xq), Ptr(xd), (int)rows, Ptr(product),
                        cuda.Stream.Handle);
                else
                    q4k.LaunchGemmQ6k(qPtr, weight.Bytes / outDim, (int)outDim, (int)inDim, Ptr(xq), Ptr(xd), (int)rows, Ptr(product),
                        cuda.Stream.Handle);
                ((CudaStorage)product.Storage).MarkDeviceModified();
                return product;
            }
            // The IQ3 formats at decode size (decode steps, verify windows, several sequences' steps) over the step's F32 rows,
            // up to 16 a call on Dsv4Kernels.DenseF32Rows: each row's sum is the one-row call's, bit for bit, and each weight row
            // is read once a call. These had run one row on an F32 matvec and several on the scalar batched F32 kernel, so a
            // verify row was not the decode step's and a verify window cost 2.6-7x a decode step. The IQ2 formats go to the q8_1
            // dense rows below, but these do not: Muse-Glimmer-30B's UD-IQ2_XXS keeps FFN down in IQ3_XXS and attention output
            // in IQ3_S, and with their one-row products over q8_1 rows the direct-CUDA image prompts' top-k log-probabilities
            // moved from llama.cpp's by 0.1432 nat on average against 0.1163 over float activations (bound 0.1370), where the
            // IQ2 formats' q8_1 rows changed no measured figure.
            if (rows >= 1 && rows <= DenseDecodeRows && x.Storage is CudaStorage fs && x.ElementType == DType.Float32 && x.IsContiguous()
                && x.ElementCount() == rows * inDim && inDim <= int.MaxValue && outDim <= int.MaxValue && cuda.Kernels != null
                && CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr fPtr, out int fType)
                && DenseF32Rows(fType, inDim, weight) is { } f32Kernels)
            {
                var product = new Tensor(Allocator, DType.Float32, rows, outDim);
                ((CudaStorage)product.Storage).EnsureDeviceCurrent();
                fs.EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                for (long first = 0; first < rows; first += Dsv4Kernels.DenseMultiMaxRows)
                    f32Kernels.DenseF32Rows(fPtr, Ptr(x) + (nint)(first * inDim * sizeof(float)), Ptr(product) + (nint)(first * outDim * sizeof(float)),
                        fType, (int)outDim, (int)inDim, weight.Bytes / outDim, (int)Math.Min(Dsv4Kernels.DenseMultiMaxRows, rows - first),
                        cuda.Stream.Handle);
                ((CudaStorage)product.Storage).MarkDeviceModified();
                return product;
            }
            // A decode-size product over q8_1 activations the step already quantized (or quantizes now, once).
            if (rows >= 1 && rows <= DenseDecodeRows && x.Storage is CudaStorage xs && x.ElementType == DType.Float32 && x.IsContiguous()
                && x.ElementCount() == rows * inDim && inDim % 32 == 0 && inDim <= int.MaxValue && outDim <= int.MaxValue
                && cuda.Kernels != null && CudaQuantizedOps.TryGetResidentDevicePtr(cuda, weight.CacheKey, out IntPtr wPtr, out int type)
                && (DecodeOnce(type, inDim, Math.Min(rows, DecodeOnceRows), weight) is not null
                    || DenseRows(type, inDim, weight) is not null
                    || (rows <= 16 && CudaQuantizedOps.ResidentMatmulTakesQ81(type, (int)inDim, (int)outDim, (int)rows))))
            {
                Tensor xq = QuantizedOnce(cuda, x, xs, inDim, rows);
                var product = new Tensor(Allocator, DType.Float32, rows, outDim);
                ((CudaStorage)product.Storage).EnsureDeviceCurrent();
                cuda.Context.MakeCurrent();
                // Up to 8 rows of a format the direct engines' decode-once kernels read run on them: a row's sums never depend
                // on how many rows the call holds, so a verify window's rows are a plain decode step's bit for bit (a
                // speculative step answers as the plain greedy stream), and a K-quant window no longer goes through a
                // dequantizing product (3-5x slower on an A40, an RTX 2000 Ada and an RTX PRO 6000 slice). A fixed choice
                // by format and rows, never by timing (the per-type q8_1 kernels round apart in the last bits).
                // Past 8 rows (several sequences' windows in one step) in pieces of 8: still a decode row's sums, and faster than
                // the one multi-row product (4 sequences' 4-row windows of Qwen3.8 Flash Next: 50-58 tok/s served against 40).
                if (DecodeOnce(type, inDim, Math.Min(rows, DecodeOnceRows), weight) is { } dk)
                {
                    long qRow = inDim / 32 * CudaKernels.Q81BlockBytes;
                    for (long first = 0; first < rows; first += DecodeOnceRows)
                        dk.DenseQ81Rows(wPtr, Ptr(xq) + (nint)(first * qRow), Ptr(product) + (nint)(first * outDim * sizeof(float)), type,
                            (int)outDim, (int)inDim, weight.Bytes / outDim, (int)Math.Min(DecodeOnceRows, rows - first), cuda.Stream.Handle);
                    ((CudaStorage)product.Storage).MarkDeviceModified();
                    return product;
                }
                // A format the decode-once kernels do not read but the direct engines' dense row kernels do (the IQ2 formats of
                // Unsloth's dynamic quants: Muse-Glimmer-30B's UD-IQ2_XXS keeps attention Q and gate in IQ2_XXS, FFN gate and up in
                // IQ2_S): every row on Dsv4Kernels.DenseQ81Rows, up to 16 a call. Each row's dot is the one-row kernel's, bit for
                // bit, and each weight row is read once per call. These had run one row on a q8_1 matvec and several on the scalar
                // batched F32 kernel or a block per row, so a verify row was not the decode step's. A prompt chunk past 32 rows
                // keeps the F16 tensor-core GEMM: its rows keep float activations, as the lane's first-position parity with
                // llama.cpp's Metal set needs (the same kernels over a prompt's q8_1 rows put Muse-Glimmer's first positions
                // 0.51-2.47 nats from it, against the test's bound of 0.15).
                if (DenseRows(type, inDim, weight) is { } rowsKernels)
                {
                    long qRow = inDim / 32 * CudaKernels.Q81BlockBytes;
                    for (long first = 0; first < rows; first += Dsv4Kernels.DenseMultiMaxRows)
                        rowsKernels.DenseQ81Rows(wPtr, Ptr(xq) + (nint)(first * qRow), Ptr(product) + (nint)(first * outDim * sizeof(float)),
                            type, (int)outDim, (int)inDim, weight.Bytes / outDim, (int)Math.Min(Dsv4Kernels.DenseMultiMaxRows, rows - first),
                            cuda.Stream.Handle);
                    ((CudaStorage)product.Storage).MarkDeviceModified();
                    return product;
                }
                if (rows <= 16 && CudaQuantizedOps.ResidentMatmulTakesQ81(type, (int)inDim, (int)outDim, (int)rows)
                    && CudaQuantizedOps.TryResidentMatmulQ81(cuda, wPtr, type, Ptr(xq), Ptr(product), (int)inDim, (int)outDim, (int)rows))
                {
                    ((CudaStorage)product.Storage).MarkDeviceModified();
                    return product;
                }
                product.Dispose();
            }
            var result = new Tensor(Allocator, DType.Float32, x.Sizes[0], weight.Ne1);
            if (CudaQuantizedOps.TryAddmmQuantizedToFloat32(result, x, weight.CacheKey, weight.Data, weight.Format,
                    weight.Ne0, weight.Ne1, weight.Bytes))
                return result;
            result.Dispose();
            return HostProduct(weight, x, $"direct CUDA has no product for GGML type {weight.Format} over {rows} rows " +
                $"([{weight.Ne1} x {weight.Ne0}]{(FloatProducts ? ", F32 activations" : "")})");
        }
    }
}
