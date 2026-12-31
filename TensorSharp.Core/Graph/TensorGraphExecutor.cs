// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
// The interpreter passes null result tensors to Ops (the op registry allocates the result), which
// Ops' signatures do not annotate; nullable analysis is off for this file.
#nullable disable
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;

namespace TensorSharp.Graph
{
    /// <summary>
    /// A graph executor for backends whose kernels are tensor operations (the managed CPU, direct
    /// CUDA, MLX): it runs a program node by node on <see cref="Tensor"/>s. ggml's extents
    /// (innermost first) and byte strides become tensor views over the same storage (sizes
    /// outermost first, strides in elements), so cache and state writes land in the leaves' own
    /// tensors. Generic ops go through <see cref="Ops"/> (each backend's op registry); a backend
    /// overrides the kernels it has its own implementation of (quantized products, attention,
    /// the recurrences).
    /// </summary>
    public abstract partial class TensorGraphExecutor : IStreamingGraphExecutor, IGraphPathCensus, IGraphStageHandoff
    {
        /// <inheritdoc cref="IGraphExecutor.Drafting"/>
        public bool Drafting { get; set; }

        /// <inheritdoc cref="IGraphExecutor.StepSequences"/>
        public virtual int StepSequences { get; set; }

        /// <inheritdoc cref="IGraphExecutor.TakesPrefillHyperConnectionNorm"/>
        public virtual bool TakesPrefillHyperConnectionNorm(int rows, int hidden, int streams) => false;

        protected TensorGraphExecutor(IAllocator allocator)
            => Allocator = allocator ?? throw new ArgumentNullException(nameof(allocator));

        public IAllocator Allocator { get; }

        /// <summary>The tensor-parallel group this executor's device belongs to, for <see cref="GraphOp.AllReduce"/>
        /// (null: a program with a reduce is rejected).</summary>
        public IGraphCollective Collective { get; private set; }

        /// <summary>This executor's rank in <see cref="Collective"/>.</summary>
        public int CollectiveRank { get; private set; }

        /// <summary>Make this executor rank <paramref name="rank"/> of <paramref name="collective"/>.</summary>
        public void JoinCollective(IGraphCollective collective, int rank)
        {
            if (collective != null && (rank < 0 || rank >= collective.Degree)) throw new ArgumentOutOfRangeException(nameof(rank));
            Collective = collective;
            CollectiveRank = rank;
        }

        /// <summary>Views are tensor views here (any strides), and a program is cheap to compile, so
        /// decode windows are exact (no padded rows to attend over).</summary>
        /// <summary>Exact decode windows; prompt chunks are written into the cache by row index and attend
        /// over its window, as the per-op paths do (the backends' cache kernels write and read it).</summary>
        public virtual GraphCapabilities Capabilities { get; } = new() { StridedViews = true, DecodeWindowRows = 1, Replays = false, IndexedCacheWrites = true, HostExperts = true };

        /// <summary>The backend's binary kernels take a broadcast (stride-0) operand; otherwise it is
        /// gathered into a contiguous tensor first.</summary>
        protected virtual bool BroadcastsInKernels => true;

        /// <summary>A window of a K/V cache an attention operand is: the cache tensor (sizes [heads, capacity,
        /// head_dim]) and its first row; null where the operand is not a cache window.</summary>
        protected sealed record CacheWindow(Tensor Cache, long Start);

        /// <summary>Write rows <paramref name="first"/> .. + count of <paramref name="dst"/> (along ne1) from
        /// <paramref name="src"/> ([.., count, ne0], F32) with a backend kernel; false to use copies.</summary>
        protected virtual bool TryWriteRows(Tensor dst, Tensor src, int first, int count) => false;

        /// <summary>Write rows (<paramref name="first"/> + i) mod cells of <paramref name="dst"/> (along ne1) from
        /// <paramref name="src"/> ([.., count, ne0], F32): a ring's write that passes its last cell (a sliding-window layer's
        /// ring cache, a block drafter's K/V ring) in one backend kernel; false to copy each run of cells.</summary>
        protected virtual bool TryWriteRingRows(Tensor dst, Tensor src, int first, int count) => false;

        /// <summary>The backend's element-wise kernels read strided views (no contiguous copy first).</summary>
        protected virtual bool KernelsReadStridedViews => false;

        /// <summary>Whether a fused region of <paramref name="kind"/> takes its tensor inputs as they are (views of a packed
        /// projection, say) rather than contiguous copies: <see cref="TryFused"/> then handles (or declines) any layout.</summary>
        protected virtual bool RegionReadsStridedInputs(GraphFusion kind) => KernelsReadStridedViews;

        private Tensor In(Tensor t, RunState run) => KernelsReadStridedViews ? t : Contig(t, run);

        /// <summary>Whether a row block of a packed weight's product of <paramref name="rows"/> rows stays a strided view of the
        /// product (its readers copy it where they need it contiguous): fused regions that read strided inputs then take it
        /// as it is.</summary>
        protected virtual bool ProductRowBlocksAsViews(long rows) => KernelsReadStridedViews;

        private static readonly HashSet<GraphOp> s_ops = new()
        {
            GraphOp.GetRows, GraphOp.ByteLookup, GraphOp.Add, GraphOp.Sub, GraphOp.Mul, GraphOp.Div, GraphOp.Scale, GraphOp.ScaleBias, GraphOp.RmsNorm,
            GraphOp.L2Norm, GraphOp.MulMat, GraphOp.MulMatId, GraphOp.Silu, GraphOp.Sigmoid, GraphOp.Softplus,
            GraphOp.Exp, GraphOp.Neg, GraphOp.Tanh, GraphOp.Relu, GraphOp.SwigluSplit, GraphOp.Swiglu, GraphOp.Reshape,
            GraphOp.View, GraphOp.Permute, GraphOp.Transpose, GraphOp.Cont, GraphOp.Cast, GraphOp.Cpy, GraphOp.SetRows,
            GraphOp.RopeExt, GraphOp.RopeMulti, GraphOp.FlashAttnExt, GraphOp.SoftMaxExt, GraphOp.TopK, GraphOp.SumRows,
            GraphOp.SsmConv, GraphOp.GatedDeltaNet, GraphOp.Concat, GraphOp.KvWindow, GraphOp.Sqr, GraphOp.Sqrt, GraphOp.Clamp,
            GraphOp.LightningIndexer, GraphOp.TopKMask, GraphOp.AllReduce, GraphOp.MoeHostExperts, GraphOp.Conv2d,
            GraphOp.PadReflect1d,
            // Non-decoder networks (TensorGraphExecutor.Network.cs).
            GraphOp.Norm, GraphOp.GeluErf, GraphOp.DepthwiseConv2d,
            // MiniMax-H3-Image's VAE encoder (an edit's references).
            GraphOp.GroupNorm,
            // Qwen-Image-2.1's text conditioner (ggml_gelu's tanh form) and its keys padded to their masks.
            GraphOp.Gelu, GraphOp.Pad,
            // DiffusionGemma's on-device sampling (entropy and the multinomial draw).
            GraphOp.Log, GraphOp.CumSum,
            // Gemma 4's GeGLU feed-forwards (ggml_geglu / ggml_geglu_split: the tanh GELU of the gate times the up rows).
            GraphOp.Geglu, GraphOp.GegluSplit,
            // Nemotron-H's Mamba-2 layers (ggml_ssm_scan).
            GraphOp.SsmScan,
            // GPT-OSS's routed experts: their biases by route (ggml_add_id) and the clamped SwiGLU (ggml_swiglu_oai).
            GraphOp.AddId, GraphOp.SwigluOai,
            // DeepSeek V4/V4.1: hyper-connections, the trained cache rounding, the candidate filter's block maxima, sorts
            // (TensorGraphExecutor.HyperConnections.cs).
            GraphOp.HcComb, GraphOp.HcPre, GraphOp.HcPost, GraphOp.QuantRound, GraphOp.PoolMax1d, GraphOp.Argsort,
            // Sophon-Realtime's speech codec.
            GraphOp.Snake,
        };

        public IGraphPlan Compile(GraphProgram program)
        {
            ArgumentNullException.ThrowIfNull(program);
            return new Plan(this, program);
        }

        /// <summary>Boundary <paramref name="index"/> (1-based; a layer's output) of <paramref name="count"/>
        /// (-1: not known while streaming) was reached with <paramref name="value"/>: a lazy backend may
        /// start running the work so far.</summary>
        protected virtual void AtBoundary(Tensor value, int index, int count) { }

        /// <summary>A boundary the program waits at (<see cref="GraphProgramBuilder.Boundary"/> with wait): a lazy backend runs
        /// the work so far to completion before the next unit is built. By default <see cref="AtBoundary"/>.</summary>
        protected virtual void AtWaitingBoundary(Tensor value, int index) => AtBoundary(value, index, -1);

        /// <summary>Direct CUDA's kernels are queued on its stream and MLX's evaluations run beside the worker: both are waited for
        /// (what an MLX run left unevaluated runs with the next one).</summary>
        public virtual void FinishQueuedWork() => DeviceResidency.Synchronize(Allocator);

        public virtual void SyncToHost(IntPtr data, long bytes) { }

        public virtual void Invalidate(IntPtr data) { }

        /// <inheritdoc cref="IGraphExecutor.KeepForProductsOnly"/>
        public virtual bool KeepForProductsOnly(IntPtr weightKey) => false;

        /// <inheritdoc cref="IGraphExecutor.MarkDrafterWeight"/>
        public virtual bool MarkDrafterWeight(IGraphWeight weight) => false;

        /// <inheritdoc cref="IGraphExecutor.WarmProducts"/>
        public virtual bool WarmProducts(IGraphWeight weight, IReadOnlyList<int> rows) => false;

        /// <inheritdoc cref="IGraphExecutor.PreloadKernels"/>
        public virtual void PreloadKernels(bool experts) { }

        /// <inheritdoc cref="IGraphExecutor.RunWhileNextRecordedStepRuns"/>
        public virtual bool RunWhileNextRecordedStepRuns(Action work) => false;

        /// <inheritdoc cref="IGraphExecutor.AttendsCapacityWindows"/>
        public virtual bool AttendsCapacityWindows(int headDim, int kvFormat) => false;

        /// <inheritdoc cref="IGraphExecutor.TakesKvCacheFormat"/>
        public virtual bool TakesKvCacheFormat(int kvFormat, int keyDim, int valueDim)
            => kvFormat is GraphFormat.F32 or GraphFormat.F16
               || (kvFormat is GraphFormat.Q8_0 or GraphFormat.Q4_0 && Capabilities.QuantizedKvCache);

        // ================================================================ kernels a backend provides

        /// <summary>x [n, Ne0] (contiguous F32) times the quantized weight's rows: [n, Ne1].</summary>
        protected abstract Tensor QuantizedMatMul(IGraphWeight weight, Tensor x);

        /// <summary>While a compiled program runs, or a stream of a program recorded with it: its block-format products keep
        /// their activations in F32 (<see cref="GraphProgram.FloatProducts"/>). An executor whose products would round them
        /// reads it in <see cref="QuantizedMatMul"/>.</summary>
        protected bool FloatProducts { get; private set; }

        /// <summary>While a compiled program runs: its products have thousands of rows (<see cref="GraphProgram.WideTokenProducts"/>,
        /// a diffusion denoiser's step over a whole image), whatever rows its first product has (a timestep's two).</summary>
        protected bool WideTokenProducts { get; private set; }

        /// <summary>The managed product of a weight's host blocks with host rows (x [rows, Ne0] -> [rows, Ne1]),
        /// registered by the assembly that holds the managed kernels. A backend without a kernel for a weight's
        /// format runs it through here, as its per-op path does.</summary>
        public static Action<IGraphWeight, float[], int, float[]> HostQuantizedProduct { get; set; }

        /// <summary>The managed dequantization of a weight's host rows (rows[i] of the weight into F32 row i of the output,
        /// <see cref="IGraphWeight.Ne0"/> values each), registered beside <see cref="HostQuantizedProduct"/>.</summary>
        public static Action<IGraphWeight, long[], float[]> HostQuantizedRows { get; set; }

        /// <summary>
        /// ggml_get_rows over a quantized weight (a block drafter's selector codebooks): rows <paramref name="firstRow"/> +
        /// ids of <paramref name="weight"/>, as F32 [ids, Ne0] (ggml's [Ne0, ids]). Default: dequantized from the weight's
        /// host blocks through <see cref="HostQuantizedRows"/>, the ids read on the host; an executor with a device gather
        /// for the weight's format overrides it.
        /// </summary>
        protected virtual Tensor QuantizedRows(IGraphWeight weight, long firstRow, Value ids, RunState run)
        {
            if (HostQuantizedRows == null || weight.Data == IntPtr.Zero)
                throw new NotSupportedException($"{GetType().Name} has no row gather for weight type {weight.Format}, and no host copy to run it on");
            int[] index = Ints(ids);
            var rows = new long[index.Length];
            for (int i = 0; i < index.Length; i++)
            {
                rows[i] = firstRow + index[i];
                if (index[i] < 0 || rows[i] >= weight.Ne1 * Math.Max(1, weight.Ne2))
                    throw new InvalidOperationException($"get_rows index {index[i]} outside the weight's {weight.Ne1} rows");
            }
            var values = new float[rows.LongLength * weight.Ne0];
            HostQuantizedRows(weight, rows, values);
            var result = new Tensor(Allocator, DType.Float32, rows.Length, weight.Ne0);
            result.SetElementsAsFloat(values);
            return result;
        }

        /// <summary><see cref="HostQuantizedProduct"/> on <paramref name="x"/>'s rows (copied to the host and back), counted in the
        /// path census (<see cref="TakePathCounts"/>) with <paramref name="reason"/>: why the executor's own kernels did not take
        /// it (null: no kernel for the weight's format at these rows).</summary>
        protected Tensor HostProduct(IGraphWeight weight, Tensor x, string reason = null)
        {
            if (HostQuantizedProduct == null || weight.Data == IntPtr.Zero)
                throw new NotSupportedException($"{GetType().Name} has no product for weight type {weight.Format}, and no host copy to run it on");
            int rows = (int)x.Sizes[0];
            NoteHostProduct(weight, rows, reason);
            float[] input = x.GetElementsAsFloat((int)x.ElementCount());
            var output = new float[(long)rows * weight.Ne1];
            HostQuantizedProduct(weight, input, rows, output);
            var result = new Tensor(Allocator, DType.Float32, rows, weight.Ne1);
            result.SetElementsAsFloat(output);
            return result;
        }

        // ================================================================ path census

        private GraphPathCounts _paths;
        private long _opFallbacksTaken;
        private int _opFallbackThread;

        /// <summary>Count a host product of <paramref name="rows"/> rows of <paramref name="weight"/> (<see cref="HostProduct"/>).</summary>
        private void NoteHostProduct(IGraphWeight weight, long rows, string reason)
        {
            ref GraphPathCounts p = ref _paths;
            p.HostProductRowsMin = p.HostProducts == 0 ? rows : Math.Min(p.HostProductRowsMin, rows);
            p.HostProductRowsMax = Math.Max(p.HostProductRowsMax, rows);
            p.HostProducts++;
            p.HostSyncs++;
            p.HostProductBytes += rows * (weight.Ne0 + weight.Ne1) * sizeof(float);
            p.LastFallback = reason ?? $"{GetType().Name}: no kernel for GGML type {weight.Format} products of {rows} rows ([{weight.Ne1} x {weight.Ne0}])";
        }

        /// <summary>Ops the backend has run element by element on the host on this thread so far (direct CUDA's CPU fallback):
        /// the path census counts the ones since its last take on the same thread (the thread the runs run on). 0 where the
        /// backend has none.</summary>
        protected virtual long HostOpFallbacks => 0;

        /// <summary>The op behind this thread's last of <see cref="HostOpFallbacks"/> (null: none).</summary>
        protected virtual string HostOpFallbackReason => null;

        /// <summary>A run starts on this thread: op fallbacks are counted from this thread's count (a run on another thread than
        /// the last take's starts from its own baseline).</summary>
        private void MarkRunThread()
        {
            int thread = Environment.CurrentManagedThreadId;
            if (thread == _opFallbackThread) return;
            _opFallbackThread = thread;
            _opFallbacksTaken = HostOpFallbacks;
        }

        /// <inheritdoc cref="IGraphPathCensus.TakePathCounts"/>
        public GraphPathCounts TakePathCounts()
        {
            long ops = HostOpFallbacks;
            int thread = Environment.CurrentManagedThreadId;
            // A count of another thread's is a baseline, not fallbacks of these runs.
            if (thread == _opFallbackThread && ops > _opFallbacksTaken)
            {
                long more = ops - _opFallbacksTaken;
                _paths.HostOpFallbacks += more;
                _paths.HostSyncs += more;
                _paths.LastFallback = $"{GetType().Name}: op '{HostOpFallbackReason}' has no device kernel for its operands";
            }
            _opFallbackThread = thread;
            _opFallbacksTaken = ops;
            GraphPathCounts taken = _paths;
            _paths = default;
            return taken;
        }

        // ================================================================ stage hand-off

        /// <summary>Managed executors hand rows between host memories (a layer split over simulated host devices) with one copy:
        /// the stage's kept output into a tensor of the next stage's allocator. A backend with devices overrides both.</summary>
        public virtual bool HandsOffTo(IAllocator target)
            => target is TensorSharp.Cpu.CpuAllocator && Allocator is TensorSharp.Cpu.CpuAllocator;

        /// <inheritdoc cref="IGraphStageHandoff.HandOff"/>
        public virtual Tensor HandOff(Tensor rows, IAllocator target, out GraphHandOffPath path)
        {
            path = GraphHandOffPath.None;
            if (rows == null || !HandsOffTo(target) || rows.Storage.Allocator is not TensorSharp.Cpu.CpuAllocator) return null;
            var moved = new Tensor(target, rows.ElementType, rows.Sizes);
            Ops.Copy(moved, rows);
            path = GraphHandOffPath.SameDevice;
            return moved;
        }

        /// <summary>x [n, Ne0] times expert <paramref name="expert"/> of stacked weights: [n, Ne1].</summary>
        protected virtual Tensor ExpertMatMul(IGraphExpertWeights weights, int expert, Tensor x)
            => QuantizedMatMul(weights.Expert(expert), x);

        /// <summary>A weight product an op takes (<see cref="QuantizedMatMul"/>), counted in the path census.</summary>
        private Tensor Product(IGraphWeight weight, Tensor x)
        {
            _paths.Products++;
            return QuantizedMatMul(weight, x);
        }

        /// <summary>A row block's product (<see cref="QuantizedMatMulRows"/>), counted where the executor took it.</summary>
        private Tensor ProductRows(IGraphWeight weight, Tensor x, long firstRow, long outRows)
        {
            Tensor own = QuantizedMatMulRows(weight, x, firstRow, outRows);
            if (own != null) _paths.Products++;
            return own;
        }

        /// <summary>A routed expert's product (<see cref="ExpertMatMul"/>), counted in the path census.</summary>
        private Tensor ExpertProduct(IGraphExpertWeights weights, int expert, Tensor x)
        {
            _paths.Products++;
            return ExpertMatMul(weights, expert, x);
        }

        /// <summary>Drop the device copy an expert streamed in for one step left behind (its experts are not the
        /// layer's tier). Executors that keep device copies of weights release it; the default keeps nothing.</summary>
        protected virtual void ReleaseStreamedExpert(IGraphWeight expert) { }

        /// <summary>Attention of q [heads, nq, d] over k [kvHeads, nkv, d] / v [kvHeads, nkv, dv] with an
        /// additive mask [nq, nkv] (or null); query head h reads KV head h / (heads / kvHeads). The
        /// operands may be strided views (the K/V windows are views of the caches). Returns
        /// [heads, nq, dv].</summary>
        protected virtual Tensor Attention(Tensor q, Tensor k, Tensor v, Tensor mask, float scale)
        {
            var owned = new List<Tensor>();
            try
            {
                q = Contig(F32(q, owned), owned);
                k = Contig(F32(k, owned), owned);
                v = Contig(F32(v, owned), owned);
                int heads = (int)q.Sizes[0], kvHeads = (int)k.Sizes[0], group = heads / kvHeads;
                long nq = q.Sizes[1], nkv = k.Sizes[1], dv = v.Sizes[2];
                Tensor kh = group == 1 ? k : RepeatHeads(k, group, owned);
                Tensor vh = group == 1 ? v : RepeatHeads(v, group, owned);
                using Tensor kt = kh.Transpose(1, 2);
                var scores = new Tensor(Allocator, DType.Float32, heads, nq, nkv);
                owned.Add(scores);
                Ops.AddmmBatch(scores, 0, scores, scale, q, kt);
                if (mask != null)
                    AddAttentionMask(scores, Contig(F32(mask, owned), owned));
                Ops.Softmax(scores, scores);
                var result = new Tensor(Allocator, DType.Float32, heads, nq, dv);
                Ops.AddmmBatch(result, 0, result, 1.0f, scores, vh);
                return result;
            }
            finally
            {
                foreach (Tensor t in owned) t.Dispose();
            }
        }

        /// <summary><see cref="Attention"/>'s additive mask (contiguous, nq x nkv values) on every head's scores
        /// [heads, nq, nkv] (contiguous). Default: one add of the mask expanded over the heads.</summary>
        protected virtual void AddAttentionMask(Tensor scores, Tensor mask)
        {
            using Tensor m3 = mask.View(1, scores.Sizes[1], scores.Sizes[2]);
            using Tensor me = m3.Expand(scores.Sizes);
            Ops.Add(scores, scores, me);
        }

        /// <summary>ggml's flash attention: q [heads, nq, d], k/v [kvHeads, nkv, d] (views), the mask [nq, nkv]
        /// with its pattern; returns ggml's layout [nq, heads, dv]. Default: <see cref="Attention"/>, permuted.
        /// <paramref name="promptChunk"/>: the op says its rows are one sequence's prompt chunk
        /// (<see cref="GraphAttentionRows.PromptChunk"/>), which an executor may attend with arithmetic decode rows do not
        /// share; the default ignores it.</summary>
        /// <summary>While <see cref="FlashAttention"/> runs: the attention op's accumulation request (GraphAttentionPrecision; 0 where
        /// it named none). An executor with a kernel of another precision takes it only where the program asked for that.</summary>
        protected long AttentionPrecisionRequested { get; private set; }

        /// <summary>While a product runs: the program asked to keep its operands in F32 (<see cref="GraphProductPrecision.F32Operands"/>
        /// as its source precision). An executor whose GEMM rounds F32 operands takes a product that does not.</summary>
        protected bool ProductOperandsF32Requested { get; private set; }

        /// <summary>While a product runs: the program asked for its F32 input rounded to the nearest TF32 value where the GEMM
        /// would truncate it (<see cref="GraphProductPrecision.NearestTf32Operands"/>).</summary>
        protected bool ProductOperandsNearestTf32Requested { get; private set; }

        protected virtual Tensor FlashAttention(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale,
            CacheWindow kWindow, CacheWindow vWindow, bool promptChunk)
        {
            // The keys every query masks at the window's end (a padded window's unwritten cells) weigh exactly nothing: whole
            // 256-key blocks of them are left out of the products (a ring's 1,536 cells hold a few hundred written ones early
            // in a conversation). Whole blocks, so a row rounds as it did over the padded window: the softmax's vector tail and
            // the GEMM's depth blocks (CpuSgemm's KC is 256) follow the key count, and a row of a prompt's first chunk, cut to
            // its own keys, had rounded apart from the same row of the whole prompt (an MoE fixture's routing then flipped).
            const int KeyBlock = 256;
            long keep = mask.Keys > 0 ? Math.Min(k.Sizes[1], (mask.Keys + KeyBlock - 1L) / KeyBlock * KeyBlock) : k.Sizes[1];
            if (mask.HasTensor && keep < k.Sizes[1] && mask.Tensor is { DimensionCount: 2 } full && full.Sizes[1] == k.Sizes[1])
            {
                using Tensor kt = k.Narrow(1, 0, keep), vt = v.Narrow(1, 0, keep), mt = full.Narrow(1, 0, keep);
                using Tensor at = Attention(q, kt, vt, mt, scale);
                using Tensor pt = at.Permute(1, 0, 2);
                return Ops.NewContiguous(pt);
            }
            using Tensor a = Attention(q, k, v, mask.Pattern == MaskPattern.None && mask.Floor == 0 ? null : mask.Tensor, scale);
            using Tensor p = a.Permute(1, 0, 2);
            return Ops.NewContiguous(p);
        }

        /// <summary>
        /// ggml's flash attention with per-head sinks (ggml_flash_attn_ext_add_sinks): q [heads, nq, d], k/v [kvHeads, nkv, d]
        /// (views), the mask [nq, nkv], <paramref name="sinks"/> one logit a query head that joins every row's softmax and weighs
        /// no value, so w_c = exp(s_c) / (exp(sink) + sum_k exp(s_k)). Returns ggml's layout [nq, heads, dv]. Default:
        /// <see cref="Attention"/>'s products with the sink as one more column of the scores; an executor with its own
        /// attention kernels takes this path for a drafter's sink layers (the DSpark module's), whose few rows it does not time.
        /// </summary>
        protected virtual Tensor FlashAttentionWithSinks(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale, Tensor sinks)
        {
            var owned = new List<Tensor>();
            try
            {
                q = Contig(F32(q, owned), owned);
                k = Contig(F32(k, owned), owned);
                v = Contig(F32(v, owned), owned);
                int heads = (int)q.Sizes[0], kvHeads = (int)k.Sizes[0], group = heads / kvHeads;
                long nq = q.Sizes[1], nkv = k.Sizes[1], dv = v.Sizes[2];
                Tensor sink = Contig(F32(sinks, owned), owned);
                if (sink.ElementCount() != heads)
                    throw new NotSupportedException($"attention sinks of {sink.ElementCount()} values for {heads} heads");
                if (heads % kvHeads != 0) throw new NotSupportedException($"{heads} query heads over {kvHeads} KV heads");
                // The query heads of a group share their KV head: q [heads, nq, d] is [kvHeads, group * nq, d], so each product is
                // one batch per KV head, with no copies of the keys and values per query head (8 of every cache window a step at
                // GPT-OSS's group of 8).
                using Tensor kt = k.Transpose(1, 2);
                var scores = new Tensor(Allocator, DType.Float32, heads, nq, nkv);
                owned.Add(scores);
                using (Tensor qg = q.View(kvHeads, group * nq, q.Sizes[2]))
                using (Tensor sg = scores.View(kvHeads, group * nq, nkv))
                    Ops.AddmmBatch(sg, 0, sg, scale, qg, kt);
                if (!(mask.Pattern == MaskPattern.None && mask.Floor == 0) && mask.Tensor is { } m)
                    AddAttentionMask(scores, Contig(F32(m, owned), owned));
                // [scores | sink] per row, its softmax, the scores' columns back.
                var joined = new Tensor(Allocator, DType.Float32, heads, nq, nkv + 1);
                owned.Add(joined);
                using (Tensor head = joined.Narrow(2, 0, nkv))
                    Ops.Copy(head, scores);
                using (Tensor s3 = sink.View(heads, 1, 1))
                using (Tensor spread = s3.Expand(heads, nq, 1))
                using (Tensor tail = joined.Narrow(2, nkv, 1))
                    Ops.Copy(tail, spread);
                Ops.Softmax(joined, joined);
                using (Tensor head = joined.Narrow(2, 0, nkv))
                    Ops.Copy(scores, head);
                var result = new Tensor(Allocator, DType.Float32, heads, nq, dv);
                owned.Add(result);
                using (Tensor pg = scores.View(kvHeads, group * nq, nkv))
                using (Tensor rg = result.View(kvHeads, group * nq, dv))
                    Ops.AddmmBatch(rg, 0, rg, 1.0f, pg, v);
                using Tensor p = result.Permute(1, 0, 2);
                return Ops.NewContiguous(p);
            }
            finally
            {
                foreach (Tensor t in owned) t.Dispose();
            }
        }

        private Tensor RepeatHeads(Tensor t, int group, List<Tensor> owned)
        {
            // [h, n, d] -> [h * group, n, d], each head repeated group times (block mapping).
            using Tensor v4 = t.View(t.Sizes[0], 1, t.Sizes[1], t.Sizes[2]);
            using Tensor e = v4.Expand(t.Sizes[0], group, t.Sizes[1], t.Sizes[2]);
            Tensor c = Ops.NewContiguous(e);
            owned.Add(c);
            Tensor r = c.View(t.Sizes[0] * group, t.Sizes[1], t.Sizes[2]);
            owned.Add(r);
            return r;
        }

        /// <summary>
        /// ggml's gated delta rule: q, k [n_s, n_t, Hk, S] and v [n_s, n_t, H, S] (contiguous), g
        /// [n_s, n_t, H, 1 or S], beta [n_s, n_t, H, 1], state [n_s, H, S, S] (row j of a head's state
        /// holds column j of S). Returns ggml's result as one F32 vector: the outputs [n_s, n_t, H, S],
        /// then <paramref name="snapshots"/> state slots [n_s, H, S, S] (slot 0 the newest; a slot older
        /// than the step's tokens is left zero). Default: on the host, as ggml-cpu computes it.
        /// </summary>
        protected virtual Tensor GatedDeltaNet(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots)
            => GatedDeltaNetHost(q, k, v, g, beta, state, snapshots);

        /// <summary><see cref="GatedDeltaNet(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int)"/>; with
        /// <paramref name="rowKernels"/> a backend with a chunked prompt kernel runs the decode rows' kernels instead, so a
        /// window's re-step rounds as its rows did.</summary>
        protected virtual Tensor GatedDeltaNet(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots, bool rowKernels)
            => GatedDeltaNet(q, k, v, g, beta, state, snapshots);

        /// <summary>
        /// A verify window's recurrence (one sequence, <see cref="GraphCapabilities.WindowStateInPlace"/>): the rows' outputs
        /// ([rows, heads, S], the leading part of <see cref="GatedDeltaNet"/>'s result) on the decode rows' kernels, the state
        /// left as it was, and the rows' q, k, v, gates and betas into <paramref name="inputs"/> in planar regions of
        /// <paramref name="inputRows"/> tokens (q and k [rows, keyHeads, S], v [rows, heads, S], the gates [rows, heads, S or
        /// 1], the betas [rows, heads]), from which the commit steps the kept rows on the state.
        /// </summary>
        protected virtual Tensor GatedDeltaNetWindow(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, Tensor inputs,
            int inputRows)
        {
            long[] nq = Ne(q), nv = Ne(v), ng = Ne(g);
            long s = nv[0], heads = nv[1], tokens = nv[2], keyHeads = nq[1], gate = ng[0];
            Tensor result;
            using (Tensor full = GatedDeltaNet(q, k, v, g, beta, state, 1, rowKernels: true))
                result = full.Narrow(0, 0, tokens * heads * s);
            long at = 0;
            foreach ((Tensor part, long rowFloats) in new[] { (q, keyHeads * s), (k, keyHeads * s), (v, heads * s), (g, heads * gate), (beta, heads) })
            {
                using (Tensor flat = inputs.View(inputs.ElementCount()))
                using (Tensor dst = flat.Narrow(0, at, tokens * rowFloats))
                using (Tensor src = part.View(tokens * rowFloats))
                    CopyInto(dst, src);
                at += inputRows * rowFloats;
            }
            return result;
        }

        /// <summary>
        /// ggml_ssm_scan for Mamba-2 (a scalar decay per head): states [ns', n_head, head_dim, d_state] (sequence i starts from
        /// row <paramref name="ids"/>[i]), x [ns, n_t, n_head, head_dim], dt [1, ns, n_t, n_head] (before softplus), A
        /// [n_head, 1], B and C [ns, n_t, n_group, d_state]. Returns ggml's result as one F32 vector: y [ns, n_t, n_head,
        /// head_dim], then <paramref name="keep"/> state slots [ns, n_head, head_dim, d_state] (slot 0 the newest; a slot older
        /// than the tokens is left zero). Default: on the host, as ggml-cpu computes it.
        /// </summary>
        protected virtual Tensor SsmScan(Tensor state, Tensor x, Tensor dt, Tensor a, Tensor b, Tensor c, int[] ids, int keep)
            => SsmScanHost(state, x, dt, a, b, c, ids, keep);

        /// <summary>The host selective scan (ggml-cpu's loop).</summary>
        protected Tensor SsmScanHost(Tensor state, Tensor x, Tensor dt, Tensor a, Tensor b, Tensor c, int[] ids, int keep)
        {
            int ns = (int)x.Sizes[0], nt = (int)x.Sizes[1], nh = (int)x.Sizes[2], hd = (int)x.Sizes[3];
            int ng = (int)b.Sizes[2], dstate = (int)b.Sizes[3];
            float[] sv = state.GetElementsAsFloat((int)state.ElementCount()), xv = x.GetElementsAsFloat((int)x.ElementCount());
            float[] dv = dt.GetElementsAsFloat((int)dt.ElementCount()), av = a.GetElementsAsFloat((int)a.ElementCount());
            float[] bv = b.GetElementsAsFloat((int)b.ElementCount()), cv = c.GetElementsAsFloat((int)c.ElementCount());
            int slots = Math.Max(1, keep);
            long yFloats = (long)ns * nt * nh * hd, perState = (long)nh * hd * dstate, perSlot = perState * ns;
            var outv = new float[yFloats + perSlot * slots];
            var s = new float[perState];
            int headsPerGroup = nh / ng;
            for (int seq = 0; seq < ns; seq++)
            {
                Array.Copy(sv, (long)ids[seq] * perState, s, 0, perState);
                for (int t = 0; t < nt; t++)
                {
                    long row = (long)seq * nt + t;
                    for (int h = 0; h < nh; h++)
                    {
                        float dtSoft = TensorComputePrimitives.Softplus(dv[row * nh + h]);
                        float dA = MathF.Exp(dtSoft * av[h]);
                        int g = h / headsPerGroup;
                        long bc = (row * ng + g) * dstate;
                        for (int i = 0; i < hd; i++)
                        {
                            long xi = (row * nh + h) * hd + i;
                            float xdt = xv[xi] * dtSoft, sum = 0;
                            long si = ((long)h * hd + i) * dstate;
                            for (int k = 0; k < dstate; k++)
                            {
                                float v = s[si + k] * dA + bv[bc + k] * xdt;
                                sum += v * cv[bc + k];
                                s[si + k] = v;
                            }
                            outv[xi] = sum;
                        }
                    }
                    int slot = nt - 1 - t;
                    if (slot < slots)
                        Array.Copy(s, 0, outv, yFloats + slot * perSlot + seq * perState, perState);
                }
            }
            var result = new Tensor(Allocator, DType.Float32, outv.LongLength);
            result.SetElementsAsFloat(outv);
            return result;
        }

        /// <summary>ggml_ssm_conv: x [n_s, channels, width - 1 + n_t] (time innermost), kernel
        /// [channels, width]: [n_s, n_t, channels].</summary>
        protected virtual Tensor SsmConv(Tensor x, Tensor kernel)
        {
            long ns = x.Sizes[0], channels = x.Sizes[1], width = kernel.Sizes[1];
            long nt = x.Sizes[2] - width + 1;
            var acc = new Tensor(Allocator, DType.Float32, ns, channels, nt);
            try
            {
                for (long kk = 0; kk < width; kk++)
                {
                    using Tensor xs = x.Narrow(2, kk, nt);
                    using Tensor w = kernel.Narrow(1, kk, 1);
                    using Tensor w3 = Ops.NewContiguous(w);
                    using Tensor w3v = w3.View(1, channels, 1);
                    using Tensor we = w3v.Expand(ns, channels, nt);
                    if (kk == 0) Ops.Mul(acc, xs, we);
                    else
                    {
                        using Tensor prod = Ops.Mul(null, xs, we);
                        Ops.Add(acc, acc, prod);
                    }
                }
                using Tensor p = acc.Permute(0, 2, 1);
                return Ops.NewContiguous(p);
            }
            finally
            {
                acc.Dispose();
            }
        }

        // ================================================================ the plan

        /// <summary>A node's value: a tensor (sizes outermost first), a quantized weight (or a block of
        /// its rows), and for index tensors their host values.</summary>
        protected readonly struct Value
        {
            public Tensor Tensor { get; init; }
            public IGraphWeight Weight { get; init; }
            public long FirstRow { get; init; }
            public long Rows { get; init; }
            /// <summary>A whole weight reshaped into groups of its rows (<see cref="GraphOp.Reshape"/> of a weight to ggml extents
            /// [inputs, rows a group, groups]): its product is each group's rows times that group's columns
            /// (<see cref="GroupedWeightProduct"/>). Null for a plain weight.</summary>
            public long[] WeightShape { get; init; }
            public int[] Ints { get; init; }
            /// <summary>Host values of an F32/F16 input (a mask's pattern is read from them).</summary>
            public float[] Floats { get; init; }
            /// <summary>Sizes of a host-only input (no tensor until an op reads it).</summary>
            public long[] HostSizes { get; init; }
            /// <summary>A causal mask input given as its pattern (<see cref="GraphCapabilities.StructuralCausalMasks"/>): it is
            /// classified from it, and its values are made only for an op that reads the tensor.</summary>
            public CausalMaskInput CausalMask { get; init; }
            /// <summary>For a cache window (KvWindow): the cache it views and its first row.</summary>
            public CacheWindow Window { get; init; }
            /// <summary>The tensor's memory is laid out unlike ggml's node (a strided view where ggml has a
            /// contiguous result): a view, whose offsets and strides assume ggml's layout, copies it first.</summary>
            public bool Relaid { get; init; }
        }

        /// <summary>What an attention mask is, read from its host values: none (every key visible),
        /// causal aligned to the last key, or anything else (applied as given). Keys before
        /// <see cref="Floor"/> are masked for every query in the first two cases.</summary>
        protected enum MaskPattern { None, Causal, Explicit }

        protected sealed class AttentionMask
        {
            private readonly Func<Tensor> _make;
            private Tensor _tensor;

            public AttentionMask(MaskPattern pattern, int floor, Func<Tensor> make, int keys = -1,
                MaskPattern trimmed = MaskPattern.Explicit, int trimmedFloor = 0)
            {
                Pattern = pattern;
                Floor = floor;
                Keys = keys;
                Trimmed = trimmed;
                TrimmedFloor = trimmedFloor;
                _make = make;
            }

            /// <summary>The most keys a query attends (a sparse attention's budget: the op's hint), 0 when unknown.</summary>
            public int KvMax { get; set; }

            /// <summary>The mask [nq, nkv] as a device tensor (uploaded on first use: a kernel that runs the
            /// pattern never needs it).</summary>
            public Tensor Tensor => _tensor ??= _make?.Invoke();
            public bool HasTensor => _make != null;
            public MaskPattern Pattern { get; }
            public int Floor { get; }

            /// <summary>Keys before the trailing ones every query masks (a padded decode window's unwritten cells), -1 when
            /// unknown.</summary>
            public int Keys { get; }

            /// <summary>The pattern over keys [<see cref="TrimmedFloor"/>, <see cref="Keys"/>) alone (nothing past Keys is
            /// attended), for a kernel that stops at Keys: a padded window's causal mask is Explicit over the whole window
            /// but causal over its written cells.</summary>
            public MaskPattern Trimmed { get; }
            public int TrimmedFloor { get; }

            public static readonly AttentionMask None = new(MaskPattern.None, 0, null);
        }

        /// <summary>F16 host values widened to F32 (exactly) with the vectorized conversion: a prompt chunk's causal mask is
        /// millions of values (1,565 x 3,613 for the second chunk of a 3.6K-token prompt), widened one at a time in 10-20 ms
        /// of the step's emission while the device ran out of queued work.</summary>
        private static unsafe float[] WidenF16(System.Half* src, long count)
        {
            var values = new float[count];
            for (long done = 0; done < count;)
            {
                int n = (int)Math.Min(count - done, int.MaxValue);
                System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(new ReadOnlySpan<System.Half>(src + done, n), values.AsSpan((int)done, n));
                done += n;
            }
            return values;
        }

        /// <summary>Every value of <paramref name="s"/> equals zero (either sign): the bits compared vectorized, a value not
        /// +0 rechecked as a float.</summary>
        private static bool AllZero(ReadOnlySpan<float> s)
        {
            int i = System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(s).IndexOfAnyExcept(0);
            if (i < 0) return true;
            for (; i < s.Length; i++)
                if (s[i] != 0f) return false;
            return true;
        }

        /// <summary>Every value of <paramref name="s"/> is -inf (one bit pattern), compared vectorized.</summary>
        private static bool AllNegativeInfinity(ReadOnlySpan<float> s)
            => System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(s).IndexOfAnyExcept(BitConverter.SingleToInt32Bits(float.NegativeInfinity)) < 0;

        private static AttentionMask Classify(Func<Tensor> mask, float[] host, long rows, long keys)
        {
            if (mask == null) return AttentionMask.None;
            if (host == null || host.LongLength < rows * keys) return new AttentionMask(MaskPattern.Explicit, 0, mask);
            // The leading keys every query masks.
            int floor = 0;
            while (floor < keys)
            {
                bool all = true;
                for (long r = 0; r < rows && all; r++) all = float.IsNegativeInfinity(host[r * keys + floor]);
                if (!all) break;
                floor++;
            }
            // The trailing keys every query masks (a padded window's unwritten cells): the pattern is judged before them.
            long valid = keys;
            while (valid > floor)
            {
                bool all = true;
                for (long r = 0; r < rows && all; r++) all = float.IsNegativeInfinity(host[r * keys + valid - 1]);
                if (!all) break;
                valid--;
            }
            // Row by row, vectorized (a prompt chunk's mask is millions of values): keys [floor, valid) all zero for None;
            // for Causal those up to the last key the row sees (valid - rows + r) zero, the rest -inf.
            bool none = true, causal = true;
            for (long r = 0; r < rows && (none || causal); r++)
            {
                long open = Math.Min(Math.Max(valid - rows + r + 1, floor), valid);
                ReadOnlySpan<float> seen = host.AsSpan((int)(r * keys + floor), (int)(open - floor));
                ReadOnlySpan<float> past = host.AsSpan((int)(r * keys + open), (int)(valid - open));
                bool seenZero = AllZero(seen);
                none = none && seenZero && AllZero(past);
                causal = causal && seenZero && AllNegativeInfinity(past);
            }
            MaskPattern pattern = none ? MaskPattern.None : causal ? MaskPattern.Causal : MaskPattern.Explicit;
            int trimmedFloor = pattern == MaskPattern.Explicit ? 0 : floor;
            // Over fewer keys than the window the pattern holds only for kernels that stop at Keys (Trimmed); for every
            // other reader the mask stays Explicit, as it was.
            if (pattern != MaskPattern.Explicit && valid < keys)
                return new AttentionMask(MaskPattern.Explicit, 0, mask, (int)valid, pattern, trimmedFloor);
            return new AttentionMask(pattern, trimmedFloor, mask, (int)valid, pattern, trimmedFloor);
        }

        /// <summary>A structural mask's classification (<see cref="CausalMaskInput.Classify"/>: the fields
        /// <see cref="Classify"/> finds in its values), the values made by <paramref name="mask"/> only for an op that reads
        /// the tensor.</summary>
        private static AttentionMask Classified(MaskClassification c, Func<Tensor> mask)
            => new(Pattern(c.Pattern), c.Floor, mask, c.Keys, Pattern(c.Trimmed), c.TrimmedFloor);

        private static MaskPattern Pattern(CausalMaskPattern pattern) => pattern switch
        {
            CausalMaskPattern.None => MaskPattern.None,
            CausalMaskPattern.Causal => MaskPattern.Causal,
            _ => MaskPattern.Explicit,
        };

        private static CausalMaskPattern Pattern(MaskPattern pattern) => pattern switch
        {
            MaskPattern.None => CausalMaskPattern.None,
            MaskPattern.Causal => CausalMaskPattern.Causal,
            _ => CausalMaskPattern.Explicit,
        };

        /// <summary>Tests: what <see cref="Classify"/> finds in a mask's host values (row-major [rows, keys]).</summary>
        internal static MaskClassification ClassifyForTests(float[] host, long rows, long keys)
        {
            AttentionMask m = Classify(() => null, host, rows, keys);
            return new MaskClassification(Pattern(m.Pattern), m.Floor, m.Keys, Pattern(m.Trimmed), m.TrimmedFloor);
        }

        /// <summary>Causal mask inputs bound as their pattern (<see cref="GraphCapabilities.StructuralCausalMasks"/>).</summary>
        internal long StructuralMasksBound { get; private set; }

        /// <summary>Of <see cref="StructuralMasksBound"/>, the masks an op read the values of (made on the host and uploaded):
        /// none where every reader is a kernel that runs the pattern.</summary>
        internal long StructuralMasksMaterialized { get; private set; }

        protected sealed class RunState
        {
            public readonly List<Tensor> Owned = new();
            /// <summary>The all-reduces this run has handed its partials to (a ranked run pauses after each, RunRanked).</summary>
            public int AllReduces;
            /// <summary>Full products of a weight with a node's rows, shared by the row blocks a
            /// packed weight is split into.</summary>
            public readonly Dictionary<(IGraphWeight, int), Tensor> Products = new();
            /// <summary>Per-row rotary positions by (positions node, heads): every layer rotates with the same.</summary>
            public readonly Dictionary<(int, int), Tensor> RowPositions = new();
            /// <summary>A mask node's pattern, read once per step (every layer attends under it).</summary>
            public readonly Dictionary<(int, long), AttentionMask> Masks = new();

            // Keep one route plan so a layer can share its permutation without retaining prompt buffers across layers.
            internal ExpertRoutePlan ExpertRoutes;

            internal void ClearExpertRoutes()
            {
                ExpertRoutes?.Dispose();
                ExpertRoutes = null;
            }

            /// <summary>Tensors that live until the step ends (caches several nodes read: uploaded inputs,
            /// rotary positions, masks); <see cref="Owned"/> is the current node's scratch.</summary>
            public readonly List<Tensor> Lasting = new();

            public Tensor Keep(Tensor t) { Owned.Add(t); return t; }

            public Tensor KeepLasting(Tensor t) { Lasting.Add(t); return t; }
        }

        /// <summary>How many times each node of a program is read (ops, outputs, boundaries), from a recorded
        /// program; a session releases a node's tensor when its last reader has run.</summary>
        private sealed class Liveness
        {
            private const int Forever = 1 << 28;
            public readonly int Count;
            public readonly int[] Uses;
            private readonly GraphNode[] _nodes;
            private readonly HashSet<int> _expertProductsBeforeReduce = new();

            /// <summary>Each aliased node's state leaf and byte offset (<see cref="GraphNodeKind.Alias"/>): the session hands
            /// them to the node's op, which may write its result there (<see cref="AliasDestination"/>).</summary>
            public readonly Dictionary<int, (int Leaf, long Offset)> Aliases = new();

            public Liveness(GraphProgram program)
            {
                Count = program.NodeCount;
                Uses = new int[Count];
                _nodes = new GraphNode[Count];
                int n = 0;
                foreach (GraphNode e in program.Entries)
                {
                    switch (e.Kind)
                    {
                        case GraphNodeKind.Leaf:
                            _nodes[n++] = e;
                            break;
                        case GraphNodeKind.Op:
                            _nodes[n++] = e;
                            foreach (int src in e.Srcs) Uses[src]++;
                            break;
                        case GraphNodeKind.Output:
                        case GraphNodeKind.Effect:
                            Uses[e.Node] += Forever;
                            break;
                        case GraphNodeKind.Alias:
                            Uses[e.Node] += Forever;
                            Uses[e.Srcs[1]] += Forever;
                            Aliases[e.Node] = (e.Srcs[0], e.Bytes);
                            break;
                        case GraphNodeKind.Boundary:
                            Uses[e.Node]++;
                            break;
                        case GraphNodeKind.Fused:
                            // A region's inputs live until it closes (the session spends these reads there): its kernel reads
                            // them, and an input whose last op reader ran before the region opened (a QSA layer's cache write
                            // rows) had been released by then.
                            foreach (int src in e.Srcs ?? Array.Empty<int>())
                                if (src >= 0 && src < Count) Uses[src]++;
                            if ((GraphFusion)e.Node == GraphFusion.MoeWeightedReduce && e.Srcs is { Length: > 0 }
                                && e.Srcs[0] >= 0 && e.Srcs[0] < n && _nodes[e.Srcs[0]].Op == GraphOp.MulMatId)
                                _expertProductsBeforeReduce.Add(e.Srcs[0]);
                            break;
                    }
                }
            }

            /// <summary>The template keeps <paramref name="node"/> to the end (an output, effect or alias reads it).</summary>
            public bool Pins(int node) => node < Count && Uses[node] >= Forever;

            /// <summary>The expert projection is read by its weighted reduction and the region's ordinary multiply.</summary>
            public bool ExpertProductFeedsReduce(int node) => Uses[node] == 2 && _expertProductsBeforeReduce.Contains(node);

            /// <summary>The streamed entry is the template's node (so its counts apply).</summary>
            public bool Matches(int node, in GraphNode e)
            {
                if (node >= Count) return false;
                GraphNode t = _nodes[node];
                if (t.Kind != e.Kind || t.Op != e.Op || t.Role != e.Role) return false;
                if ((t.Srcs?.Length ?? 0) != (e.Srcs?.Length ?? 0)) return false;
                for (int i = 0; i < (e.Srcs?.Length ?? 0); i++) if (t.Srcs[i] != e.Srcs[i]) return false;
                return true;
            }
        }

        private readonly System.Runtime.CompilerServices.ConditionalWeakTable<GraphProgram, Liveness> _liveness = new();

        private Liveness LivenessOf(GraphProgram program) => program == null ? null : _liveness.GetValue(program, p => new Liveness(p));

        /// <summary>
        /// The evaluation of one program as its entries arrive (a recorded plan replays its entries; a
        /// stream receives them while the runtime emits). Nodes run in order; a residual Add and an
        /// RMSNorm wait for their consumer, so a norm scaled by a weight runs as one weighted norm and,
        /// where the backend has the kernel, the Add before it joins as well. A waiting node that nothing
        /// consumes never runs.
        /// </summary>
        private sealed class Session
        {
            private const byte None = 0, Pending = 1, Deferred = 2, Done = 3, Lazy = 4;   // Lazy: inside a fused region
            private const byte Skipped = 5;   // a fused region's op its results did not need: it never runs
            private const int Released = int.MinValue / 2;   // a released node's count (later reads never reach 0)

            private readonly TensorGraphExecutor _x;
            private readonly bool[] _dead;
            private readonly Liveness _live;
            private bool _freeing;
            private GraphNode[] _nodes;
            private Value[] _values;
            private byte[] _state;
            private bool[] _fresh;
            private Tensor[] _own;     // the tensor a node's value owns (released after its last reader)
            private int[] _uses;       // readers still to run
            private readonly List<int> _setDuring = new();
            private int _count;
            private readonly Dictionary<int, int> _boundaryPending = new();
            private int _boundaries;
            private readonly List<int> _outputs = new();
            private readonly List<long> _outputFloats = new();
            public readonly RunState Run = new();

            public Session(TensorGraphExecutor executor, bool[] dead = null, Liveness live = null)
            {
                executor.MarkRunThread();
                executor.BeginRun();
                _x = executor;
                _dead = dead;
                _live = live;
                _freeing = live != null;
                // The tables of the executor's previous session (a step allocates none).
                Buffers b = Interlocked.Exchange(ref executor._buffers, null) ?? new Buffers();
                (_nodes, _values, _state, _fresh, _own, _uses) = (b.Nodes, b.Values, b.State, b.Fresh, b.Own, b.Uses);
            }

            private GraphNode _region;   // the open fused region this executor has a kernel for (Kind Fused), else default
            private readonly Stack<int[]> _regionInputs = new();   // every open region's inputs, innermost on top
            private readonly List<int> _regionOps = new();   // the ops the open region deferred, in order
            private readonly List<GraphNode> _regionWrites = new();   // the writes (effects, aliases) the open region deferred, in order
            private int _nested;         // regions opened inside it (part of it: their ends do not close it)
            private bool InRegion => _region.Kind == GraphNodeKind.Fused;

            public void Entry(int node, in GraphNode e)
            {
                switch (e.Kind)
                {
                    case GraphNodeKind.Leaf:
                    case GraphNodeKind.Op:
                    {
                        Add(node, e);
                        if (_freeing)
                        {
                            if (_live.Matches(node, e)) _uses[node] = _live.Uses[node];
                            else _freeing = false;   // the step is not the template's: keep everything to the end
                        }
                        if (_dead != null && _dead[node]) return;
                        GraphNode entry = e;
                        if (e.Kind == GraphNodeKind.Op && InRegion)
                        {
                            _state[node] = Lazy;
                            _regionOps.Add(node);
                            break;
                        }
                        if (e.Kind == GraphNodeKind.Leaf)
                        {
                            if (e.Role == GraphLeafRole.Input) _state[node] = Pending;
                            else Attribute(() => Set(node, _x.BindLeaf(node, entry, null, Run), fresh: false));
                        }
                        else
                        {
                            Attribute(() => Op(node, entry));
                        }
                        break;
                    }
                    case GraphNodeKind.Effect:
                    case GraphNodeKind.Alias:
                    {
                        GraphNode write = e;
                        Pinned(e.Node);
                        if (e.Kind == GraphNodeKind.Alias) Pinned(e.Srcs[1]);
                        // A write inside a region this executor serves is the region's (an effect, or an alias's in-place
                        // result): its kernel makes it, else its ops run it when the region closes, in order with the
                        // region's other writes.
                        if (InRegion) _regionWrites.Add(write);
                        else Attribute(() => Write(write));
                        break;
                    }
                    case GraphNodeKind.Output: Pinned(e.Node); _outputs.Add(e.Node); _outputFloats.Add(e.Bytes); break;
                    case GraphNodeKind.Boundary:
                        if (_state[e.Node] == Done) Boundary(e.Node, e.Bytes != 0);
                        else _boundaryPending[e.Node] = e.Bytes != 0 ? 1 : 0;
                        break;
                    case GraphNodeKind.Fused:
                        Run.ClearExpertRoutes();
                        _regionInputs.Push(e.Srcs ?? Array.Empty<int>());
                        if (InRegion) _nested++;
                        else if (_x.ServesRegion((GraphFusion)e.Node) || _x.RunsConcurrently((GraphFusion)e.Node) || _x.RunsTogether((GraphFusion)e.Node)) _region = e;
                        break;
                    case GraphNodeKind.FusedEnd:
                        if (InRegion && _nested > 0) _nested--;
                        else if (InRegion)
                        {
                            GraphNode region = _region, end = e;
                            _region = default;
                            GraphNode[] writes = _regionWrites.Count == 0 ? Array.Empty<GraphNode>() : _regionWrites.ToArray();
                            _regionWrites.Clear();
                            // A region none of whose results the step reads does not run (its ops are dead too); its writes do.
                            if (_dead == null || !Array.TrueForAll(end.Srcs, r => r >= 0 && r < _dead.Length && _dead[r]))
                                Attribute(() => RunFused(region, end.Srcs, writes));
                            else if (writes.Length > 0)
                                Attribute(() => { foreach (GraphNode w in writes) Write(w); });
                            SkipUnrun();
                        }
                        // The region's reads of its inputs (Liveness counts one each) are spent, run or not.
                        if (_regionInputs.Count > 0)
                            foreach (int src in _regionInputs.Pop())
                                if (src >= 0 && src < _count) Use(src);
                        break;
                }
            }

            /// <summary>
            /// The closed region's ops that did not run (its kernel computed the results, or the results did not need
            /// them) never will: their reads are spent, so their sources are released after their other readers (else a
            /// region's inputs - a prompt chunk's in-projections - stayed alive to the end of the step).
            /// </summary>
            private void SkipUnrun()
            {
                for (int i = _regionOps.Count - 1; i >= 0; i--)
                {
                    int op = _regionOps[i];
                    if (_state[op] != Lazy) continue;
                    _state[op] = Skipped;
                    Consumed(op);
                }
                _regionOps.Clear();
            }

            /// <summary>An effect: its node runs. An alias: the executor places the node's result in the leaf if it can, else
            /// the alias's copy runs.</summary>
            private void Write(in GraphNode w)
            {
                if (w.Kind == GraphNodeKind.Effect)
                {
                    Force(w.Node);
                    return;
                }
                Run.ClearExpertRoutes();
                if (_x.TryAlias(Get(w.Node), Get(w.Srcs[0]), w.Bytes)) _x.AliasesInPlace++;
                else
                {
                    _x.AliasCopies++;
                    Force(w.Srcs[1]);
                }
            }

            /// <summary>The region's results (and the writes inside it, <paramref name="writes"/>) from its kernel, else from its
            /// ops: the writes first, in order, as they ran before regions held writes (an op after a write may read what it
            /// wrote).</summary>
            private void RunFused(in GraphNode region, int[] results, GraphNode[] writes)
            {
                if (_x.RunsTogether((GraphFusion)region.Node))
                {
                    // The region's ops, now: their writes, then their results, the executor launching their kernels together.
                    _x.BeginTogether();
                    try
                    {
                        foreach (GraphNode w in writes) Write(w);
                        foreach (int r in results) Force(r);
                    }
                    finally
                    {
                        _x.EndTogether();
                    }
                    return;
                }
                var inputs = new Tensor[region.Srcs.Length];
                var weights = new IGraphWeight[region.Srcs.Length];
                var hostInts = new int[region.Srcs.Length][];
                var hostFloats = new float[region.Srcs.Length][];
                // A region whose kernel finishes writes left for later to its inputs itself takes them unread.
                bool unread = _x.RegionFinishesDeferredInputs((GraphFusion)region.Node);
                for (int i = 0; i < inputs.Length; i++)
                {
                    Force(region.Srcs[i]);
                    if (_values[region.Srcs[i]].Weight is { } weight)
                    {
                        weights[i] = weight;
                        continue;
                    }
                    hostInts[i] = _values[region.Srcs[i]].Ints;
                    inputs[i] = _x.Device(_values, region.Srcs[i], Run, read: !unread);
                    hostFloats[i] = _values[region.Srcs[i]].Floats;
                    if (!_x.RegionReadsStridedInputs((GraphFusion)region.Node) && !inputs[i].IsContiguous())
                    {
                        if (unread && _x.PendingWrites) _x.BeforeRead(inputs[i]);
                        inputs[i] = _x.Contig(inputs[i], Run);
                    }
                }
                if (_x.RunsConcurrently((GraphFusion)region.Node))
                {
                    // The region's ops, now, beside what the step runs next (the executor waits where their results are read).
                    bool beside = _x.BeginConcurrent(inputs);
                    try
                    {
                        foreach (GraphNode w in writes) Write(w);
                        foreach (int r in results) Force(r);
                    }
                    finally
                    {
                        if (beside)
                        {
                            var made = new Tensor[results.Length];
                            for (int i = 0; i < results.Length; i++) made[i] = _values[results[i]].Tensor;
                            _x.EndConcurrent(made);
                        }
                    }
                    return;
                }
                var outs = new Tensor[results.Length];
                bool fused;
                // The inputs the region's kernel may overwrite: those the step reads nowhere after it.
                bool[] donated = _freeing && _x.TakesDonatedInputs((GraphFusion)region.Node) ? RegionDonations(region, inputs) : null;
                (_x._regionInputInts, _x._regionInputFloats, _x._regionDonated) = (hostInts, hostFloats, donated);
                try { fused = _x.TryServeRegion((GraphFusion)region.Node, inputs, weights, region.Ip, region.Fp, outs); }
                finally { (_x._regionInputInts, _x._regionInputFloats, _x._regionDonated) = (null, null, null); }
                if (fused)
                {
                    for (int i = 0; i < results.Length; i++)
                    {
                        _state[results[i]] = None;
                        Set(results[i], new Value { Tensor = Run.Keep(outs[i]) }, fresh: true);
                    }
                    return;
                }
                foreach (Tensor t in outs) t?.Dispose();
                foreach (GraphNode w in writes) Write(w);
                foreach (int r in results) Force(r);
            }

            public void InputData(int node, IntPtr data, long bytes, object handle)
            {
                if (_state[node] != Pending) return;
                var input = new Dictionary<int, (IntPtr, long, object)> { [node] = (data, bytes, handle) };
                // A host input's value is the session's own (a structural mask's, once made, too).
                Attribute(() => Set(node, _x.BindLeaf(node, _nodes[node], input, Run), fresh: handle is null or CausalMaskInput));
            }

            public long[] OutputFloats => _outputFloats.ToArray();

            /// <summary>Read the outputs into <paramref name="outputs"/>, or keep them as tensors in <paramref name="keep"/>: every
            /// one, or with <paramref name="kept"/> those it names (the rest read as usual).</summary>
            public void Finish(float[][] outputs, Tensor[] keep = null, int[] kept = null)
            {
                _x.FinishWrites();
                for (int o = 0; o < _outputs.Count; o++)
                {
                    Tensor src = _x.Contig(Get(_outputs[o]), Run.Owned);
                    bool keepThis = keep != null && (kept == null || Array.IndexOf(kept, o) >= 0);
                    // An integer output (a top-k's ids) is read as its values: not every backend converts I32 to F32.
                    if (src.ElementType == DType.Int32)
                    {
                        if (keepThis)
                        {
                            keep[o] = src.CopyRef();
                            continue;
                        }
                        int n = (int)Math.Min(outputs[o].LongLength, src.ElementCount());
                        int[] ints = src.GetElementsAsInt(n);
                        for (int i = 0; i < n; i++) outputs[o][i] = ints[i];
                        continue;
                    }
                    Tensor c = _x.F32(src, Run.Owned);
                    if (keepThis)
                    {
                        keep[o] = c.CopyRef();
                        continue;
                    }
                    if (c.ElementCount() == outputs[o].LongLength)
                    {
                        c.CopyToArray(outputs[o]);
                        continue;
                    }
                    int count = (int)Math.Min(outputs[o].LongLength, c.ElementCount());
                    Array.Copy(c.GetElementsAsFloat(count), outputs[o], count);
                }
            }

            public void Dispose()
            {
                // A run that ended early (an exception) still finishes the writes it left for later, while their tensors
                // live; a failure there is the run's own error again, already on its way out.
                try { _x.FinishWrites(); }
                catch (Exception) { }
                for (int i = 0; i < _count; i++) _own[i]?.Dispose();
                foreach (Tensor t in Run.Owned) t.Dispose();
                foreach (Tensor t in Run.Lasting) t.Dispose();
                foreach (Tensor t in Run.Products.Values) t.Dispose();
                Run.ClearExpertRoutes();
                Array.Clear(_nodes, 0, _count);
                Array.Clear(_values, 0, _count);
                Array.Clear(_state, 0, _count);
                Array.Clear(_fresh, 0, _count);
                Array.Clear(_own, 0, _count);
                Array.Clear(_uses, 0, _count);
                _regionOps.Clear();
                _x._buffers = new Buffers { Nodes = _nodes, Values = _values, State = _state, Fresh = _fresh, Own = _own, Uses = _uses };
                _count = 0;
                _x.EndRun();
            }

            /// <summary>Run <paramref name="work"/>: the tensors it made that became a node's value stay owned by
            /// that node; the rest (views, copies, products' blocks) were its scratch and are released now.</summary>
            private void Attribute(Action work)
            {
                int mark = Run.Owned.Count, setMark = _setDuring.Count;
                work();
                for (int i = mark; i < Run.Owned.Count; i++)
                {
                    Tensor t = Run.Owned[i];
                    int owner = -1;
                    for (int j = setMark; j < _setDuring.Count && owner < 0; j++)
                        if (ReferenceEquals(_values[_setDuring[j]].Tensor, t) && _own[_setDuring[j]] == null) owner = _setDuring[j];
                    // A node made and read for the last time within this work (a fused region forcing its sources, the
                    // add-and-norm peephole) was released before it had an owner: its tensor goes now, not at the step's end.
                    if (owner >= 0 && _uses[owner] != Released) _own[owner] = t;
                    else t.Dispose();
                }
                Run.Owned.RemoveRange(mark, Run.Owned.Count - mark);
                _setDuring.RemoveRange(setMark, _setDuring.Count - setMark);
            }

            /// <summary>An output, effect or alias reads <paramref name="node"/> at the end: a template that did not
            /// keep it is another step's, so nothing more is released (and a node it already released fails here,
            /// not as a read of a destroyed tensor).</summary>
            private void Pinned(int node)
            {
                if (!_freeing || _live.Pins(node)) return;
                _freeing = false;
                if (_uses[node] < 0)
                    throw new InvalidOperationException(
                        $"streamed step diverged from its template: node {node} was released before an output read it");
            }

            /// <summary>Node <paramref name="node"/> has been read once more: release it after its last reader.</summary>

            private void Use(int node)
            {
                if (!_freeing || node < 0) return;
                if (--_uses[node] != 0) return;
                _uses[node] = Released;
                Tensor t = _own[node];
                if (t != null)
                {
                    t.Dispose();
                    _own[node] = null;
                }
                foreach (var key in Run.Products.Keys.Where(k => k.Item2 == node).ToList())
                {
                    Run.Products[key].Dispose();
                    Run.Products.Remove(key);
                }
            }

            /// <summary>Every source of <paramref name="node"/> was read.</summary>
            private void Consumed(int node)
            {
                if (_nodes[node].Kind != GraphNodeKind.Op) return;
                foreach (int src in _nodes[node].Srcs) Use(src);
            }

            private void Add(int node, in GraphNode e)
            {
                if (node != _count) throw new InvalidOperationException($"entry {node} arrived out of order (expected {_count})");
                if (_count == _nodes.Length)
                {
                    int size = _nodes.Length * 2;
                    Array.Resize(ref _nodes, size);
                    Array.Resize(ref _values, size);
                    Array.Resize(ref _state, size);
                    Array.Resize(ref _fresh, size);
                    Array.Resize(ref _own, size);
                    Array.Resize(ref _uses, size);
                }
                _nodes[_count++] = e;
            }

            private void Set(int node, Value v, bool fresh)
            {
                _values[node] = v;
                _state[node] = Done;
                _fresh[node] = fresh;
                _setDuring.Add(node);
                Consumed(node);
                if (_boundaryPending.Count > 0 && _boundaryPending.Remove(node, out int wait)) Boundary(node, wait != 0);
            }

            private void Boundary(int node, bool wait)
            {
                if (_values[node].Tensor is { } value)
                {
                    if (wait) _x.AtWaitingBoundary(value, ++_boundaries);
                    else _x.AtBoundary(value, ++_boundaries, -1);
                }
                Use(node);
            }

            private Tensor Get(int node)
            {
                Force(node);
                return _x.Device(_values, node, Run);
            }

            private void Force(int node)
            {
                if (_state[node] == Lazy)
                {
                    // A fused region's op or a copy something reads or forces: run it now (its sources first).
                    _state[node] = None;
                    Op(node, _nodes[node], forced: true);
                }
                switch (_state[node])
                {
                    case Done: return;
                    case Pending: throw new InvalidOperationException($"input node {node} was not given a value");
                    case None: throw new InvalidOperationException($"node {node} was not evaluated");
                    case Skipped: throw new InvalidOperationException($"node {node} is inside a fused region its kernel served: only the region's results are read after it");
                }
                GraphNode n = _nodes[node];
                Tensor result = n.Op == GraphOp.Add
                    ? _x.Binary(Get(n.Srcs[0]), Get(n.Srcs[1]), Run, (r, a, b) => Ops.Add(r, a, b), GraphOp.Add)
                    : _x.RowNorm(Get(n.Srcs[0]), Eps(n), Run);
                Set(node, new Value { Tensor = Run.Keep(result) }, fresh: true);
            }

            private static float Eps(in GraphNode norm) => norm.Fp != null && norm.Fp.Length > 0 ? norm.Fp[0] : 1e-6f;

            private bool Waiting(int node) => _state[node] == Deferred || (_state[node] == Done && _fresh[node]);

            private void Op(int node, in GraphNode n, bool forced = false)
            {
                switch (n.Op)
                {
                    // A copy runs when an effect, an alias (whose executor may place the result instead) or a
                    // reader asks for it, as ggml schedules it: an alias's fallback never runs ahead of the alias.
                    case GraphOp.Cpy when !forced:
                        _state[node] = Lazy;
                        return;
                    case GraphOp.Add when Waiting(n.Srcs[0]) && Waiting(n.Srcs[1]):
                    case GraphOp.RmsNorm when Waiting(n.Srcs[0]):
                        _state[node] = Deferred;
                        return;
                    // A scaled norm (ggml's l2_norm as the runtime writes it) is a norm weighted by a constant.
                    case GraphOp.Scale when _state[n.Srcs[0]] == Deferred && _nodes[n.Srcs[0]].Op == GraphOp.RmsNorm
                        && (n.Fp == null || n.Fp.Length < 2 || n.Fp[1] == 0f):
                    {
                        GraphNode norm = _nodes[n.Srcs[0]];
                        Tensor x = Get(norm.Srcs[0]);
                        Value scaled = _x.WeightedNorm(x, Eps(norm), _x.Constant(x.Sizes[^1], n.Fp?[0] ?? 1f), Run);
                        Consumed(n.Srcs[0]);
                        Set(node, scaled, fresh: true);
                        return;
                    }
                    case GraphOp.Mul when _state[n.Srcs[0]] == Deferred && _nodes[n.Srcs[0]].Op == GraphOp.RmsNorm && IsWeightVector(n.Srcs[1]):
                    {
                        GraphNode norm = _nodes[n.Srcs[0]];
                        Tensor weight = _values[n.Srcs[1]].Tensor;
                        int sum = norm.Srcs[0];
                        if (_state[sum] == Deferred && _nodes[sum].Op == GraphOp.Add)
                        {
                            GraphNode add = _nodes[sum];
                            Tensor a = Get(add.Srcs[0]), b = Get(add.Srcs[1]);
                            // The operands' rows as ggml counts them: a decode row's stream can be [hidden] where the block's
                            // output beside it is [1, hidden], the same row. Compared by their tensor sizes, plain decoding's
                            // residual adds and norms ran unfused (an add, then the row norm's other reduction) where a verify
                            // window's rows took the fused kernel, so the window's rows rounded apart from the decode rows.
                            using Tensor bAsA = !a.Sizes.SequenceEqual(b.Sizes) && Ne(a).AsSpan().SequenceEqual(Ne(b)) && b.IsContiguous()
                                ? b.View(a.Sizes) : null;
                            if ((bAsA != null || a.Sizes.SequenceEqual(b.Sizes))
                                && _x.TryAddWeightedNorm(a, bAsA ?? b, weight, Eps(norm), out Tensor total, out Tensor normed))
                            {
                                Set(sum, new Value { Tensor = Run.Keep(total) }, fresh: true);
                                Consumed(n.Srcs[0]);
                                Set(node, new Value { Tensor = Run.Keep(normed) }, fresh: true);
                                return;
                            }
                        }
                        // A residual add's norm that could not fuse - a reader took the sum first (a drafter's tap on the
                        // stream, as its prompt step follows the trunk) - runs the fused kernel's reduction where the executor
                        // has it: the norm's bits must not depend on what else reads the stream. The row norm had summed the
                        // squares in another order, so a drafter loaded beside the trunk changed the trunk's own state.
                        if (_nodes[sum].Op == GraphOp.Add && _x.TryResidualNorm(Get(sum), weight, Eps(norm), out Tensor residualNormed))
                        {
                            Consumed(n.Srcs[0]);
                            Set(node, new Value { Tensor = Run.Keep(residualNormed) }, fresh: true);
                            return;
                        }
                        Value weighted = _x.WeightedNorm(Get(sum), Eps(norm), weight, Run);
                        Consumed(n.Srcs[0]);
                        Set(node, weighted, fresh: true);
                        return;
                    }
                }
                foreach (int src in n.Srcs) Force(src);
                // An aliased op may write its result into the alias's leaf (bound before it, on the template's nodes).
                (int Leaf, long Offset) target = default;
                bool aliased = _freeing && _x.TakesAliasDestinations && !_x.AliasDestinationsDisabledForTests
                    && _live.Aliases.TryGetValue(node, out target)
                    && target.Leaf < node && _state[target.Leaf] == Done && _values[target.Leaf].Tensor != null;
                if (aliased || n.Op is GraphOp.Cpy or GraphOp.SetRows) Run.ClearExpertRoutes();
                if (aliased) _x._aliasTarget = (Get(target.Leaf), target.Offset);
                // An add's first operand may take the result in place where the step reads it nowhere else (a product's
                // output and its bias row).
                bool donates = !aliased && n.Op == GraphOp.Add && n.Srcs.Length == 2 && n.Srcs[0] != n.Srcs[1] && Donatable(n.Srcs[0], 1);
                _x._donatesFirst = donates;
                Value v;
                bool mayReduceSorted = !aliased && _freeing && n.Op == GraphOp.MulMatId && _live.ExpertProductFeedsReduce(node);
                try { v = _x.Eval(n, _values, Run, mayReduceSorted); }
                finally
                {
                    if (aliased) _x._aliasTarget = default;
                    _x._donatesFirst = false;
                }
                bool fresh = n.Op switch
                {
                    GraphOp.View or GraphOp.Reshape or GraphOp.Permute or GraphOp.Transpose or GraphOp.KvWindow => _fresh[n.Srcs[0]],
                    GraphOp.Cpy or GraphOp.SetRows => false,
                    _ => true,
                };
                Set(node, v, fresh);
            }

            /// <summary>
            /// Whether the reader about to run may overwrite <paramref name="node"/>'s value in place: the step reads it nowhere
            /// else (<paramref name="reads"/> are this reader's reads of it, all the template's liveness has left), it is an op's
            /// value (not a leaf, an input or a weight) that its node owns, nothing pins it to the end, and no other tensor shares
            /// its storage (a view of it, a product cache's block). It is the tensor the session would release right after this
            /// reader.
            /// </summary>
            private bool Donatable(int node, int reads)
            {
                if (!_freeing || node < 0 || node >= _count || _nodes[node].Kind != GraphNodeKind.Op || _live.Pins(node)) return false;
                if (_uses[node] != reads) return false;
                Tensor t = _values[node].Tensor;
                return t != null && _values[node].Weight == null && ReferenceEquals(_own[node], t) && t.IsOwnerExclusive();
            }

            /// <summary>The inputs of <paramref name="region"/> (served by its kernel) that it may overwrite in place: each read by
            /// the region alone (its one input slot and its deferred ops, none of which ran) and otherwise <see cref="Donatable"/>.</summary>
            private bool[] RegionDonations(in GraphNode region, Tensor[] inputs)
            {
                bool[] donated = null;
                for (int i = 0; i < inputs.Length; i++)
                {
                    int src = region.Srcs[i];
                    if (src < 0 || inputs[i] == null || !ReferenceEquals(inputs[i], _values[src].Tensor)) continue;
                    int slots = 0, reads = 0;
                    foreach (int s in region.Srcs) if (s == src) slots++;
                    if (slots != 1) continue;
                    foreach (int op in _regionOps)
                    {
                        if (_state[op] != Lazy) continue;
                        foreach (int s in _nodes[op].Srcs) if (s == src) reads++;
                    }
                    if (!Donatable(src, slots + reads)) continue;
                    (donated ??= new bool[inputs.Length])[i] = true;
                    _x.RegionInputsDonated++;
                }
                return donated;
            }

            private bool IsWeightVector(int node)
            {
                GraphNode w = _nodes[node];
                return w.Kind == GraphNodeKind.Leaf && w.Role == GraphLeafRole.Weight && _values[node].Tensor != null
                    && w.Ne.Skip(1).All(e => e == 1);
            }
        }

        /// <summary>A session's node tables, kept between steps.</summary>
        private sealed class Buffers
        {
            public GraphNode[] Nodes = new GraphNode[4096];
            public Value[] Values = new Value[4096];
            public byte[] State = new byte[4096];
            public bool[] Fresh = new bool[4096];
            public Tensor[] Own = new Tensor[4096];
            public int[] Uses = new int[4096];
        }

        private Buffers _buffers;

        /// <summary>A compiled program: validated once, and run by replaying its entries into a session
        /// (nodes nothing reaches are skipped).</summary>
        private sealed class Plan : IGraphPlan, IGraphTensorOutputs, IGraphPlanCensus
        {
            public bool KeepTensors { get; set; }
            public int[] DeviceOutputs { get; set; }
            private Tensor[] _kept;

            public Tensor TakeOutput(int index)
            {
                Tensor t = _kept?[index] ?? throw new InvalidOperationException($"output {index} was not kept");
                _kept[index] = null;
                return t;
            }

            /// <summary>The array a run keeps its outputs in (<see cref="KeepTensors"/>, <see cref="DeviceOutputs"/>), or null;
            /// an output the last run kept that nobody took is released first. A run that keeps only some reuses the array.</summary>
            private Tensor[] KeepArray()
            {
                if (_kept != null)
                    for (int i = 0; i < _kept.Length; i++)
                    {
                        _kept[i]?.Dispose();
                        _kept[i] = null;
                    }
                if (!KeepTensors && DeviceOutputs == null) return _kept = null;
                return KeepTensors || _kept == null ? _kept = new Tensor[Outputs.Length] : _kept;
            }

            private readonly TensorGraphExecutor _x;
            private readonly GraphProgram _program;
            private readonly bool[] _dead;

            public Plan(TensorGraphExecutor executor, GraphProgram program)
            {
                _x = executor;
                _program = program;
                var nodes = new GraphNode[program.NodeCount];
                var roots = new List<int>();
                // Fused regions (inputs, results): a region runs as one kernel reading every input it names, also one only
                // its unneeded ops read (a hyper-connection read's injection weights where the step drops the injection).
                var regions = new List<(int[] Inputs, int[] Results)>();
                var open = new Stack<int[]>();
                int n = 0;
                foreach (GraphNode e in program.Entries)
                {
                    switch (e.Kind)
                    {
                        case GraphNodeKind.Leaf:
                        case GraphNodeKind.Op:
                            // Every rank runs every all-reduce: a rank whose copy of the sum nothing reads (the last layer's
                            // on a rank that runs no head) still hands its partial to the others.
                            if (e.Kind == GraphNodeKind.Op && e.Op == GraphOp.AllReduce) roots.Add(n);
                            nodes[n++] = e;
                            break;
                        case GraphNodeKind.Output:
                        case GraphNodeKind.Effect: roots.Add(e.Node); break;
                        case GraphNodeKind.Alias: roots.Add(e.Srcs[1]); break;
                        case GraphNodeKind.Fused: open.Push(e.Srcs ?? Array.Empty<int>()); break;
                        case GraphNodeKind.FusedEnd: if (open.Count > 0) regions.Add((open.Pop(), e.Srcs ?? Array.Empty<int>())); break;
                    }
                }
                var live = new bool[n];
                var stack = new Stack<int>(roots);
                bool grew = true;
                while (grew)
                {
                    while (stack.Count > 0)
                    {
                        int i = stack.Pop();
                        if (live[i]) continue;
                        live[i] = true;
                        if (nodes[i].Kind == GraphNodeKind.Op)
                            foreach (int s in nodes[i].Srcs) stack.Push(s);
                    }
                    grew = false;
                    foreach ((int[] inputs, int[] results) in regions)
                    {
                        if (!Array.Exists(results, r => r >= 0 && r < n && live[r])) continue;
                        foreach (int input in inputs)
                            if (input >= 0 && input < n && !live[input]) { stack.Push(input); grew = true; }
                    }
                }
                _dead = new bool[n];
                long ops = 0, kernels = 0;
                for (int i = 0; i < n; i++)
                {
                    _dead[i] = !live[i];
                    if (!live[i]) continue;
                    GraphNode node = nodes[i];
                    if (node.Kind == GraphNodeKind.Op)
                    {
                        ops++;
                        if (node.Op is not (GraphOp.Reshape or GraphOp.View or GraphOp.Permute or GraphOp.Transpose)) kernels++;
                    }
                    if (node.Kind == GraphNodeKind.Op && !s_ops.Contains(node.Op))
                        throw new NotSupportedException($"{executor.GetType().Name} has no kernel for {node.Op}");
                    if (node.Kind == GraphNodeKind.Leaf && node.Role != GraphLeafRole.Input && node.Handle is not (Tensor or IGraphWeight))
                        throw new NotSupportedException($"{executor.GetType().Name}: leaf {i} ({node.Role}) carries no tensor or weight");
                }
                Outputs = program.OutputFloats.Select(f => new float[f]).ToArray();
                Census = new GraphPlanCensus(ops, kernels, 0, 0, 0, 0);
            }

            public float[][] Outputs { get; }

            /// <summary>The ops a run evaluates (those no output, effect or alias reaches are skipped); every leaf is a tensor
            /// where the ops run, so no run copies one.</summary>
            public GraphPlanCensus? Census { get; }

            public string LastError { get; private set; }

            public bool IsLeafResident(int node) => true;

            public bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes)
                => Run(inputs, data, bytes, default);

            public bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes, ReadOnlySpan<object> handles)
            {
                var bound = new Dictionary<int, (IntPtr Data, long Bytes, object Handle)>(inputs.Length);
                for (int i = 0; i < inputs.Length; i++)
                    bound[inputs[i]] = (data[i], bytes[i], handles.Length > i ? handles[i] : null);
                return _x.OnBackendThread(() =>
                {
                    var session = new Session(_x, _dead, _x.LivenessOf(_program));
                    bool floatProducts = _x.FloatProducts, wideTokenProducts = _x.WideTokenProducts;
                    _x.FloatProducts = _program.FloatProducts;
                    _x.WideTokenProducts = _program.WideTokenProducts;
                    try
                    {
                        int node = 0;
                        foreach (GraphNode e in _program.Entries)
                        {
                            if (e.Kind is GraphNodeKind.Leaf or GraphNodeKind.Op)
                            {
                                int index = node++;
                                session.Entry(index, e);
                                if (e.Kind == GraphNodeKind.Leaf && e.Role == GraphLeafRole.Input && bound.TryGetValue(index, out var input))
                                    session.InputData(index, input.Data, input.Bytes, input.Handle);
                            }
                            else
                            {
                                session.Entry(-1, e);
                            }
                        }
                        session.Finish(Outputs, KeepArray(), KeepTensors ? null : DeviceOutputs);
                        return true;
                    }
                    catch (Exception ex) when (ex is NotSupportedException or ArgumentException or InvalidOperationException)
                    {
                        LastError = ex.ToString();
                        return false;
                    }
                    finally
                    {
                        _x.FloatProducts = floatProducts;
                        _x.WideTokenProducts = wideTokenProducts;
                        session.Dispose();
                    }
                });
            }

            /// <summary>The run of <see cref="Run(ReadOnlySpan{int}, ReadOnlySpan{IntPtr}, ReadOnlySpan{long}, ReadOnlySpan{object})"/>
            /// in segments: it pauses (yields) after each all-reduce it hands its partial to, for the other ranks of its
            /// collective to reach theirs (<see cref="RunRanked"/>).</summary>
            internal IEnumerable<bool> Segments(GraphRunInputs inputs)
            {
                var bound = new Dictionary<int, (IntPtr Data, long Bytes, object Handle)>(inputs.Nodes?.Length ?? 0);
                for (int i = 0; i < (inputs.Nodes?.Length ?? 0); i++)
                    bound[inputs.Nodes[i]] = (inputs.Data[i], inputs.Bytes[i], inputs.Handles != null && inputs.Handles.Length > i ? inputs.Handles[i] : null);
                var session = new Session(_x, _dead, _x.LivenessOf(_program));
                bool floatProducts = _x.FloatProducts, wideTokenProducts = _x.WideTokenProducts;
                _x.FloatProducts = _program.FloatProducts;
                _x.WideTokenProducts = _program.WideTokenProducts;
                try
                {
                    int node = 0, reduced = 0;
                    foreach (GraphNode e in _program.Entries)
                    {
                        if (e.Kind is GraphNodeKind.Leaf or GraphNodeKind.Op)
                        {
                            int index = node++;
                            session.Entry(index, e);
                            if (e.Kind == GraphNodeKind.Leaf && e.Role == GraphLeafRole.Input && bound.TryGetValue(index, out var input))
                                session.InputData(index, input.Data, input.Bytes, input.Handle);
                        }
                        else
                        {
                            session.Entry(-1, e);
                        }
                        // An op a fused region deferred runs when the region closes: the pause follows the all-reduce's run.
                        while (reduced < session.Run.AllReduces)
                        {
                            reduced++;
                            yield return true;
                        }
                    }
                    session.Finish(Outputs, KeepArray(), KeepTensors ? null : DeviceOutputs);
                }
                finally
                {
                    _x.FloatProducts = floatProducts;
                    _x.WideTokenProducts = wideTokenProducts;
                    session.Dispose();
                }
            }

            public void Dispose() { }
        }

        /// <summary>
        /// One tensor-parallel step's compiled plans, plan r compiled by rank r's executor (each executor joined to the ranks'
        /// collective, <see cref="JoinCollective"/>), run in lockstep: rank by rank, each plan's ops up to the next all-reduce
        /// it hands its partial to, so the last rank's arrival sums every partial before any rank reads the sum; then the next
        /// segment. A collective that orders the sum on the devices (direct CUDA's peer reduction) never waits for them, so the
        /// ranks' devices run each segment together while the host enqueues the next. False with <paramref name="error"/> when
        /// a rank failed or the ranks disagree on their all-reduces.
        /// </summary>
        public static bool RunRanked(IGraphPlan[] plans, GraphRunInputs[] inputs, out string error)
        {
            ArgumentNullException.ThrowIfNull(plans);
            ArgumentNullException.ThrowIfNull(inputs);
            if (plans.Length != inputs.Length) throw new ArgumentException("one input set a plan", nameof(inputs));
            var runs = new IEnumerator<bool>[plans.Length];
            try
            {
                for (int r = 0; r < plans.Length; r++)
                    runs[r] = (plans[r] as Plan ?? throw new ArgumentException($"plan {r} is not a tensor executor's", nameof(plans)))
                        .Segments(inputs[r]).GetEnumerator();
                int segment = 0;
                while (true)
                {
                    int paused = 0;
                    for (int r = 0; r < runs.Length; r++)
                        if (runs[r].MoveNext()) paused++;
                    if (paused == 0) break;
                    if (paused != runs.Length)
                    {
                        error = $"the ranks' plans disagree on their all-reduces: {paused} of {runs.Length} reached all-reduce {segment}";
                        return false;
                    }
                    segment++;
                }
                error = null;
                return true;
            }
            catch (Exception ex) when (ex is NotSupportedException or ArgumentException or InvalidOperationException)
            {
                error = ex.ToString();
                return false;
            }
            finally
            {
                foreach (IEnumerator<bool> run in runs) run?.Dispose();
            }
        }

        /// <summary>A program run as the runtime emits it (<see cref="IGraphStream"/>).</summary>
        private sealed class Stream : IGraphStream, IGraphTensorOutputs
        {
            public bool KeepTensors { get; set; }
            public int[] DeviceOutputs { get; set; }
            private Tensor[] _kept;

            public Tensor TakeOutput(int index)
            {
                Tensor t = _kept?[index] ?? throw new InvalidOperationException($"output {index} was not kept");
                _kept[index] = null;
                return t;
            }

            private readonly TensorGraphExecutor _x;
            private readonly Session _session;
            private readonly bool _floatProducts;

            public Stream(TensorGraphExecutor executor, GraphProgram template)
            {
                _x = executor;
                _session = new Session(executor, null, executor.LivenessOf(template));
                // A stream runs a kind of step recorded before (its template): its products keep their activations in F32
                // where the recorded program's did. Without it an F32 reference's second prompt chunk of a size took the
                // managed kernels' quantized-activation products.
                _floatProducts = template?.FloatProducts ?? false;
            }

            public void Entry(int node, in GraphNode entry) => _session.Entry(node, entry);

            public void InputData(int node, IntPtr data, long bytes, object handle) => _session.InputData(node, data, bytes, handle);

            public bool Execute(Func<bool> body) => _x.OnBackendThread(() =>
            {
                bool before = _x.FloatProducts;
                _x.FloatProducts = _floatProducts;
                try { return body(); }
                finally { _x.FloatProducts = before; }
            });

            public float[][] Outputs { get; private set; }

            public string LastError { get; private set; }

            public bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes)
            {
                // Every input arrived with its leaf; the outputs are read where the ops ran.
                return _x.OnBackendThread(() =>
                {
                    try
                    {
                        long[] floats = _session.OutputFloats;
                        if (KeepTensors)
                        {
                            Outputs = floats.Select(_ => Array.Empty<float>()).ToArray();
                            _kept = new Tensor[floats.Length];
                            _session.Finish(null, _kept);
                            return true;
                        }
                        // Outputs kept on the device get no host array (nothing reads one).
                        int[] device = DeviceOutputs;
                        Outputs = floats.Select((f, o) => device != null && Array.IndexOf(device, o) >= 0 ? Array.Empty<float>() : new float[f]).ToArray();
                        _kept = device != null ? new Tensor[floats.Length] : null;
                        _session.Finish(Outputs, _kept, device);
                        return true;
                    }
                    catch (Exception ex) when (ex is NotSupportedException or ArgumentException or InvalidOperationException)
                    {
                        LastError = ex.ToString();
                        return false;
                    }
                });
            }

            public bool IsLeafResident(int node) => true;

            public void Dispose() => _x.OnBackendThread(() => { _session.Dispose(); return true; });
        }

        public IGraphStream OpenStream(GraphProgram template = null) => new Stream(this, template);

        /// <summary>Run a whole plan where the backend's ops run (one hop, not one per op).</summary>
        protected virtual bool OnBackendThread(Func<bool> run) => run();

        /// <summary>sum = a + b and rms_norm(sum) * weight in one kernel (same shapes; the weight a vector
        /// over the rows), both fresh tensors; false where the backend has no such kernel.</summary>
        /// <summary>Make <paramref name="leaf"/>'s bytes at <paramref name="offsetBytes"/> hold <paramref name="result"/>
        /// without the alias's copy (the executor shares the result's memory); false runs the copy.</summary>
        protected virtual bool TryAlias(Tensor result, Tensor leaf, long offsetBytes) => false;

        /// <summary>Notify the backend before a graph op may write into an existing tensor's storage.</summary>
        protected virtual void BeforeTensorWrite(Tensor destination) { }

        private (Tensor Leaf, long Offset) _aliasTarget;

        /// <summary>Aliases whose op wrote its result in place, and those whose copy ran (tests).</summary>
        internal long AliasesInPlace { get; private set; }
        internal long AliasCopies { get; private set; }

        // Donated operands: while an op or a region runs, the inputs it may overwrite in place. A session donates an input when
        // the step has no other reader of it left (the template's liveness counts its reads: this op's, or this region's and its
        // deferred ops'), it is an op's value the node owns, no output pins it and no other tensor shares its storage - the
        // tensor the session would release right after this reader. The op's result may then hold that storage (by a reference
        // of its own: the session's release of the input leaves it to the result). The arithmetic is the same either way.
        private bool _donatesFirst;
        private bool[] _regionDonated;

        /// <summary>While <see cref="TryFused"/> serves a region <see cref="TakesDonatedInputs"/> names: whether it may overwrite its
        /// input <paramref name="input"/> in place (and hand that storage on as a result, by a reference of its own).</summary>
        protected bool RegionInputDonated(int input) => _regionDonated is { } d && (uint)input < (uint)d.Length && d[input];

        /// <summary>The regions whose kernels can work in place on their inputs (<see cref="RegionInputDonated"/>); a session
        /// works out donations for these only.</summary>
        protected virtual bool TakesDonatedInputs(GraphFusion kind) => false;

        /// <summary>a += row, the row repeated over a's rows, in place: a contiguous F32 [rows, cols] and a contiguous F32 row of
        /// cols; false where the backend has no such kernel (the add then writes a new tensor). The add of a donated operand and
        /// a bias row (a linear's bias after its product), as the direct engines added biases.</summary>
        protected virtual bool TryAddRowsInPlace(Tensor a, Tensor row) => false;

        /// <summary>Region inputs donated, and row adds that ran in place on a donated operand (tests).</summary>
        internal long RegionInputsDonated { get; private set; }
        internal long RowAddsInPlace { get; private set; }

        /// <summary>Attention ops run whose rows their program marks as a prompt chunk (<see cref="GraphAttentionRows.PromptChunk"/>),
        /// and the other attention ops of more than one query row (tests).</summary>
        internal long PromptChunkAttentions { get; private set; }
        internal long OtherMultiRowAttentions { get; private set; }

        /// <summary>Whether this executor's ops may write their results where an alias names (<see cref="AliasDestination"/>): the
        /// session then binds the alias's leaf before the op runs.</summary>
        protected virtual bool TakesAliasDestinations => false;

        /// <summary>Tests: no op is offered its alias's destination (each alias then finds what the op allocated).</summary>
        internal bool AliasDestinationsDisabledForTests { get; set; }

        /// <summary>While an aliased op runs (<see cref="GraphNodeKind.Alias"/>): a view of <paramref name="elements"/> F32 values of
        /// the alias's leaf at its offset, where the op may write its result so that <see cref="TryAlias"/> finds it in place (the
        /// alias's copy then never runs); null when no alias names the op or its leaf has no room for them.</summary>
        protected Tensor AliasDestination(long elements)
        {
            (Tensor leaf, long offset) = _aliasTarget;
            if (leaf == null || leaf.ElementType != DType.Float32 || !leaf.IsContiguous() || offset % sizeof(float) != 0) return null;
            long first = offset / sizeof(float);
            if (first + elements > leaf.ElementCount()) return null;
            BeforeTensorWrite(leaf);
            return new Tensor(new[] { elements }, new[] { 1L }, leaf.Storage, leaf.StorageOffset + first);
        }

        /// <summary>Rotary positions per row are a broadcast of the positions tensor on the device, not an upload of
        /// host values per step (a backend whose recorded steps must read their positions from the device).</summary>
        protected virtual bool BroadcastsPositionsOnDevice => false;

        /// <summary>Whether this executor has a kernel for regions of <paramref name="kind"/> (its sessions then
        /// defer the region's ops).</summary>
        protected virtual bool Fuses(GraphFusion kind) => false;

        /// <summary>Whether a run defers the ops of a region of <paramref name="kind"/> to a kernel: the regions every tensor
        /// executor serves with its backend's ops (<see cref="GraphFusion.RowNorm"/>), then the executor's own
        /// (<see cref="Fuses"/>).</summary>
        private bool ServesRegion(GraphFusion kind) => kind == GraphFusion.RowNorm || Fuses(kind);

        /// <summary>A deferred region's results: <see cref="GraphFusion.RowNorm"/> on the backend's norm kernel, every other kind
        /// from the executor's own kernels (<see cref="TryFused"/>).</summary>
        private bool TryServeRegion(GraphFusion kind, Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
            => kind == GraphFusion.RowNorm ? TryRowNorm(inputs, ip, fp, results) : TryFused(kind, inputs, weights, ip, fp, results);

        private readonly Dictionary<long, Tensor> _onesByWidth = new();

        /// <summary>
        /// <see cref="GraphFusion.RowNorm"/> as the direct engines' norms ran: the backend's RMS or layer norm kernel over the rows
        /// (Ops.RMSNorm, Ops.LayerNorm) with the weight in the same pass, a weightless norm with a weight of ones (DirectOps'
        /// norms pass one). The region's ops norm, then multiply by the weight as an op of its own, and ggml's layer norm is
        /// the centred rows' RMS norm: a backend's layer-norm kernel rounds its mean and variance otherwise.
        /// </summary>
        private bool TryRowNorm(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            if (inputs.Length < 1 || ip == null || ip.Length < 2 || fp == null || fp.Length < 1 || results.Length < 1) return false;
            Tensor x = inputs[0];
            bool weighted = ip[1] == 1, biased = ip.Length > 2 && ip[2] == 1;
            if (x == null || x.ElementType != DType.Float32 || !x.IsContiguous() || x.DimensionCount < 1 || (weighted && inputs.Length < 2)
                || (biased && (!weighted || inputs.Length < 3 || ip[0] != 1)))
                return false;
            long n = x.Sizes[^1];
            Tensor w = weighted ? inputs[1] : null, bias = biased ? inputs[2] : null;
            if (n <= 0 || (w != null && (w.ElementType != DType.Float32 || !w.IsContiguous() || w.ElementCount() != n))
                || (bias != null && (bias.ElementType != DType.Float32 || !bias.IsContiguous() || bias.ElementCount() != n))) return false;
            using Tensor rows = x.View(x.ElementCount() / n, n);
            using Tensor gain = w != null ? w.View(n) : OnesOf(n).CopyRef();
            // The bias form is an affine layer norm in one pass (the direct engines' norm with gamma and beta).
            using Tensor beta = bias?.View(n);
            Tensor y = ip[0] == 1 ? Ops.LayerNorm(null, rows, gain, beta, fp[0]) : Ops.RMSNorm(null, rows, gain, null, fp[0]);
            try
            {
                results[0] = y.View(x.Sizes);
            }
            finally
            {
                y.Dispose();
            }
            return true;
        }

        /// <summary>
        /// The per-head output gates of a served <see cref="GraphFusion.FullAttention"/> (its fourth input), in place on the
        /// attention [rows, heads * d]: sigmoid of the logits [rows, heads], times <paramref name="scale"/>, times each head's d
        /// values, as the direct engines gated them (the gates broadcast over the head, materialized first where the backend's
        /// multiply takes only contiguous operands: <paramref name="contiguousGates"/>).
        /// </summary>
        protected static void GateHeads(Tensor attention, Tensor logits, int heads, float scale, bool contiguousGates)
        {
            long rows = attention.Sizes[0], d = attention.Sizes[1] / heads;
            using Tensor gates = Ops.Sigmoid(null, logits);
            Ops.Mul(gates, gates, scale);
            using Tensor headGates = gates.View(rows, heads, 1);
            using Tensor headOutput = attention.View(rows, heads, d);
            using Tensor expanded = headGates.Expand(headOutput.Sizes);
            if (contiguousGates)
            {
                using Tensor materialized = Ops.NewContiguous(expanded);
                Ops.Mul(headOutput, headOutput, materialized);
            }
            else Ops.Mul(headOutput, headOutput, expanded);
        }

        /// <summary>A weight of ones of <paramref name="n"/> values on this executor's allocator, made once a width.</summary>
        protected Tensor OnesOf(long n)
        {
            lock (_onesByWidth)
            {
                if (_onesByWidth.TryGetValue(n, out Tensor ones)) return ones;
                ones = new Tensor(Allocator, DType.Float32, n);
                Ops.Fill(ones, 1f);
                return _onesByWidth[n] = ones;
            }
        }

        /// <summary>
        /// The executor's weight products (<see cref="QuantizedMatMul"/>) run as the direct engines' linear layers ran them on its
        /// backend (TensorSharp.Models.Direct.DirectLinear: on CUDA the K-quant F16 and small-row F32 routes, then the resident
        /// product; on MLX the compressed F32 product or the weight dequantized once; on the CPU the managed quantized product
        /// or the weight dequantized once), and an F32 weight marked <see cref="IGraphWeight.ExactProducts"/> on exact F32
        /// arithmetic. Set by a family that owns the executor and whose direct path it replaces (LTX 2.5's denoiser): the
        /// products are then that path's bit for bit.
        /// </summary>
        public bool DirectProducts { get; init; }

        /// <summary>
        /// Called with each weight just before a direct product (<see cref="DirectProducts"/>) reads its host bytes, on the
        /// executor's thread: a family whose weights upload at their first product (the direct engines' order) warms each
        /// one's file pages and moves its file's read-ahead to the weight's block there, so the upload of a block overlaps the
        /// device work queued for the blocks before it. Null: nothing runs.
        /// </summary>
        public Action<IGraphWeight> BeforeDirectProduct { get; set; }

        /// <summary>A fused region's results (<see cref="GraphFusion"/> documents each kind's inputs and results,
        /// in ggml's extents) from its inputs: a tensor in <paramref name="inputs"/>, or a quantized weight in
        /// <paramref name="weights"/> at the same index; false (nothing set) where the kernel does not apply,
        /// and the region's ops run instead.</summary>
        protected virtual bool TryFused(GraphFusion kind, Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results) => false;


        // The host values of the inputs of the region TryFused is serving that were bound from the host (inputs fixed for a
        // request: a packed sequence's segment table, a rotary table), by input index; null outside TryFused or for an input
        // that has none.
        private int[][] _regionInputInts;
        private float[][] _regionInputFloats;

        /// <summary>While <see cref="TryFused"/> runs: the host values of the region's input <paramref name="input"/> where it is
        /// an integer input bound from the host (a segment table), else null.</summary>
        protected int[] RegionInputInts(int input) => _regionInputInts is { } a && (uint)input < (uint)a.Length ? a[input] : null;

        /// <summary>While <see cref="TryFused"/> runs: the host values of the region's input <paramref name="input"/> where it is
        /// an F32 or F16 input bound from the host (a rotary table), else null. The same array for every region of a run that
        /// reads the input.</summary>
        protected float[] RegionInputFloats(int input) => _regionInputFloats is { } a && (uint)input < (uint)a.Length ? a[input] : null;

        /// <summary>Runs <see cref="GraphFusion.AdaLnModulate"/> and <see cref="GraphFusion.GatedResidual"/> as their ops where an
        /// executor would serve them (tests).</summary>
        internal bool DitModulationServedDisabledForTests { get; set; }

        /// <summary>Whether this program's <see cref="GraphFusion.AdaLnModulate"/> and <see cref="GraphFusion.GatedResidual"/>
        /// regions run on the executor's own row kernels (a diffusion transformer's step, as <see cref="ServesDitAttention"/>
        /// takes it): the RMS norm with its weight in one pass, then each segment's rows modulated (x (1 + scale) + shift) or
        /// gated into the residual in place, as the retired direct DiTs ran them. The region's ops norm, multiply by the weight
        /// and modulate each segment as tensors of their own and concatenate them: several more passes over the sequence a
        /// region, four regions a block.</summary>
        protected bool ServesDitModulation => ServesWideDitStep && !DitModulationServedDisabledForTests;

        /// <summary>Modulation regions this executor served itself (tests).</summary>
        protected internal long DitModulationsServedForTests;

        /// <summary>
        /// The segments of a served modulation region (<see cref="ServesDitModulation"/>): from the host values of its segment
        /// table (input <paramref name="table"/>, [3, segments] I32: start, end, column base), each non-empty run's first row,
        /// row count and column base; false where the table has no host values or is not sorted, contiguous and covering
        /// [0, <paramref name="rows"/>) with every column base plus <paramref name="maxOffset"/> inside <paramref name="columns"/>.
        /// </summary>
        protected bool TryRegionSegments(int table, long rows, long columns, long maxOffset, out (long Start, long Count, long Column)[] segments)
        {
            segments = null;
            int[] t = RegionInputInts(table);
            if (t == null || t.Length == 0 || t.Length % 3 != 0 || maxOffset < 0) return false;
            var list = new List<(long, long, long)>(t.Length / 3);
            long at = 0;
            for (int i = 0; i < t.Length; i += 3)
            {
                long start = t[i], end = t[i + 1], column = t[i + 2];
                if (start != at || end < start || end > rows || column < 0 || column + maxOffset >= columns) return false;
                if (end > start) list.Add((start, end - start, column));
                at = end;
            }
            if (at != rows) return false;
            segments = list.ToArray();
            return true;
        }

        /// <summary>A region operand of ggml extents [hidden, rows] (any trailing ones) as a contiguous [rows, hidden] view; null
        /// for any other shape.</summary>
        protected static Tensor Rows2(Tensor t, long hidden)
        {
            if (t == null || !t.IsContiguous() || hidden <= 0 || t.Sizes[^1] != hidden) return null;
            long n = t.ElementCount();
            if (n % hidden != 0) return null;
            return t.DimensionCount == 2 ? t.CopyRef() : t.View(n / hidden, hidden);
        }

        /// <summary>Runs <see cref="GraphFusion.DitAttention"/> as its ops where an executor would serve it (tests).</summary>
        internal bool DitAttentionServedDisabledForTests { get; set; }

        /// <summary>The executor serves a wide-token program's diffusion-transformer regions (<see cref="ServesDitAttention"/>,
        /// <see cref="ServesLoraLinearInPlace"/>, <see cref="ServesDitModulation"/>) whether or not its products keep F32
        /// activations: set by a family that owns this executor and whose step takes the executor's own products (MiniMax-H3
        /// on the managed executor, as the retired direct CPU DiT took them).</summary>
        public bool ServesWideDitRegions { get; init; }

        /// <summary>Whether this program's <see cref="GraphFusion.DitAttention"/> regions run on the executor's own attention: a
        /// diffusion transformer's step over thousands of rows (WideTokenProducts with FloatProducts, or on an executor that
        /// <see cref="ServesWideDitRegions"/>), whose full attention the generic path would compute with every head's scores of
        /// the whole sequence held at once.</summary>
        protected bool ServesDitAttention => ServesWideDitStep && !DitAttentionServedDisabledForTests;

        private bool ServesWideDitStep => WideTokenProducts && (FloatProducts || ServesWideDitRegions);

        /// <summary>A region operand of ggml extents [d, heads, rows] (or [d, heads, rows, 1]) as a [rows, heads, d] view; null
        /// for any other shape or a null operand.</summary>
        protected static Tensor Rows3(Tensor t)
        {
            if (t == null) return null;
            if (t.DimensionCount == 3) return t.CopyRef();
            return t.DimensionCount == 4 && t.Sizes[0] == 1 ? t.Select(0, 0) : null;
        }

        /// <summary>DiT attentions and LoRA regions this executor served itself (tests).</summary>
        protected internal long DitAttentionsServedForTests, LoraLinearsServedForTests;

        /// <summary>Runs <see cref="GraphFusion.LoraLinear"/> as its ops where an executor would serve it in place (tests: the
        /// served region gives their bytes).</summary>
        internal bool LoraLinearInPlaceDisabledForTests { get; set; }

        /// <summary>Whether this program's <see cref="GraphFusion.LoraLinear"/> regions run in place
        /// (<see cref="TryLoraLinearInPlace"/>): products over thousands of rows (a diffusion transformer's step on a tensor
        /// executor, as <see cref="ServesDitAttention"/> takes it).</summary>
        protected bool ServesLoraLinearInPlace => ServesWideDitStep && !LoraLinearInPlaceDisabledForTests;

        /// <summary>
        /// <see cref="GraphFusion.LoraLinear"/> in place, for an executor that serves it (<see cref="ServesLoraLinearInPlace"/>):
        /// w · x once, then each part's up · (down · x) added into its slot's columns of that product. The region's ops compute
        /// the same products and the same adds, but build every slot's sum as a tensor of its own and concatenate them (and
        /// fc1's whole update beside its product): for MiniMax-H3's Turbo plug-in on direct CUDA that took 1.5 GB more device
        /// memory at 1,768 tokens and 2.2 GB at 2,250 than the retired direct DiT's in-place updates, and 8% more time a step
        /// at 2,250. The base product is the executor's own (<see cref="QuantizedMatMul"/>), without any power-of-two scale pair
        /// the region's product may carry. The bias form (Ip[2] = 1, one slot) adds the bias into the product before the update,
        /// as its ops add them (LTX 2.5's Ingredients projections: the direct linear's bias, then the adapter's update added
        /// into its output); any other layout runs the region's ops.
        /// </summary>
        protected bool TryLoraLinearInPlace(Tensor[] inputs, IGraphWeight[] weights, long[] ip, Tensor[] results)
        {
            bool biased = ip is { Length: > 2 } && ip[2] == 1;
            if (ip == null || ip.Length < 2 || (ip.Length > 2 && ip[2] is not (0 or 1)) || inputs.Length < (biased ? 5 : 4)
                || (inputs.Length - (biased ? 3 : 2)) % 2 != 0 || weights.Length != inputs.Length || weights[1] is not { } w || w.Ne2 > 1)
                return false;
            Tensor bias = biased ? inputs[^1] : null;
            if (biased && (bias == null || weights[^1] != null || bias.ElementType != DType.Float32 || bias.ElementCount() != w.Ne1))
                return false;
            Tensor x = inputs[0];
            if (x == null || x.ElementType != DType.Float32 || !x.IsContiguous() || x.ElementCount() % w.Ne0 != 0) return false;
            long mask = ip[0], slotRows = ip[1] > 0 ? ip[1] : w.Ne1;
            int parts = (inputs.Length - (biased ? 3 : 2)) / 2;
            if (slotRows <= 0 || w.Ne1 % slotRows != 0 || parts > 3 || (biased && slotRows != w.Ne1)) return false;
            var slots = new int[parts];
            for (int i = 0, slot = 0; i < parts; i++, slot++)
            {
                while (slot < 3 && (mask & (1L << slot)) == 0) slot++;
                if (slot >= 3 || weights[2 + 2 * i] is not { } down || weights[3 + 2 * i] is not { } up || down.Ne2 > 1 || up.Ne2 > 1
                    || down.Ne0 != w.Ne0 || up.Ne0 != down.Ne1 || up.Ne1 != slotRows || (slot + 1) * slotRows > w.Ne1)
                    return false;
                slots[i] = slot;
            }
            long rows = x.ElementCount() / w.Ne0;
            using Tensor x2 = x.View(rows, w.Ne0);
            Tensor y = Product(w, x2);   // [rows, out]
            try
            {
                if (bias != null)
                {
                    // The bias over every row into the product, on the kernel the region's Add runs (Binary) where the
                    // backend has one, else over the bias's rows expanded.
                    using Tensor b = bias.View(w.Ne1);
                    if (!TryBinaryBroadcast(GraphOp.Add, y, y, b, Ne(y), Ne(b)))
                    {
                        using Tensor row = b.View(1, w.Ne1);
                        using Tensor rowsOfBias = row.Expand(rows, w.Ne1);
                        Ops.Add(y, y, rowsOfBias);
                    }
                }
                for (int i = 0; i < parts; i++)
                {
                    using Tensor shrunk = Product(weights[2 + 2 * i], x2);   // [rows, rank]
                    using Tensor delta = Product(weights[3 + 2 * i], shrunk);   // [rows, slot rows]
                    if (slotRows == w.Ne1) Ops.Add(y, y, delta);
                    else
                    {
                        // The slot's columns through a contiguous copy: an elementwise add over a strided view is not every
                        // backend's kernel (direct CUDA's ran it on the host, 0.9 s a q/k/v slot at 1,768 tokens).
                        using Tensor band = y.Narrow(1, slots[i] * slotRows, slotRows);
                        using Tensor sum = Ops.NewContiguous(band);
                        Ops.Add(sum, sum, delta);
                        Ops.Copy(band, sum);
                    }
                }
            }
            catch
            {
                y.Dispose();
                throw;
            }
            results[0] = y;
            LoraLinearsServedForTests++;
            return true;
        }

        /// <summary>Whether a region of <paramref name="kind"/> (<see cref="GraphFusion.ConcurrentBranch"/>) runs its ops at its
        /// end, where <see cref="BeginConcurrent"/> may move them beside the step's later work.</summary>
        protected virtual bool RunsConcurrently(GraphFusion kind) => false;

        /// <summary>A concurrent region's ops are about to run (its inputs computed): true where the executor runs them beside
        /// the step's later work until <see cref="EndConcurrent"/>, false to run them in place.</summary>
        protected virtual bool BeginConcurrent(Tensor[] inputs) => false;

        /// <summary>A concurrent region's ops are queued; <paramref name="results"/> are what later ops will wait for.</summary>
        protected virtual void EndConcurrent(Tensor[] results) { }

        /// <summary>Whether a region of <paramref name="kind"/> (<see cref="GraphFusion.SequenceAttentions"/>) runs its ops at its
        /// end between <see cref="BeginTogether"/> and <see cref="EndTogether"/>, where the executor may launch their kernels
        /// together.</summary>
        protected virtual bool RunsTogether(GraphFusion kind) => false;

        /// <summary>A together region's ops are about to run: the executor may hold their launches back.</summary>
        protected virtual void BeginTogether() { }

        /// <summary>A together region's ops ran: the launches held back are made now, before anything reads their results.</summary>
        protected virtual void EndTogether() { }

        protected virtual bool TryAddWeightedNorm(Tensor a, Tensor b, Tensor weight, float eps, out Tensor sum, out Tensor normed)
        {
            sum = normed = null;
            return false;
        }

        /// <summary>The weighted norm of a residual add's sum <paramref name="x"/> made before its norm (it could not fuse) with
        /// <see cref="TryAddWeightedNorm"/>'s reduction, so its rows are the fused rows' bits; false: the generic norm.</summary>
        protected virtual bool TryResidualNorm(Tensor x, Tensor weight, float eps, out Tensor normed)
        {
            normed = null;
            return false;
        }

        private Value BindLeaf(int index, in GraphNode leaf, Dictionary<int, (IntPtr, long, object)> inputs, RunState run)
        {
            if (leaf.Role != GraphLeafRole.Input)
            {
                return leaf.Handle switch
                {
                    IGraphWeight w => new Value { Weight = w, FirstRow = 0, Rows = w.Ne1 },
                    Tensor t => new Value { Tensor = Shaped(t, leaf.Ne, run) },
                    _ => throw new NotSupportedException($"leaf {index} carries no tensor or weight"),
                };
            }
            if (inputs == null || !inputs.TryGetValue(index, out var input))
                throw new InvalidOperationException($"input node {index} was not given a value");
            (IntPtr data, long bytes, object handle) = input;
            if (handle is CausalMaskInput causal)
            {
                // The pattern alone: FlashAttnExt classifies it, Device makes its values for an op that reads them.
                long[] ne = leaf.Ne;
                bool shaped = leaf.Format == GraphFormat.F16 && ne.Length >= 2 && ne[0] == causal.Width && ne[1] == causal.Count;
                for (int i = 2; i < ne.Length; i++) shaped &= ne[i] == 1;
                if (!shaped)
                    throw new InvalidOperationException($"input node {index}: a causal mask of {causal.Width} keys and {causal.Count} rows bound to a leaf of "
                        + $"type {leaf.Format} [{string.Join(", ", leaf.Ne)}]");
                StructuralMasksBound++;
                return new Value { HostSizes = Sizes(leaf.Ne), CausalMask = causal };
            }
            if (handle is Tensor given)
                return new Value { Tensor = Shaped(given, leaf.Ne, run) };
            if (handle is StableInput stable)
            {
                // A varying input binds its device copy alone: an op reading it on the host synchronizes, which aborts
                // the recording, instead of recording this launch's values.
                if (stable.Varies) return new Value { Tensor = Shaped(stable.Device, leaf.Ne, run) };
                // The device copy a captured step binds; the host values still classify a mask and feed host reads.
                Value host = HostValues(leaf.Format, leaf.Ne, data, bytes);
                return host with { Tensor = Shaped(stable.Device, leaf.Ne, run) };
            }
            return FromHost(leaf.Format, leaf.Ne, data, bytes, run);
        }

        /// <summary>A host input's values alone (no tensor): F32/F16 as floats, I32/I64 as ints.</summary>
        private static unsafe Value HostValues(int format, long[] ne, IntPtr data, long bytes)
        {
            long[] sizes = Sizes(ne);
            long count = 1;
            foreach (long s in sizes) count *= s;
            switch (format)
            {
                case GraphFormat.F32:
                {
                    var values = new float[count];
                    fixed (float* dst = values) Buffer.MemoryCopy((void*)data, dst, count * 4L, Math.Min(bytes, count * 4L));
                    return new Value { Floats = values, HostSizes = sizes };
                }
                case GraphFormat.F16: return new Value { Floats = WidenF16((System.Half*)data, count), HostSizes = sizes };
                case GraphFormat.I32:
                case GraphFormat.I64:
                {
                    var values = new int[count];
                    if (format == GraphFormat.I32)
                        fixed (int* dst = values) Buffer.MemoryCopy((void*)data, dst, count * 4L, Math.Min(bytes, count * 4L));
                    else
                        for (long i = 0; i < count; i++) values[i] = checked((int)((long*)data)[i]);
                    return new Value { Ints = values };
                }
                default:
                    throw new NotSupportedException($"input format {format}");
            }
        }

        // ================================================================ shapes

        /// <summary>ggml extents of a tensor (innermost first, padded with ones to four).</summary>
        protected static long[] Ne(Tensor t)
        {
            var ne = new long[] { 1, 1, 1, 1 };
            for (int i = 0; i < t.DimensionCount && i < 4; i++) ne[i] = t.Sizes[t.DimensionCount - 1 - i];
            return ne;
        }

        /// <summary>Tensor sizes of ggml extents (outermost first, trailing ones dropped).</summary>
        protected static long[] Sizes(ReadOnlySpan<long> ne)
        {
            int nd = ne.Length;
            while (nd > 1 && ne[nd - 1] == 1) nd--;
            var sizes = new long[nd];
            for (int i = 0; i < nd; i++) sizes[i] = ne[nd - 1 - i];
            return sizes;
        }

        private static long[] Sizes4(long[] ne) => new[] { ne[3], ne[2], ne[1], ne[0] };

        /// <summary>A four-dimensional view of any tensor (size-one dims prepended; no copy).</summary>
        private static Tensor As4(Tensor t, RunState run)
        {
            if (t.DimensionCount == 4) return t;
            var sizes = new long[4];
            var strides = new long[4];
            int pad = 4 - t.DimensionCount;
            // A size-one dim may take any stride: the row-major one keeps the view a box of its
            // storage (backends write strided boxes in place).
            long outer = t.DimensionCount == 0 ? 1 : t.Strides[0] * t.Sizes[0];
            for (int i = 0; i < 4; i++)
            {
                sizes[i] = i < pad ? 1 : t.Sizes[i - pad];
                strides[i] = i < pad ? Math.Max(1, outer) : t.Strides[i - pad];
            }
            return run.Keep(new Tensor(sizes, strides, t.Storage, t.StorageOffset));
        }

        private Tensor Contig(Tensor t, List<Tensor> owned)
        {
            if (t.IsContiguous()) return t;
            Tensor c = Contiguous(t);
            owned.Add(c);
            return c;
        }

        /// <summary>A contiguous copy of <paramref name="t"/> (any element type).</summary>
        private Tensor Contiguous(Tensor t)
        {
            if (t.ElementType == DType.Float32) return Ops.NewContiguous(t);
            var c = new Tensor(t.Allocator, t.ElementType, t.Sizes);
            CopyInto(c, t);
            return c;
        }

        /// <summary>Copy <paramref name="src"/> into <paramref name="dst"/> (the same sizes; either may be a
        /// strided view), converting the element type. Every copy of the interpreter goes through here:
        /// a backend whose generic copy does not convert overrides it. Default: <see cref="Ops.Copy"/>.</summary>
        protected virtual void CopyInto(Tensor dst, Tensor src) => Ops.Copy(dst, src);

        /// <summary>Single-axis rotary of <paramref name="x"/> ([tokens, heads, d], d contiguous, any token and head strides)
        /// into new contiguous rows, the values the contiguous path writes; null where the backend cannot (it is copied, then
        /// rotated). fp: freq base, freq scale, ext factor, attn factor, beta fast, beta slow.</summary>
        protected virtual Tensor RopeStrided(Tensor x, Tensor positions, int tokens, int heads, int d, int dims, int mode, int ctx, float[] fp) => null;

        private Tensor Contig(Tensor t, RunState run) => Contig(t, run.Owned);

        private Tensor F32(Tensor t, List<Tensor> owned)
        {
            if (t.ElementType == DType.Float32) return t;
            var r = new Tensor(t.Allocator, DType.Float32, t.Sizes);
            CopyInto(r, t);
            owned.Add(r);
            return r;
        }

        /// <summary><paramref name="t"/> with the leaf's extents (same elements).</summary>
        private Tensor Shaped(Tensor t, long[] ne, RunState run)
        {
            long[] sizes = Sizes(ne);
            if (t.Sizes.SequenceEqual(sizes)) return t;
            return run.Keep(Contig(t, run).View(sizes));
        }

        private unsafe Value FromHost(int format, long[] ne, IntPtr data, long bytes, RunState run)
        {
            long[] sizes = Sizes(ne);
            long count = 1;
            foreach (long s in sizes) count *= s;
            switch (format)
            {
                case GraphFormat.F32:
                {
                    var values = new float[count];
                    fixed (float* dst = values) Buffer.MemoryCopy((void*)data, dst, count * 4L, Math.Min(bytes, count * 4L));
                    return HostFloats(values, sizes, run);
                }
                case GraphFormat.F16: return HostFloats(WidenF16((System.Half*)data, count), sizes, run);
                case GraphFormat.I32:
                case GraphFormat.I64:
                {
                    var values = new int[count];
                    if (format == GraphFormat.I32)
                        fixed (int* dst = values) Buffer.MemoryCopy((void*)data, dst, count * 4L, Math.Min(bytes, count * 4L));
                    else
                        for (long i = 0; i < count; i++) values[i] = checked((int)((long*)data)[i]);
                    return new Value { Tensor = IntTensor(values, sizes, run), Ints = values };
                }
                default:
                    throw new NotSupportedException($"input format {format}");
            }
        }

        /// <summary>Host floats of an input: small ones go to the device now, large ones (a prompt's mask)
        /// when an op first reads the tensor (<see cref="Device"/>).</summary>
        private Value HostFloats(float[] values, long[] sizes, RunState run)
        {
            if (values.LongLength > 65536) return new Value { Floats = values, HostSizes = sizes };
            var t = run.Keep(new Tensor(Allocator, DType.Float32, sizes));
            t.SetElementsAsFloat(values);
            return new Value { Tensor = t, Floats = values };
        }

        /// <summary>The value's tensor, uploading a host-only input on first use (stored back).</summary>
        private Tensor Device(Value[] values, int node, RunState run, bool read = true)
        {
            Value v = values[node];
            if (read && PendingWrites && v.Tensor != null) BeforeRead(v.Tensor);
            if (v.Tensor != null || v.HostSizes == null) return v.Tensor;
            var t = run.KeepLasting(new Tensor(Allocator, DType.Float32, v.HostSizes));
            if (v.CausalMask is { } causal)
            {
                // A structural mask an op reads: the values the host array held, widened (every value written).
                float[] made = GC.AllocateUninitializedArray<float>(checked((int)causal.Values));
                causal.FillF32(made);
                t.SetElementsAsFloat(made);
                StructuralMasksMaterialized++;
                values[node] = new Value { Tensor = t, CausalMask = causal };
                return t;
            }
            t.SetElementsAsFloat(v.Floats);
            values[node] = new Value { Tensor = t, Floats = v.Floats };
            return t;
        }

        private Tensor NewIntTensor(int[] values, long[] sizes)
        {
            var t = new Tensor(Allocator, DType.Int32, sizes);
            t.SetElementsAsInt(values);
            return t;
        }

        private Tensor IntTensor(int[] values, long[] sizes, RunState run)
        {
            var t = run.Keep(new Tensor(Allocator, DType.Int32, sizes));
            t.SetElementsAsInt(values);
            return t;
        }

        protected static int[] Ints(Value v) => v.Ints ?? v.Tensor.GetElementsAsInt((int)v.Tensor.ElementCount());

        // ================================================================ ops

        private Value Eval(GraphNode n, Value[] values, RunState run, bool mayReduceSorted)
        {
            // A weight product's rows go to the executor unread when it finishes writes left for later to them itself.
            int productRows = n.Op == GraphOp.MulMat && ProductsFinishDeferredRows && values[n.Srcs[0]].Weight != null ? n.Srcs[1] : -1;
            if (PendingWrites && n.Srcs != null)
                foreach (int src in n.Srcs)
                    if (src >= 0 && src != productRows && values[src].Tensor is { } read) BeforeRead(read);
            Tensor T(int s) => Device(values, n.Srcs[s], run, read: n.Srcs[s] != productRows)
                ?? throw new NotSupportedException($"{n.Op}: source {s} is a quantized weight");
            Value V(Tensor t) => new() { Tensor = run.Keep(t) };
            long Ip(int i, long fallback) => n.Ip != null && n.Ip.Length > i ? n.Ip[i] : fallback;
            float Fp(int i, float fallback) => n.Fp != null && n.Fp.Length > i ? n.Fp[i] : fallback;

            switch (n.Op)
            {
                case GraphOp.Add: return V(Binary(T(0), T(1), run, (r, a, b) => Ops.Add(r, a, b), GraphOp.Add));
                case GraphOp.Sub: return V(Binary(T(0), T(1), run, (r, a, b) => Ops.Sub(r, a, b), GraphOp.Sub));
                case GraphOp.Mul: return V(Binary(T(0), T(1), run, (r, a, b) => Ops.Mul(r, a, b), GraphOp.Mul));
                case GraphOp.Div: return V(Binary(T(0), T(1), run, (r, a, b) => Ops.Div(r, a, b), GraphOp.Div));
                case GraphOp.Sqr: { Tensor x = In(T(0), run); return V(Ops.Mul(null, x, x)); }
                case GraphOp.Sqrt: return V(Sqrt(In(T(0), run)));
                case GraphOp.Clamp: return V(Ops.Clamp(null, In(T(0), run), Fp(0, float.MinValue), Fp(1, float.MaxValue)));
                case GraphOp.Scale: return V(Ops.Mul(null, In(T(0), run), Fp(0, 1f)));
                case GraphOp.ScaleBias:
                {
                    // ggml_scale_bias: x * s + b. A unit scale is exact (x * 1 is x, its sign and NaN kept): the add alone.
                    if (Fp(0, 1f) == 1f) return V(Ops.Add(null, In(T(0), run), Fp(1, 0f)));
                    using Tensor scaled = Ops.Mul(null, In(T(0), run), Fp(0, 1f));
                    return V(Ops.Add(null, scaled, Fp(1, 0f)));
                }
                case GraphOp.Silu: return V(Ops.SiLU(null, In(T(0), run)));
                case GraphOp.Sigmoid: return V(Ops.Sigmoid(null, In(T(0), run)));
                case GraphOp.Exp: return V(Ops.Exp(null, In(T(0), run)));
                case GraphOp.Neg: return V(Ops.Neg(null, In(T(0), run)));
                case GraphOp.Log: return V(Ops.Log(null, In(T(0), run)));
                case GraphOp.CumSum: return V(Ops.CumSum(null, Contig(In(T(0), run), run)));
                case GraphOp.Tanh: return V(Ops.Tanh(null, In(T(0), run)));
                case GraphOp.Relu: return V(Ops.Relu(null, In(T(0), run)));
                case GraphOp.Softplus: return V(Softplus(In(T(0), run)));
                case GraphOp.SwigluSplit: return V(Ops.SiLUMul(null, In(T(0), run), In(T(1), run)));
                case GraphOp.Swiglu:
                {
                    Tensor x = T(0);
                    int last = x.DimensionCount - 1;
                    long half = x.Sizes[last] / 2;
                    using Tensor gate = x.Narrow(last, 0, half);
                    using Tensor up = x.Narrow(last, half, half);
                    return V(Ops.SiLUMul(null, In(gate, run), In(up, run)));
                }
                case GraphOp.SwigluOai: return V(SwigluOai(In(T(0), run), In(T(1), run), Fp(0, 1.702f), Fp(1, 7f), run));
                case GraphOp.AddId: return V(AddId(T(0), T(1), values[n.Srcs[2]], run));
                case GraphOp.GegluSplit: return V(Ops.GELUMul(null, In(T(0), run), In(T(1), run)));
                case GraphOp.Geglu:
                {
                    Tensor x = T(0);
                    int last = x.DimensionCount - 1;
                    long half = x.Sizes[last] / 2;
                    using Tensor gate = x.Narrow(last, 0, half);
                    using Tensor up = x.Narrow(last, half, half);
                    return V(Ops.GELUMul(null, In(gate, run), In(up, run)));
                }
                case GraphOp.RmsNorm: return V(RowNorm(T(0), Fp(0, 1e-6f), run));
                case GraphOp.Norm: return V(LayerNormRows(T(0), Fp(0, 1e-6f), run));
                case GraphOp.GroupNorm: return V(GroupNormRows(T(0), Ip(0, 32), Fp(0, 1e-6f), run));
                case GraphOp.GeluErf: return V(GeluErf(In(T(0), run)));
                case GraphOp.Snake: return V(Snake(Contig(T(0), run), Contig(T(1), run), Contig(T(2), run), run));
                // ggml_gelu: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), the backend's GELU kernel.
                case GraphOp.Gelu: return V(Ops.GELU(null, In(T(0), run)));
                case GraphOp.Pad: return V(PadNode(T(0), n, run));
                case GraphOp.DepthwiseConv2d: return V(DepthwiseConv2dNode(T(0), T(1), n, run));
                case GraphOp.L2Norm: return V(L2Norm(Contig(T(0), run), Fp(0, 1e-6f)));
                case GraphOp.MulMat:
                {
                    // ip [1] set: a row block of the weight read alone (GraphStep.MatMulRows), which need not be a shared product.
                    // A first operand that is neither a weight nor on the device is a large host input (past 65,536 floats, kept
                    // on the host until read: MiniMax-H3-Image's [hidden, patch] PDD head, bound every step): the product reads it.
                    Value a = values[n.Srcs[0]];
                    if (a.Weight == null && a.Tensor == null) a = new Value { Tensor = T(0) };
                    bool exactRows = Ip(0, 0) == GraphProductPrecision.ExactRows;
                    // A weight reshaped into groups of its rows: each group's rows times its own columns.
                    if (a.WeightShape is { } groups)
                    {
                        long[] nx = Ne(T(1));
                        if (nx[0] != a.Weight.Ne0 || nx[2] != groups[2] || nx[3] != 1)
                            throw new NotSupportedException($"product of a weight in {groups[2]} groups of [{a.Weight.Ne0}, {groups[1]}] with [{string.Join(",", nx)}]");
                        _paths.Products++;
                        // The program's operand request holds for the groups' products too (an executor with a kernel that keeps them F32).
                        ProductOperandsF32Requested = Ip(GraphOpParams.MulMat.Ip.SrcPrecision, 0) == GraphProductPrecision.F32Operands;
                        try { return new Value { Tensor = run.Keep(GroupedWeightProduct(a.Weight, groups[1], groups[2], T(1), run, exactRows)) }; }
                        finally { ProductOperandsF32Requested = false; }
                    }
                    // A product the program asks to reduce each column in one order whatever the columns beside it
                    // (GraphProductPrecision.ExactRows), where the executor has such a kernel; else its usual product.
                    if (exactRows && ExactRowsProduct(a, T(1), run) is { } exact)
                        return new Value { Tensor = run.Keep(exact) };
                    // A tensor-parallel rank's rows of a product split by output rows (ip RowShareOf): the CPU product takes the
                    // whole product's narrow-dot or packed path, so the rows round as the whole product's (CpuSgemm.DecisionColumns).
                    int decision = Cpu.CpuSgemm.DecisionColumns;
                    Cpu.CpuSgemm.DecisionColumns = (int)Math.Min(int.MaxValue, Ip(GraphOpParams.MulMat.Ip.RowShareOf, 0));
                    long sourcePrecision = Ip(GraphOpParams.MulMat.Ip.SrcPrecision, 0);
                    ProductOperandsF32Requested = sourcePrecision == GraphProductPrecision.F32Operands;
                    ProductOperandsNearestTf32Requested = sourcePrecision == GraphProductPrecision.NearestTf32Operands;
                    Tensor y;
                    try
                    {
                        y = MatMul(a, n.Srcs[1], T(1), run, alone: n.Ip != null && n.Ip.Length > 1 && n.Ip[1] != 0,
                            halfOperands: sourcePrecision == GraphProductPrecision.F16Operands);
                    }
                    finally
                    {
                        Cpu.CpuSgemm.DecisionColumns = decision;
                        ProductOperandsF32Requested = false;
                        ProductOperandsNearestTf32Requested = false;
                    }
                    return new Value { Tensor = y, Relaid = !y.IsContiguous() };
                }
                case GraphOp.MulMatId: return V(MatMulId(values[n.Srcs[0]], T(1), values[n.Srcs[2]], run, mayReduceSorted));
                case GraphOp.MoeHostExperts:
                    // A tensor-parallel rank other than the first whose seam joins the ranks' sum (ip[6] 2): the first rank carries the
                    // experts' output, this rank zeros (the ranks' FFN inputs are the same rows).
                    if (Ip(6, 0) == 2)
                    {
                        Tensor rows = T(0);
                        var zeros = new Tensor(rows.Allocator, DType.Float32, rows.Sizes);
                        Ops.Fill(zeros, 0f);
                        return V(zeros);
                    }
                    // The placement keeps these experts in host memory: counted apart from fallbacks (GraphPathCounts).
                    _paths.HostExpertOps++;
                    _paths.HostExpertRows += T(0).DimensionCount > 0 ? T(0).Sizes[0] : 0;
                    return V(HostExperts(T(0), values[n.Srcs[1]], values[n.Srcs[2]], values[n.Srcs[3]],
                    values[n.Srcs[4]], values[n.Srcs[5]], (int)Ip(0, 0), run, (int)Ip(1, 0), Ip(2, 0) != 0,
                    Ip(3, 0) != 0 ? values[n.Srcs[6]] : default,
                    Ip(4, 0) != 0 ? new ExpertBiases(T(6), T(7), T(8), Fp(0, 1.702f), Fp(1, 7f)) : null,
                    Ip(1, 0) is 4 or 5 ? Fp(1, 0f) : 0f));
                case GraphOp.Reshape:
                {
                    // A whole 2-D weight reshaped into groups of its rows ([inputs, rows a group, groups]: DeepSeek's grouped output
                    // LoRA as one batched product): kept a weight, its product taken group by group (GroupedWeightProduct).
                    if (values[n.Srcs[0]] is { Weight: { } rw } src && src.FirstRow == 0 && src.Rows == rw.Ne1 && rw.Ne2 <= 1
                        && n.Ip is { Length: >= 3 } shape && shape[0] == rw.Ne0 && shape[1] > 0 && shape[2] > 1 && shape[1] * shape[2] == rw.Ne1
                        && (shape.Length < 4 || shape[3] == 1))
                        return new Value { Weight = rw, FirstRow = 0, Rows = rw.Ne1, WeightShape = new[] { shape[0], shape[1], shape[2] } };
                    // A relaid row block (a packed product's column block, rows a pitch apart) reshaped within its rows stays
                    // a view of them, relaid too (Qwen3.8-27B's gated delta net copied its gate rows out of the in-projection's
                    // product here, 50 MB a layer for a 2K-row chunk, for a region that reads them where they are).
                    long[] sizes = Sizes(n.Ip);
                    if (values[n.Srcs[0]].Relaid && RowsReshaped(T(0), sizes) is { } rows)
                        return new Value { Tensor = run.Keep(rows), Relaid = true };
                    return V(Contig(T(0), run).View(sizes));
                }
                case GraphOp.View:
                {
                    Value src = values[n.Srcs[0]];
                    if (src.Weight != null) return WeightRows(src, n.Ip);
                    // A large F32 input stays on the host until its first reader uploads it (HostFloats), and a view is one: a
                    // prompt-sized projection fed as an input and viewed head by head read a null tensor here. The upload is not a
                    // read of the source's pending writes: the view's own readers finish them.
                    Tensor whole = Device(values, n.Srcs[0], run, read: false);
                    return V(View(src.Relaid ? Contig(whole, run) : whole, n.Ip));
                }
                case GraphOp.Permute:
                    return new Value { Tensor = run.Keep(Permute(As4(T(0), run), (int)Ip(0, 0), (int)Ip(1, 1), (int)Ip(2, 2), (int)Ip(3, 3))),
                        Relaid = values[n.Srcs[0]].Relaid };
                case GraphOp.Transpose:
                    return new Value { Tensor = run.Keep(As4(T(0), run).Transpose(2, 3)), Relaid = values[n.Srcs[0]].Relaid };
                case GraphOp.Cont: return V(Contiguous(T(0)));
                case GraphOp.Cast:
                {
                    long format = Ip(0, GraphFormat.F32);
                    Tensor x = T(0);
                    if (format == GraphFormat.F16)
                    {
                        // F16 values (an attention's K and V as ggml casts them): the readers widen them where they need F32.
                        var half = new Tensor(Allocator, DType.Float16, x.Sizes);
                        CopyInto(half, x);
                        return V(half);
                    }
                    // BF16 values (a network that rounds its activations to BF16, as its checkpoint computes them): held in F32
                    // storage, each value rounded to the nearest BF16 (ties to even), which every reader takes as F32; the cast
                    // back to F32 copies them. GGML stores them as BF16 and widens them back exactly.
                    if (format == GraphFormat.BF16)
                        return V(RoundToBf16(x.ElementType == DType.Float32 ? x : F32(x, run.Owned), run));
                    if (format != GraphFormat.F32) throw new NotSupportedException($"cast to format {format}");
                    return x.ElementType == DType.Float32 ? V(Contiguous(x)) : new Value { Tensor = F32(x, run.Owned) };
                }
                case GraphOp.Cpy:
                {
                    Tensor dst = T(1);
                    BeforeTensorWrite(dst);
                    CopyInto(dst, Same(T(0), dst, run));
                    return new Value { Tensor = dst };
                }
                case GraphOp.SetRows: return new Value { Tensor = SetRows(T(0), T(1), values[n.Srcs[2]], run) };
                case GraphOp.GetRows:
                    return values[n.Srcs[0]].Weight is { } table
                        ? V(QuantizedRows(table, values[n.Srcs[0]].FirstRow, values[n.Srcs[1]], run))
                        : V(GetRows(T(0), values[n.Srcs[1]], run));
                case GraphOp.ByteLookup:
                {
                    Tensor packed = T(0), lookup = T(1);
                    long width = Ip(0, 0), rows = Ip(1, 0);
                    if (width <= 0 || rows <= 0 || width > int.MaxValue / rows
                        || packed.ElementType != DType.Int32 || lookup.ElementType != DType.Float32
                        || packed.ElementCount() != (width * rows + 3) / 4 || lookup.ElementCount() != 256)
                        throw new ArgumentException("ByteLookup requires packed I32 bytes and 256 F32 values for its output shape.");
                    return V(ByteLookup(Contig(packed, run), Contig(lookup, run), (int)width, (int)rows));
                }
                case GraphOp.Concat: return V(Concat(T(0), T(1), (int)Ip(0, 0), run));
                case GraphOp.Conv2d:
                    return V(Conv2d(T(0), T(1), (int)Ip(0, 1), (int)Ip(1, 1), (int)Ip(2, 0), (int)Ip(3, 0), (int)Ip(4, 1), (int)Ip(5, 1), run));
                case GraphOp.PadReflect1d: return V(PadReflect1d(Contig(T(0), run), (int)Ip(0, 0), (int)Ip(1, 0)));
                case GraphOp.KvWindow:
                    return new Value { Tensor = run.Keep(KvWindow(T(0), n.Ip)), Window = new CacheWindow(T(0),
                        n.Ip[GraphOpParams.KvWindow.Ip.Start] % n.Ip[GraphOpParams.KvWindow.Ip.CacheSize]) };
                case GraphOp.RopeExt:
                case GraphOp.RopeMulti:
                {
                    // ggml_rope_ext's frequency factors (src 2): the plain rotary only (Gemma 4's proportional global RoPE).
                    Tensor factors = n.Srcs.Length > 2 ? T(2) : null;
                    if (factors != null && n.Op == GraphOp.RopeMulti) throw new NotSupportedException("multi-axis rotary with frequency factors");
                    return V(Rope(T(0), values[n.Srcs[1]], n, n.Op == GraphOp.RopeMulti, run, n.Srcs[1], factors));
                }
                case GraphOp.LightningIndexer: return V(LightningIndexer(T(0), T(1), T(2), T(3), run));
                case GraphOp.AllReduce:
                {
                    if (Collective == null) throw new NotSupportedException("an all-reduce outside a tensor-parallel group");
                    // The reduce sums in place: the result is the partial's storage (its own reference, so the
                    // session releases the two independently); the collective sums once every rank handed its in.
                    Tensor partial = Contig(T(0), run);
                    // Collectives move whole storages: a partial viewing part of one gets its own.
                    if (partial.StorageOffset != 0 || partial.Storage.ElementCount != partial.ElementCount())
                        partial = run.Keep(Ops.NewContiguous(partial));
                    Collective.Contribute(CollectiveRank, partial.CopyRef());
                    run.AllReduces++;
                    return V(partial.CopyRef());
                }
                case GraphOp.TopKMask:
                {
                    int at = 2;
                    Tensor score = Ip(0, 0) != 0 ? T(at++) : null;
                    Value blocks = Ip(1, 0) != 0 ? values[n.Srcs[at++]] : default;
                    Value extra = Ip(2, 0) != 0 ? values[n.Srcs[at++]] : default;
                    return V(TopKMask(T(0), values[n.Srcs[1]], score, blocks, extra, run));
                }
                case GraphOp.FlashAttnExt:
                {
                    if (n.Srcs.Length > 5) throw new NotSupportedException("a flash attention operand past the sinks");
                    if (Fp(1, 0f) != 0f || Fp(2, 0f) != 0f) throw new NotSupportedException("ALiBi or a logit softcap in flash attention");
                    // ggml: q [d, nq, H], k [d, nkv, Hkv], v [dv, nkv, Hkv], mask [nkv, nq_pad]; the
                    // result [dv, H, nq] is sizes [nq, H, dv].
                    Tensor q = Heads(T(0), run), k = Heads(T(1), run), v = Heads(T(2), run);
                    long nq = q.Sizes[1], nkv = k.Sizes[1];
                    AttentionMask mask = AttentionMask.None;
                    if (n.Srcs.Length > 3)
                    {
                        Value m = values[n.Srcs[3]];
                        long keys = m.HostSizes != null ? m.HostSizes[^1] : Ne(m.Tensor)[0];
                        if (keys != nkv) throw new NotSupportedException("a mask wider than the keys");
                        int maskNode = n.Srcs[3];
                        // A sliding window's band (ip[3]; see GraphAttentionRows) where this executor reads it on the device: the
                        // mask is the selection it is, read at every run (a recorded step replays each position's band), at most
                        // `band` keys a row. ip[2] is the rows' kind (GraphAttentionRows), never a band.
                        int band = Capabilities.BandMasksOnDevice ? (int)Ip(3, 0) : 0;
                        if (!run.Masks.TryGetValue((maskNode, nq), out mask))
                        {
                            Func<Tensor> make = () => Mask(Device(values, maskNode, run), nq, run);
                            // A structural mask is classified from its pattern: the fields a scan of its values finds.
                            run.Masks[(maskNode, nq)] = mask = band > 0
                                ? new AttentionMask(MaskPattern.Explicit, 0, make) { KvMax = band }
                                : m.CausalMask is { } causal
                                    ? Classified(causal.Classify(nq, keys), make)
                                    : Classify(make, m.Floats, nq, keys);
                        }
                        if (band <= 0 && Ip(1, 0) > 0) mask.KvMax = (int)Ip(1, 0);
                    }
                    bool promptChunk = Ip(2, GraphAttentionRows.Unsaid) == GraphAttentionRows.PromptChunk;
                    if (promptChunk) PromptChunkAttentions++;
                    else if (nq > 1) OtherMultiRowAttentions++;
                    // srcs[4]: per-head attention sinks (F32 [heads]), one more logit in each query's softmax.
                    if (n.Srcs.Length > 4)
                        return V(FlashAttentionWithSinks(q, k, v, mask, Fp(0, 1f), T(4)));
                    AttentionPrecisionRequested = Ip(GraphOpParams.FlashAttnExt.Ip.AccPrecision, 0);
                    try
                    {
                        return V(FlashAttention(q, k, v, mask, Fp(0, 1f), values[n.Srcs[1]].Window, values[n.Srcs[2]].Window, promptChunk));
                    }
                    finally
                    {
                        AttentionPrecisionRequested = 0;
                    }
                }
                case GraphOp.SoftMaxExt:
                {
                    if (Fp(1, 0f) != 0f) throw new NotSupportedException("ALiBi in soft_max_ext");
                    Tensor x = Contig(T(0), run);
                    float scale = Fp(0, 1f);
                    Tensor s = scale == 1f ? Ops.NewContiguous(x) : Ops.Mul(null, x, scale);
                    if (n.Srcs.Length > 1)
                    {
                        Tensor m = Ne(T(1))[2] > 1 ? PlaneMask(T(1), Ne(x), run) : Mask(T(1), Ne(x)[1], run);
                        Tensor sum = Binary(s, m, run, (r, a, b) => Ops.Add(r, a, b), GraphOp.Add);
                        s.Dispose();
                        s = sum;
                    }
                    if (n.Srcs.Length > 2)
                        SoftmaxWithSinks(s, T(2), run);
                    else
                        Ops.Softmax(s, s);
                    return V(s);
                }
                case GraphOp.TopK: return TopK(Contig(T(0), run), (int)Ip(0, 1), Ip(1, 0) != 0, run);
                case GraphOp.Argsort: return Argsort(Contig(T(0), run), (int)Ip(0, 0), run);
                case GraphOp.HcComb:
                    return V(HcComb(Contig(T(0), run), Contig(T(1), run), Contig(T(2), run), (int)Ip(0, 0), Fp(0, 0f), run));
                case GraphOp.HcPre: return V(HcPre(T(0), T(1), run));
                case GraphOp.HcPost: return V(HcPost(T(0), T(1), T(2), n.Srcs.Length > 3 ? T(3) : null, run));
                case GraphOp.QuantRound: return V(QuantRound(Contig(T(0), run), (int)Ip(0, 0), run));
                case GraphOp.PoolMax1d:
                    return V(PoolMax1d(Contig(T(0), run), n.Srcs.Length > 1 ? values[n.Srcs[1]] : default, (int)Ip(0, 1), run));
                case GraphOp.SumRows: return V(SumRows(Contig(T(0), run)));
                case GraphOp.SsmConv:
                {
                    Tensor x = Contig(T(0), run), kernel = Contig(T(1), run);
                    if (x.DimensionCount == 2) x = run.Keep(x.View(1, x.Sizes[0], x.Sizes[1]));
                    return V(SsmConv(x, kernel));
                }
                case GraphOp.SsmScan:
                {
                    // ip: [K states kept]; ids name each sequence's starting state.
                    Tensor x = Contig(T(1), run), dt = Contig(T(2), run), a = Contig(T(3), run);
                    Tensor b = Contig(T(4), run), c = Contig(T(5), run), st = Contig(T(0), run);
                    int[] ids = Ints(values[n.Srcs[6]]);
                    return V(SsmScan(As4(st, run), As4(x, run), As4(dt, run), a, As4(b, run), As4(c, run), ids, (int)Math.Max(1, Ip(0, 1))));
                }
                case GraphOp.GatedDeltaNet:
                {
                    Tensor q = Contig(T(0), run), k = Contig(T(1), run), v = Contig(T(2), run);
                    Tensor g = Contig(T(3), run), b = Contig(T(4), run), s = Contig(T(5), run);
                    // ip: [snapshots, rows the saved inputs hold (with destination leaf 6: a verify window's outputs alone), the
                    // decode row kernels]
                    if (n.Srcs.Length >= 7)
                        return V(GatedDeltaNetWindow(As4(q, run), As4(k, run), As4(v, run), As4(g, run), As4(b, run), As4(s, run),
                            T(6), (int)Ip(1, 0)));
                    return V(GatedDeltaNet(As4(q, run), As4(k, run), As4(v, run), As4(g, run), As4(b, run), As4(s, run), (int)Ip(0, 1),
                        Ip(2, 0) != 0));
                }
                default:
                    throw new NotSupportedException($"{GetType().Name} has no kernel for {n.Op}");
            }
        }

        /// <summary>ggml's binary ops: b repeats over a (b's extents are ones or a's).</summary>
        private Tensor Binary(Tensor a, Tensor b, RunState run, Action<Tensor, Tensor, Tensor> op, GraphOp kind)
        {
            long[] na = Ne(a), nb = Ne(b);
            // A donated first operand plus a row repeated over its rows (a linear's bias after its product): added in place, as
            // the direct engines added biases. The same IEEE sums as the add into a new tensor.
            if (kind == GraphOp.Add && _donatesFirst && nb[0] == na[0] && nb[1] == 1 && nb[2] == 1 && nb[3] == 1
                && a.ElementType == DType.Float32 && b.ElementType == DType.Float32 && a.IsContiguous() && b.IsContiguous())
            {
                using Tensor rows = a.View(na[1] * na[2] * na[3], na[0]);
                using Tensor row = b.View(na[0]);
                if (TryAddRowsInPlace(rows, row))
                {
                    RowAddsInPlace++;
                    return a.CopyRef();
                }
            }
            Tensor ac = In(a, run);
            var result = new Tensor(Allocator, DType.Float32, ac.Sizes);
            using Tensor r4 = result.View(Sizes4(na));
            Tensor a4 = As4(ac, run);
            Tensor b4 = As4(In(b, run), run);
            if (na.SequenceEqual(nb))
            {
                op(r4, a4, b4);
                return result;
            }
            for (int i = 0; i < 4; i++)
                if (nb[i] != 1 && nb[i] != na[i])
                    throw new NotSupportedException($"binary op repeating [{string.Join(",", nb)}] over [{string.Join(",", na)}]");
            if (TryBinaryBroadcast(kind, r4, a4, b4, na, nb))
                return result;
            Tensor be = BroadcastsInKernels ? run.Keep(b4.Expand(Sizes4(na))) : Gathered(b4, Sizes4(na), run);
            op(r4, a4, be);
            return result;
        }

        /// <summary>A binary op (<paramref name="kind"/>: Add, Sub, Mul or Div) whose b repeats over a, in one kernel reading
        /// b in place; false (the repeated b is materialized first) where the backend has none for these operands.</summary>
        protected virtual bool TryBinaryBroadcast(GraphOp kind, Tensor result, Tensor a, Tensor b, long[] na, long[] nb) => false;

        /// <summary>ggml_sum_rows over a contiguous tensor: the sums of its innermost rows (executors with a kernel
        /// override it).</summary>
        protected virtual Tensor SumRows(Tensor x) => Ops.Sum(null, x, x.DimensionCount - 1);

        /// <summary>
        /// Each row of contiguous <paramref name="x"/> over max(|row|, eps), as ggml_l2_norm computes it. An unweighted RMS norm
        /// with eps^2 / n gave x / sqrt(|x|^2 + eps^2), the same only where eps is negligible: Inkling 2's clip runs it with
        /// eps = 22.6.
        /// </summary>
        /// <remarks>Built from the overridable pieces (<see cref="SumRows"/>, <see cref="Sqrt"/>, <see cref="TryBinaryBroadcast"/>),
        /// which here are the same ops as before (Ops.Sum over the rows, Ops.Pow 0.5, the division by the expanded norms), so an
        /// executor with kernels for them runs it on the device: the CUDA executor has no pow, and its host-side reductions and
        /// broadcasts would copy every KDA layer's q and k to the host (GLM-5.3 Flash's L2 norms).</remarks>
        protected virtual Tensor L2Norm(Tensor x, float eps)
        {
            long cols = x.Sizes[^1];
            using Tensor rows = x.View(x.ElementCount() / cols, cols);
            using Tensor squares = Ops.Mul(null, rows, rows);
            using Tensor sums = SumRows(squares);                                                              // [rows, 1]
            using Tensor norm = Sqrt(sums);
            Ops.Clamp(norm, norm, eps, float.MaxValue);
            var y = new Tensor(Allocator, DType.Float32, rows.Sizes);
            if (!TryBinaryBroadcast(GraphOp.Div, y, rows, norm, Ne(rows), Ne(norm)))
            {
                y.Dispose();
                using Tensor spread = norm.Expand(rows.Sizes);
                y = Ops.Div(null, rows, spread);
            }
            using (y)
                return y.View(x.Sizes);
        }

        /// <summary>
        /// <see cref="GraphOp.Conv2d"/> (ggml_conv_2d): <paramref name="kernel"/> ggml [KW, KH, IC, OC] (sizes [OC, IC, KH, KW], F32
        /// or F16) over <paramref name="x"/> ggml [W, H, IC, N] with zero padding, as an im2col and one product: a column per
        /// output pixel holds its KW x KH taps of every input channel (one strided copy per tap), times the kernel's rows. An
        /// F16 kernel reads x at F16, as ggml's im2col does. Returns ggml [OW, OH, OC, N] (sizes [N, OC, OH, OW]). A backend
        /// with a convolution kernel overrides it.
        /// </summary>
        protected virtual Tensor Conv2d(Tensor kernel, Tensor x, int s0, int s1, int p0, int p1, int d0, int d1, RunState run)
        {
            long[] kn = Ne(kernel), xn = Ne(x);
            long kw = kn[0], kh = kn[1], ic = kn[2], oc = kn[3];
            long w = xn[0], h = xn[1], n = xn[3];
            if (xn[2] != ic) throw new NotSupportedException($"a convolution of {ic} input channels over {xn[2]}");
            if (s0 < 1 || s1 < 1 || d0 < 1 || d1 < 1 || p0 < 0 || p1 < 0)
                throw new NotSupportedException("a convolution's strides and dilations are positive, its padding not negative");
            long ow = (w + 2 * p0 - d0 * (kw - 1) - 1) / s0 + 1, oh = (h + 2 * p1 - d1 * (kh - 1) - 1) / s1 + 1;
            if (ow <= 0 || oh <= 0) throw new NotSupportedException("a convolution with no output pixels");
            Tensor x4 = Contig(As4(x, run), run);
            if (x4.ElementType != DType.Float32) x4 = F32(x4, run.Owned);
            if (kernel.ElementType == DType.Float16)
            {
                using var half = new Tensor(Allocator, DType.Float16, x4.Sizes);
                CopyInto(half, x4);
                x4 = run.Keep(new Tensor(Allocator, DType.Float32, x4.Sizes));
                CopyInto(x4, half);
            }
            // The zero-padded input [N, IC, H + 2 p1, W + 2 p0].
            long ph = h + 2 * p1, pw = w + 2 * p0;
            Tensor padded = x4;
            if (p0 > 0 || p1 > 0)
            {
                padded = run.Keep(new Tensor(Allocator, DType.Float32, n, ic, ph, pw));
                Ops.Fill(padded, 0f);
                using Tensor rows = padded.Narrow(2, p1, h);
                using Tensor inner = rows.Narrow(3, p0, w);
                CopyInto(inner, x4);
            }
            // The columns [N, OH, OW, IC, KH, KW]: tap (i, j) of channel c at output pixel (y, x) is padded[c, y s1 + i d1, x s0 + j d0].
            long taps = ic * kh * kw;
            Tensor cols = run.Keep(new Tensor(Allocator, DType.Float32, n * oh * ow, taps));
            ReadOnlySpan<long> ps = padded.Strides;
            for (long i = 0; i < kh; i++)
                for (long j = 0; j < kw; j++)
                {
                    using var src = new Tensor(new[] { n, ic, oh, ow }, new[] { ps[0], ps[1], ps[2] * s1, ps[3] * s0 }, padded.Storage,
                        padded.StorageOffset + i * d1 * ps[2] + j * d0 * ps[3]);
                    using var dst = new Tensor(new[] { n, ic, oh, ow }, new[] { oh * ow * taps, kh * kw, ow * taps, taps }, cols.Storage,
                        cols.StorageOffset + i * kw + j);
                    CopyInto(dst, src);
                }
            Tensor k32 = Contig(kernel, run);
            if (k32.ElementType != DType.Float32) k32 = F32(k32, run.Owned);
            using Tensor weight = k32.View(oc, taps);
            using var product = new Tensor(Allocator, DType.Float32, n * oh * ow, oc);
            DenseProduct(product, cols, weight);
            using Tensor pixels = product.View(n, oh, ow, oc);
            using Tensor channelsFirst = pixels.Permute(0, 3, 1, 2);
            return Ops.NewContiguous(channelsFirst);
        }

        /// <summary><see cref="GraphOp.PadReflect1d"/> (ggml_pad_reflect_1d) over a contiguous <paramref name="x"/>: the innermost
        /// axis padded by <paramref name="p0"/> columns before and <paramref name="p1"/> after, mirrored about the edge columns
        /// (which are not repeated), one column copy each.</summary>
        protected virtual Tensor PadReflect1d(Tensor x, int p0, int p1)
        {
            int last = x.DimensionCount - 1;
            long width = x.Sizes[last];
            if (p0 < 0 || p1 < 0 || p0 >= width || p1 >= width)
                throw new NotSupportedException($"reflect padding of {p0} and {p1} columns needs a row wider than both ({width})");
            long[] sizes = x.Sizes.ToArray();
            sizes[last] = width + p0 + p1;
            var result = new Tensor(Allocator, x.ElementType, sizes);
            void Column(long to, long from)
            {
                using Tensor d = result.Narrow(last, to, 1);
                using Tensor s = x.Narrow(last, from, 1);
                CopyInto(d, s);
            }
            using (Tensor middle = result.Narrow(last, p0, width)) CopyInto(middle, x);
            for (int j = 1; j <= p0; j++) Column(p0 - j, j);
            for (int j = 1; j <= p1; j++) Column(p0 + width - 1 + j, width - 1 - j);
            return result;
        }

        /// <summary><paramref name="result"/> [n, m] = <paramref name="rows"/> [n, k] times the F32 <paramref name="weight"/>
        /// [m, k] transposed (contiguous operands): an unquantized weight's product. A backend with a faster kernel for some
        /// shapes overrides it.</summary>
        protected virtual void DenseProduct(Tensor result, Tensor rows, Tensor weight)
        {
            using Tensor wt = weight.Transpose();
            Ops.Addmm(result, 0, result, 1f, rows, wt);
        }

        /// <summary><see cref="DenseProduct(Tensor, Tensor, Tensor)"/> where the program allows half operands with F32 accumulation
        /// (<see cref="GraphProductPrecision.F16Operands"/>): a backend whose GEMM rounds its operands to half without a
        /// conversion pass overrides it; the default is the exact product.</summary>
        protected virtual void DenseProduct(Tensor result, Tensor rows, Tensor weight, bool halfOperands)
            => DenseProduct(result, rows, weight);

        /// <summary>Whether the executor queued a write to a node's tensor that it finishes later (<see cref="BeforeRead"/>):
        /// then every op's sources pass through <see cref="BeforeRead"/> first.</summary>
        protected bool PendingWrites { get; set; }

        /// <summary>An op is about to read <paramref name="t"/> (called while <see cref="PendingWrites"/> is set): an executor
        /// that left a write to it for later (a doorbell's host sum, joined after the work that does not need it) finishes
        /// it now.</summary>
        protected virtual void BeforeRead(Tensor t) { }

        /// <summary>The run's outputs are about to be read: every write left for later is finished (or, while
        /// <see cref="PendingWrites"/> stays set, finished as <see cref="BeforeRead"/> meets it).</summary>
        protected virtual void FinishWrites() { }

        /// <summary>A run (one step's program) begins: an executor drops what it cached for the previous one.</summary>
        protected virtual void BeginRun() { }

        /// <summary>A run ended (its outputs read, or its failure on its way out): an executor drops the writes it left for
        /// later that nothing read.</summary>
        protected virtual void EndRun() { }

        /// <summary>The executor's weight products (<see cref="QuantizedMatMul"/>, <see cref="QuantizedMatMulRows"/>) finish
        /// writes left for later to their rows themselves: a product's contiguous rows reach them without
        /// <see cref="BeforeRead"/> (a product that quantizes its rows may compute them in the same pass).</summary>
        protected virtual bool ProductsFinishDeferredRows => false;

        /// <summary>A region of <paramref name="kind"/> whose kernel (<see cref="TryFused"/>) finishes writes left for later to
        /// its inputs itself: its contiguous inputs reach it without <see cref="BeforeRead"/> (its ops, if it declines, read
        /// them as any op does).</summary>
        protected virtual bool RegionFinishesDeferredInputs(GraphFusion kind) => false;



        /// <summary>The gather indices of <see cref="Gathered"/> by shape, on the device once (the first run, never inside a
        /// recording: a recorded step reads the copy its recording bound).</summary>
        private readonly Dictionary<string, Tensor> _gatherIndices = new();

        /// <summary><paramref name="b4"/> repeated to <paramref name="sizes"/> as a contiguous tensor: the rows
        /// of its longest unrepeated suffix gathered by index (one kernel on any backend).</summary>
        private Tensor Gathered(Tensor b4, long[] sizes, RunState run)
        {
            int k = 4;
            long width = 1;
            while (k > 0 && b4.Sizes[k - 1] == sizes[k - 1]) { width *= sizes[k - 1]; k--; }
            long outer = 1, bOuter = 1;
            for (int i = 0; i < k; i++) { outer *= sizes[i]; bOuter *= b4.Sizes[i]; }
            Tensor rows = run.Keep(Contig(b4, run).View(bOuter, width));
            string key = $"{string.Join(",", b4.Sizes.ToArray())}>{string.Join(",", sizes)}";
            Tensor cached;
            lock (_gatherIndices)
                if (!_gatherIndices.TryGetValue(key, out cached))
                    _gatherIndices[key] = cached = GatherIndex(b4, sizes, k, outer);
            Tensor gathered = run.Keep(Ops.IndexSelect(null, rows, cached));
            return run.Keep(gathered.View(sizes));
        }

        private Tensor GatherIndex(Tensor b4, long[] sizes, int k, long outer)
        {
            var index = new int[outer];
            var at = new long[Math.Max(1, k)];
            for (long o = 0; o < outer; o++)
            {
                long bo = 0;
                for (int i = 0; i < k; i++) bo = bo * b4.Sizes[i] + (b4.Sizes[i] == 1 ? 0 : at[i]);
                index[o] = checked((int)bo);
                for (int i = k - 1; i >= 0; i--)
                {
                    if (++at[i] < sizes[i]) break;
                    at[i] = 0;
                }
            }
            return NewIntTensor(index, new long[] { outer });
        }

        /// <summary>log(1 + exp(x)) as max(x, 0) + log(1 + exp(-|x|)) (no overflow).</summary>
        /// <summary>ggml_sqrt, elementwise (executors with a kernel of their own override it).</summary>
        protected virtual Tensor Sqrt(Tensor x) => Ops.Pow(null, x, 0.5f);

        protected virtual Tensor Softplus(Tensor x)
        {
            using Tensor abs = Ops.Abs(null, x);
            using Tensor neg = Ops.Neg(null, abs);
            using Tensor e = Ops.Exp(null, neg);
            using Tensor e1 = Ops.Add(null, e, 1f);
            using Tensor log = Ops.Log(null, e1);
            using Tensor pos = Ops.Relu(null, x);
            return Ops.Add(null, pos, log);
        }

        /// <summary>rms_norm(x) * weight as one kernel (the weight a vector over x's rows).</summary>
        private readonly Dictionary<(long, float), Tensor> _constants = new();

        /// <summary>A device vector of <paramref name="length"/> copies of <paramref name="value"/> (kept for the executor's life).</summary>
        private Tensor Constant(long length, float value)
        {
            if (_constants.TryGetValue((length, value), out Tensor t)) return t;
            t = new Tensor(Allocator, DType.Float32, length);
            Ops.Fill(t, value);
            _constants[(length, value)] = t;
            return t;
        }

        private Value WeightedNorm(Tensor x0, float eps, Tensor weight, RunState run)
        {
            Tensor x = Contig(x0, run);
            long cols = x.Sizes[^1];
            if (weight.ElementCount() != cols)
            {
                Tensor plain = run.Keep(RowNorm(x, eps, run));
                return new Value { Tensor = run.Keep(Binary(plain, weight, run, (r, a, b) => Ops.Mul(r, a, b), GraphOp.Mul)) };
            }
            using Tensor rows = x.View(x.ElementCount() / cols, cols);
            using Tensor gamma = Contig(weight, run).View(cols);
            using Tensor normed = Ops.RMSNorm(null, rows, gamma, null, eps);
            return new Value { Tensor = run.Keep(normed.View(x.Sizes)) };
        }

        private Tensor RowNorm(Tensor x, float eps, RunState run)
        {
            Tensor c = Contig(x, run);
            long cols = c.Sizes[^1];
            using Tensor rows = c.View(c.ElementCount() / cols, cols);
            using Tensor normed = Ops.RMSNorm(null, rows, null, null, eps);
            return normed.View(c.Sizes);
        }

        /// <summary>ggml_mul_mat(a, b) = b · aᵀ: [a.ne1, b.ne1, b.ne2, b.ne3], a repeating over b's batches.</summary>
        private Tensor MatMul(Value a, int bNode, Tensor b, RunState run, bool alone = false, bool halfOperands = false)
        {
            long[] nb = Ne(b);
            if (a.Weight != null)
            {
                IGraphWeight w = a.Weight;
                if (nb[0] != w.Ne0) throw new NotSupportedException($"product of a {w.Ne0}-wide weight with {nb[0]}-wide rows");
                // Strided rows are copied first: a read the executor's product does not finish itself (ProductsFinishDeferredRows).
                if (PendingWrites && !b.IsContiguous()) BeforeRead(b);
                if (alone && (a.FirstRow != 0 || a.Rows != w.Ne1) && !run.Products.ContainsKey((w, bNode)))
                {
                    Tensor rows = Contig(b, run);
                    using Tensor x2 = rows.View(rows.ElementCount() / w.Ne0, w.Ne0);
                    if (ProductRows(w, x2, a.FirstRow, a.Rows) is { } own)
                    {
                        run.Keep(own);
                        return run.Keep(own.View(Sizes(stackalloc long[] { a.Rows, nb[1], nb[2], nb[3] })));
                    }
                }
                if (!run.Products.TryGetValue((w, bNode), out Tensor full))
                {
                    Tensor rows = Contig(b, run);
                    using Tensor x2 = rows.View(rows.ElementCount() / w.Ne0, w.Ne0);
                    full = Product(w, x2);
                    run.Products[(w, bNode)] = full;
                }
                Tensor y = full;
                if (a.FirstRow != 0 || a.Rows != w.Ne1)
                {
                    Tensor block = run.Keep(full.Narrow(1, a.FirstRow, a.Rows));
                    // A row block of a packed weight's product: a strided view where kernels read them.
                    if (ProductRowBlocksAsViews(nb[1]) && nb[2] * nb[3] == 1) return block;
                    y = run.Keep(Ops.NewContiguous(block));
                }
                return run.Keep(y.View(Sizes(stackalloc long[] { a.Rows, nb[1], nb[2], nb[3] })));
            }

            Tensor at = a.Tensor;
            long[] na = Ne(at);
            if (na[0] != nb[0]) throw new NotSupportedException($"mul_mat of [{string.Join(",", na)}] with [{string.Join(",", nb)}]");
            long m = na[1], n = nb[1], kd = na[0], batches = nb[2] * nb[3];
            Tensor ac = Contig(F32(at, run.Owned), run), bc = Contig(F32(b, run.Owned), run);
            if (na[2] * na[3] == 1 && batches == 1)
            {
                using Tensor a2 = ac.View(m, kd);
                using Tensor b2 = bc.View(n, kd);
                var r2 = run.Keep(new Tensor(Allocator, DType.Float32, n, m));
                if (halfOperands) DenseProduct(r2, b2, a2, halfOperands: true);
                else DenseProduct(r2, b2, a2);
                return run.Keep(r2.View(Sizes(stackalloc long[] { m, n, 1, 1 })));
            }
            Tensor a3 = run.Keep(ac.View(na[2] * na[3], m, kd));
            if (na[2] * na[3] != batches)
            {
                if (nb[2] % na[2] != 0 || nb[3] % na[3] != 0) throw new NotSupportedException("mul_mat batches that do not repeat");
                long r2 = nb[2] / na[2], r3 = nb[3] / na[3];
                using Tensor a6 = ac.View(na[3], 1, na[2], 1, m, kd);
                using Tensor e = a6.Expand(na[3], r3, na[2], r2, m, kd);
                Tensor c = run.Keep(Ops.NewContiguous(e));
                a3 = run.Keep(c.View(batches, m, kd));
            }
            using Tensor b3 = bc.View(batches, n, kd);
            using Tensor a3t = a3.Transpose(1, 2);
            var result = run.Keep(new Tensor(Allocator, DType.Float32, batches, n, m));
            Ops.AddmmBatch(result, 0, result, 1f, b3, a3t);
            return run.Keep(result.View(Sizes(stackalloc long[] { m, n, nb[2], nb[3] })));
        }

        /// <summary>
        /// A weight in <paramref name="groups"/> groups of <paramref name="groupRows"/> rows times x [inputs, columns, groups] (ggml
        /// extents; any strides): group g's rows [g groupRows, (g + 1) groupRows) times x's columns of group g, into a contiguous
        /// [groupRows, columns, groups] (sizes [groups, columns, groupRows]). Each group's product is the product of its row block
        /// over its columns alone (<see cref="QuantizedMatMulRows"/>, else the executor's whole product sliced), so the values
        /// are those of the groups as weights of their own. <paramref name="exactRows"/>: the program asked each column's value
        /// to be its own whatever the columns beside it (<see cref="GraphProductPrecision.ExactRows"/>). An executor with a
        /// faster way overrides it.
        /// </summary>
        protected virtual Tensor GroupedWeightProduct(IGraphWeight weight, long groupRows, long groups, Tensor x, RunState run, bool exactRows)
        {
            long k = weight.Ne0, columns = Ne(x)[1];
            if (PendingWrites && !x.IsContiguous()) BeforeRead(x);
            using Tensor xc = Contig(x, run).View(groups, columns, k);
            var y = new Tensor(Allocator, DType.Float32, groups, columns, groupRows);
            for (long g = 0; g < groups; g++)
            {
                using Tensor xg = xc.Narrow(0, g, 1);
                using Tensor x2 = xg.View(columns, k);
                Tensor own = QuantizedMatMulRows(weight, x2, g * groupRows, groupRows);
                Tensor block = own ?? QuantizedMatMul(weight, x2);
                try
                {
                    using Tensor rows = own != null ? block.CopyRef() : block.Narrow(1, g * groupRows, groupRows);
                    using Tensor yg = y.Narrow(0, g, 1);
                    using Tensor y2 = yg.View(columns, groupRows);
                    CopyInto(y2, rows);
                }
                finally
                {
                    block.Dispose();
                }
            }
            return y;
        }

        /// <summary>A block of a quantized weight's rows (a packed projection split by a view).</summary>
        private static Value WeightRows(Value w, long[] ip)
        {
            IGraphWeight weight = w.Weight;
            long rowBytes = weight.Bytes / (weight.Ne1 * weight.Ne2);
            long ne0 = ip[1], rows = ip[0] > 1 ? ip[2] : 1, offset = ip[8];
            if (ne0 != weight.Ne0 || (ip[0] > 1 && ip[5] != rowBytes) || offset % rowBytes != 0 || ip[0] > 2)
                throw new NotSupportedException("a view of a quantized weight that is not a block of whole rows");
            return new Value { Weight = weight, FirstRow = w.FirstRow + offset / rowBytes, Rows = rows };
        }

        /// <summary>Rows [<paramref name="firstRow"/>, + <paramref name="rows"/>) of <paramref name="weight"/> · x, the block
        /// alone ([x rows, rows] F32), with each value the whole product's bit for bit; null where this executor computes the
        /// whole product instead (then the block is a slice of it).</summary>
        protected virtual Tensor QuantizedMatMulRows(IGraphWeight weight, Tensor x, long firstRow, long rows) => null;

        /// <summary>
        /// A float weight's product at <see cref="GraphProductPrecision.ExactRows"/>: <paramref name="weight"/> (a weight or a
        /// tensor [outputs, inputs]) times the columns <paramref name="x"/> [.., inputs], every output reduced in one order that does
        /// not depend on how many columns run together; null (the default) takes the executor's usual product.
        /// </summary>
        protected virtual Tensor ExactRowsProduct(Value weight, Tensor x, RunState run) => null;

        /// <summary>ggml_mul_mat_id(as, b, ids): [as.ne1, K, rows], row (j, t) = expert ids[t, j] · b[t, j or 0].</summary>
        private Tensor MatMulId(Value experts, Tensor b, Value ids, RunState run, bool mayReduceSorted)
        {
            if (experts.Weight is not IGraphExpertWeights set) throw new NotSupportedException("mul_mat_id over weights that are not stacked experts");
            long[] nb = Ne(b);
            long[] nid = Ids(ids);
            int k = (int)nid[0], rows = (int)nid[1];
            // An executor that reads the routes on the device runs them there (nothing read back: the ids may be a device top-K).
            if (ids.Ints == null && TryDeviceMatMulId(set, b, ids.Tensor, k, rows, run, mayReduceSorted) is { } onDevice)
                return onDevice;
            if (nb[2] != rows || (nb[1] != 1 && nb[1] != k)) throw new NotSupportedException("mul_mat_id input rows");
            int stacked = (int)set.Ne2;
            bool reuse = ReusesExpertRoutePlans && rows >= 32;
            using ExpertRoutePlan temporary = reuse ? null : new ExpertRoutePlan(this, ids.Tensor, Ints(ids), stacked, rows * k);
            ExpertRoutePlan plan = temporary;
            if (reuse)
            {
                plan = run.ExpertRoutes;
                if (plan == null || !plan.Matches(ids.Tensor, stacked))
                {
                    run.ClearExpertRoutes();
                    run.ExpertRoutes = plan = new ExpertRoutePlan(this, ids.Tensor, Ints(ids), stacked, rows * k);
                }
            }
            Tensor bc = Contig(b, run);
            using Tensor b2 = bc.View(nb[1] * rows, nb[0]);
            Tensor sorted = run.Keep(ExpertProducts(set, plan.Gather(b, b2, nb[1] == 1 ? k : 1), plan.Offsets, run));
            Tensor flat = RestoreExpertProductRows(sorted, plan.Order, mayReduceSorted);
            if (!ReferenceEquals(flat, sorted)) run.Keep(flat);
            return flat.View(rows, k, set.Ne1);
        }

        /// <summary>Restore an expert-sorted product to token and route order. A backend may defer the gather for a
        /// following weighted reduction; every other reader must see the restored product.</summary>
        protected virtual Tensor RestoreExpertProductRows(Tensor sorted, Tensor order, bool mayReduceSorted)
            => Ops.IndexSelect(null, sorted, order);

        /// <summary>A stable partition by expert. Gate and up can also share the gathered rows when their input is the same.</summary>
        internal sealed class ExpertRoutePlan : IDisposable
        {
            private readonly TensorGraphExecutor _executor;
            private readonly Tensor _ids;
            private readonly int[] _sortedRoutes;
            private Tensor _source, _gathered;

            internal readonly int[] Offsets;
            internal readonly Tensor Order;

            internal ExpertRoutePlan(TensorGraphExecutor executor, Tensor ids, int[] selected, int experts, int routes)
            {
                _executor = executor;
                _ids = ids;
                Offsets = new int[experts + 1];
                for (int route = 0; route < routes; route++) Offsets[selected[route] + 1]++;
                for (int e = 0; e < experts; e++) Offsets[e + 1] += Offsets[e];
                var next = (int[])Offsets.Clone();
                var inverse = new int[routes];
                _sortedRoutes = new int[routes];
                for (int route = 0; route < routes; route++)
                {
                    int at = next[selected[route]]++;
                    _sortedRoutes[at] = route;
                    inverse[route] = at;
                }
                Order = _executor.NewIntTensor(inverse, new long[] { routes });
            }

            internal bool Matches(Tensor ids, int experts) => ReferenceEquals(_ids, ids) && Offsets.Length == experts + 1;

            internal Tensor Gather(Tensor source, Tensor input, int routesPerInputRow)
            {
                if (ReferenceEquals(_source, source)) return _gathered;
                _gathered?.Dispose();
                _gathered = null;
                _source = null;
                int[] indices = _sortedRoutes;
                if (routesPerInputRow != 1)
                {
                    indices = new int[_sortedRoutes.Length];
                    for (int i = 0; i < indices.Length; i++) indices[i] = _sortedRoutes[i] / routesPerInputRow;
                }
                using Tensor index = _executor.NewIntTensor(indices, new long[] { indices.Length });
                _gathered = Ops.IndexSelect(null, input, index);
                _source = source;
                return _gathered;
            }

            public void Dispose()
            {
                _gathered?.Dispose();
                Order.Dispose();
            }
        }

        protected virtual bool ReusesExpertRoutePlans => false;

        private static long[] Ids(Value v) => Ne(v.Tensor);

        /// <summary>
        /// A <see cref="GraphOp.MulMatId"/> with its routes read on the device: b [ne0, 1 or k, rows], ids [k, rows] (I32, the
        /// routes' experts); returns [ne1, k, rows] (row r's route j: b's row r (column 0, or j) times expert ids[j, r]), or null
        /// for the default, which reads the routes back, sorts them by expert and runs each expert's run of rows.
        /// </summary>
        protected virtual Tensor TryDeviceMatMulId(IGraphExpertWeights set, Tensor b, Tensor ids, int k, int rows, RunState run) => null;

        /// <summary>The device route can retain a private expert-ordered result for an immediately following weighted
        /// reduction. Existing device implementations retain their public route-ordered result through the older hook.</summary>
        protected virtual Tensor TryDeviceMatMulId(IGraphExpertWeights set, Tensor b, Tensor ids, int k, int rows, RunState run,
            bool mayReduceSorted) => TryDeviceMatMulId(set, b, ids, k, rows, run);

        /// <summary>
        /// The routed experts' products of a <see cref="GraphOp.MulMatId"/>: <paramref name="rows"/> [routes, Ne0] sorted by
        /// expert, expert e's run being rows [offsets[e], offsets[e + 1]); returns [routes, Ne1] in the same order. Default: each
        /// expert's run through <see cref="ExpertMatMul"/> on its own. An executor with a batched kernel runs them together.
        /// </summary>
        protected virtual Tensor ExpertProducts(IGraphExpertWeights set, Tensor rows, int[] offsets, RunState run)
        {
            var pieces = new List<Tensor>();
            for (int e = 0; e + 1 < offsets.Length; e++)
            {
                int count = offsets[e + 1] - offsets[e];
                if (count == 0) continue;
                using Tensor slice = rows.Narrow(0, offsets[e], count);
                pieces.Add(run.Keep(ExpertProduct(set, e, Contig(slice, run))));
            }
            return pieces.Count == 1 ? pieces[0] : run.Keep(Ops.Concat(null, 0, pieces.ToArray()));
        }

        /// <summary>
        /// <see cref="GraphOp.MoeHostExperts"/> on any tensor executor: x [rows, hidden], the router's top-K ids and
        /// weights ([rows, K]). The routes whose expert the layer's tier keeps on this device run here, each selected
        /// expert once over its rows; the model's <see cref="IGraphExpertHost"/> computes the rest on the host. A step
        /// the host streams (a prompt chunk) runs every route here, the experts outside the tier read in for it and
        /// dropped after. Returns the weighted sum [rows, hidden].
        /// </summary>
        /// <param name="activation">0: silu(gate) * up; 2: gelu_tanh(gate) * up; 3: relu(up)^2, one projection (Nemotron-H:
        /// the gate source names the up stack, as the up source does); 4: silu(gate) * up after DeepSeek V4.1's clamps at
        /// <paramref name="clampLimit"/>; 5: relu(limit tanh(up / limit))^2, one projection as at 3 (Mistral 5) (the op's ip[1]).</param>
        /// <param name="clampLimit">Activation 4: the gate is clamped to (-inf, limit], the up product to [-limit, limit]; activation 5: the
        /// bound of the up product (the op's fp[1]).</param>
        /// <param name="fusedGateUp">The gate stack is one fused [gate | up] stack, gate the first half of each expert's rows
        /// (the op's ip[2]; its up source names the same stack).</param>
        /// <param name="upScales">Activation 3 with the op's ip[3] set: each route's scale of its up product, applied before the
        /// square ([1, K, rows], srcs[6]; one value an expert, the NVFP4 experts' outer scale).</param>
        /// <summary>The widest step the route-tail skip applies to: a decode step or a verify window (GGML's tiers' bound).</summary>
        protected const int TailSkipMaxRows = 8;

        /// <summary>GPT-OSS's experts (<see cref="GraphOp.MoeHostExperts"/> at activation 1 with Ip[4] set): the gate, up and down
        /// stacks' per-expert biases (F32 sizes [experts, n_ff], [experts, n_ff], [experts, hidden]) and the clamped SwiGLU's
        /// alpha and limit (<see cref="GraphOp.SwigluOai"/>).</summary>
        protected sealed record ExpertBiases(Tensor Gate, Tensor Up, Tensor Down, float Alpha, float Limit);

        protected virtual Tensor HostExperts(Tensor x, Value selected, Value weightValue, Value gateValue, Value upValue, Value downValue,
            int layer, RunState run, int activation = 0, bool fusedGateUp = false, Value upScales = default, ExpertBiases biases = null,
            float clampLimit = 0f)
        {
            if ((activation == 1) != (biases != null))
                throw new NotSupportedException("host experts take the clamped SwiGLU (activation 1) with the experts' biases only");
            if (activation == 4 && (!(clampLimit > 0f) || fusedGateUp))
                throw new NotSupportedException("host experts take DeepSeek's clamped SwiGLU (activation 4) at a limit > 0 over separate gate and up stacks");
            if (activation == 5 && !(clampLimit > 0f))
                throw new NotSupportedException("host experts take relu(limit tanh(up / limit))^2 (activation 5) at a limit > 0");
            bool one = activation is 3 or 5;   // one projection, squared
            if (gateValue.Weight is not IGraphHostedExperts gate || upValue.Weight is not IGraphExpertWeights up
                || downValue.Weight is not IGraphExpertWeights down)
                throw new NotSupportedException("host experts need the model's expert host on their stacks");
            IGraphExpertHost host = gate.Host;
            // ggml's order: x [hidden, rows] (a decode step's single row arrives as [hidden]), ids [K, rows].
            int hidden = (int)Ne(x)[0];
            int[] ids = Ints(selected);
            long[] nid = Ids(selected);
            int k = (int)nid[0], rows = (int)nid[1], routes = k * rows;
            Tensor xc = run.Keep(Contig(x, run).View(rows, hidden));
            float[] weights = weightValue.Floats ?? Contig(weightValue.Tensor, run).GetElementsAsFloat(routes);
            float[] scales = upScales.Floats ?? (upScales.Tensor != null ? Contig(upScales.Tensor, run).GetElementsAsFloat(routes) : null);
            if (scales != null && !one)
                throw new NotSupportedException("host experts take per-route up scales with the one-projection relu(up)^2 activation only");
            host.Record(layer, ids, GraphExpertAdapt.Weight(rows));

            bool stream = host.StreamsStep(layer, rows);
            var here = new byte[routes];   // 1: the route runs on this device
            bool anyDevice = false;
            for (int i = 0; i < routes; i++)
            {
                here[i] = stream || host.IsResident(layer, ids[i]) ? (byte)1 : (byte)0;
                anyDevice |= here[i] != 0;
            }
            // The host's routes, less those the route-tail skip leaves out (a row's route at the rank or lower, decided for each
            // row alone, so a row's sum never depends on what the other rows route; an expert no row routes higher is not read):
            // decode steps and verify windows only (TailSkipMaxRows, as GGML's tiers apply it; never a prompt chunk), and
            // not the one-projection experts (Nemotron-H's, Mistral 5's): GGML keeps no tier for them, so it computes every
            // route, and Strata's rank 7 of 10 was measured on the gated models' top 8 to 10 (of Super VL's 22 routes a
            // token it had left 15 out: NLL 2.210 on direct CUDA against 2.117 on ggml_cuda and 2.120 on the CPU).
            var skip = (byte[])here.Clone();
            int tail = stream || rows > TailSkipMaxRows || one ? 0 : host.TailSkipRank(layer);
            if (tail > 0)
                for (int i = 0; i < routes; i++)
                    if (skip[i] == 0 && ids[i] >= 0 && i % k >= tail) skip[i] = 1;
            bool anyHost = false;
            for (int i = 0; i < routes; i++) anyHost |= skip[i] == 0 && ids[i] >= 0;

            // The returned tensor is the caller's to keep (V keeps it); the pieces summed into it are this run's.
            Tensor device = anyDevice ? DeviceExperts(xc, ids, weights, here, k, gate, up, down, host, layer, stream, run, activation, fusedGateUp, scales, biases, clampLimit) : null;
            if (!anyHost)
            {
                if (device != null) return device;
                var zeros = new Tensor(Allocator, DType.Float32, rows, hidden);   // every route left out
                Ops.Fill(zeros, 0f);
                return zeros;
            }
            float[] xs = xc.GetElementsAsFloat(rows * hidden);
            var output = new float[(long)rows * hidden];
            if (one ? !host.ComputeReluSquared(layer, xs, ids, weights, scales, skip, rows, output, activation == 5 ? clampLimit : 0f)
                : activation == 1 ? !host.ComputeOai(layer, xs, ids, weights, skip, rows, output, biases.Alpha, biases.Limit)
                : activation == 4 ? !host.ComputeClamped(layer, xs, ids, weights, skip, rows, output, clampLimit)
                : !host.Compute(layer, xs, ids, weights, skip, rows, output))
                throw new NotSupportedException($"layer {layer}: the host's expert kernels do not cover these experts");
            var fromHost = new Tensor(Allocator, DType.Float32, rows, hidden);
            fromHost.SetElementsAsFloat(output);
            if (device == null)
                return fromHost;
            return Ops.Add(null, run.Keep(device), run.Keep(fromHost));
        }

        /// <summary>The device's routes of <see cref="HostExperts"/>: each expert once over the rows routed to it,
        /// weighted, then every row's routes summed (a host route reads a zero row).</summary>
        private Tensor DeviceExperts(Tensor x, int[] ids, float[] weights, byte[] onDevice, int k, IGraphExpertWeights gate,
            IGraphExpertWeights up, IGraphExpertWeights down, IGraphExpertHost host, int layer, bool stream, RunState run,
            int activation = 0, bool fusedGateUp = false, float[] upScales = null, ExpertBiases biases = null, float clampLimit = 0f)
        {
            // Expert e's bias row of a stack's biases ([experts, width]) added to its rows' products [n, width].
            Tensor Biased(Tensor product, Tensor table, int e)
            {
                if (table == null) return product;
                Tensor row = run.Keep(table.Narrow(0, e, 1));
                return run.Keep(Binary(product, row, run, (r, a, b) => Ops.Add(r, a, b), GraphOp.Add));
            }
            int rows = (int)x.Sizes[0], hidden = (int)x.Sizes[1], routes = ids.Length;
            var byExpert = new List<int>[gate.Ne2];
            for (int i = 0; i < routes; i++)
                if (onDevice[i] != 0) (byExpert[ids[i]] ??= new List<int>()).Add(i);
            var pieces = new List<Tensor>();
            var position = new int[routes];
            int at = 0;
            for (int e = 0; e < byExpert.Length; e++)
            {
                List<int> list = byExpert[e];
                if (list == null) continue;
                var sourceRows = new int[list.Count];
                var routeWeights = new float[list.Count];
                for (int j = 0; j < list.Count; j++)
                {
                    sourceRows[j] = list[j] / k;
                    routeWeights[j] = weights[list[j]];
                    position[list[j]] = at + j;
                }
                at += list.Count;
                Tensor xs = run.Keep(Ops.IndexSelect(null, x, IntTensor(sourceRows, new long[] { sourceRows.Length }, run)));
                Tensor g = null, u, act = null;
                if (activation is 3 or 5)
                {
                    // relu(s u)^2 over the one projection (the gate source names the up stack), s the expert's up scale; at activation 5
                    // of limit tanh(s u / limit).
                    u = run.Keep(ExpertProduct(gate, e, xs));
                    if (upScales != null) u = run.Keep(Ops.Mul(null, u, upScales[list[0]]));
                    if (activation == 5)
                        u = run.Keep(Ops.Mul(null, run.Keep(Ops.Tanh(null, run.Keep(Ops.Mul(null, u, 1f / clampLimit)))), clampLimit));
                    Tensor r = run.Keep(Ops.Relu(null, u));
                    act = run.Keep(Ops.Mul(null, r, r));
                }
                else if (fusedGateUp)
                {
                    // One product over the fused stack: [n, 2 ff], gate the first half.
                    Tensor gu = run.Keep(ExpertProduct(gate, e, xs));
                    long ff = gu.Sizes[1] / 2;
                    g = run.Keep(Ops.NewContiguous(run.Keep(gu.Narrow(1, 0, ff))));
                    u = run.Keep(Ops.NewContiguous(run.Keep(gu.Narrow(1, ff, ff))));
                }
                else
                {
                    g = Biased(run.Keep(ExpertProduct(gate, e, xs)), biases?.Gate, e);
                    u = Biased(run.Keep(ExpertProduct(up, e, xs)), biases?.Up, e);
                    if (activation == 4)
                    {
                        // DeepSeek V4.1's clamps (the device layers' GraphOp.Clamp pair), then silu(gate) * up.
                        g = run.Keep(Ops.Clamp(null, g, float.NegativeInfinity, clampLimit));
                        u = run.Keep(Ops.Clamp(null, u, -clampLimit, clampLimit));
                    }
                }
                act ??= run.Keep(activation == 1 ? SwigluOai(g, u, biases.Alpha, biases.Limit, run)
                    : activation == 2 ? Ops.GELUMul(null, g, u) : Ops.SiLUMul(null, g, u));
                Tensor d = Biased(run.Keep(ExpertProduct(down, e, act)), biases?.Down, e);
                var w = run.Keep(new Tensor(Allocator, DType.Float32, list.Count, 1));
                w.SetElementsAsFloat(routeWeights);
                pieces.Add(run.Keep(Binary(d, w, run, (r, a, b) => Ops.Mul(r, a, b), GraphOp.Mul)));
                if (stream && !host.IsResident(layer, e))
                {
                    ReleaseStreamedExpert(gate.Expert(e));
                    if (!fusedGateUp && activation is not (3 or 5)) ReleaseStreamedExpert(up.Expert(e));
                    ReleaseStreamedExpert(down.Expert(e));
                }
            }
            // A host route reads the zero row past the device's pieces.
            Tensor zero = run.Keep(new Tensor(Allocator, DType.Float32, 1, hidden));
            Ops.Fill(zero, 0f);
            pieces.Add(zero);
            for (int i = 0; i < routes; i++)
                if (onDevice[i] == 0) position[i] = at;
            Tensor all = pieces.Count == 1 ? pieces[0] : run.Keep(Ops.Concat(null, 0, pieces.ToArray()));
            Tensor byRoute = run.Keep(Ops.IndexSelect(null, all, IntTensor(position, new long[] { routes }, run)));   // [rows * K, hidden]
            using Tensor perRow = byRoute.View(rows, k, hidden);
            Tensor summed = run.Keep(Ops.Sum(null, perRow, 1));                                                   // [rows, 1, hidden]
            return summed.View(rows, hidden);
        }

        /// <summary>ggml_view_Nd: ip = nd, ne0..ne3, nb1..nb3, offset (bytes).</summary>
        private static Tensor View(Tensor src, long[] ip)
        {
            int nd = (int)ip[0];
            long elem = src.ElementType.Size();
            var ne = new long[] { ip[1], nd > 1 ? ip[2] : 1, nd > 2 ? ip[3] : 1, nd > 3 ? ip[4] : 1 };
            long nb1 = nd > 1 ? ip[5] : elem * ne[0];
            long nb2 = nd > 2 ? ip[6] : nb1 * ne[1];
            long nb3 = nd > 3 ? ip[7] : nb2 * ne[2];
            long[] nb = { elem, nb1, nb2, nb3 };
            if (ip[8] % elem != 0 || nb.Any(b => b % elem != 0))
                throw new NotSupportedException("a view that does not land on whole elements");
            var sizes = new long[4];
            var strides = new long[4];
            for (int i = 0; i < 4; i++)
            {
                sizes[i] = ne[3 - i];
                strides[i] = nb[3 - i] / elem;
            }
            return Checked(new Tensor(sizes, strides, src.Storage, src.StorageOffset + ip[8] / elem), "view");
        }

        /// <summary>
        /// <paramref name="t"/> [rows, width] (rows a pitch apart, each contiguous) as <paramref name="sizes"/> [rows, ...]
        /// whose inner extents split a row: a view of the same bytes. Null for any other shape.
        /// </summary>
        private static Tensor RowsReshaped(Tensor t, long[] sizes)
        {
            if (t.DimensionCount != 2 || t.Strides[1] != 1 || sizes.Length < 2 || sizes[0] != t.Sizes[0] || t.Sizes[0] < 2)
                return null;
            var strides = new long[sizes.Length];
            long inner = 1;
            for (int i = sizes.Length - 1; i >= 1; i--)
            {
                strides[i] = inner;
                inner *= sizes[i];
            }
            if (inner != t.Sizes[1]) return null;
            strides[0] = t.Strides[0];
            return Checked(new Tensor(sizes, strides, t.Storage, t.StorageOffset), "reshape");
        }

        /// <summary>A view must stay inside its storage: kernels write through views (cache rows, state
        /// copies), and a view past the end would corrupt memory instead of failing.</summary>
        private static Tensor Checked(Tensor view, string what)
        {
            long last = view.StorageOffset;
            for (int i = 0; i < view.DimensionCount; i++)
            {
                if (view.Sizes[i] == 0) return view;
                last += (view.Sizes[i] - 1) * view.Strides[i];
            }
            if (view.StorageOffset < 0 || last >= view.Storage.ElementCount)
            {
                long count = view.Storage.ElementCount;
                view.Dispose();
                throw new InvalidOperationException(
                    $"a {what} reaches element {last} of a {count}-element storage (offset {view.StorageOffset})");
            }
            return view;
        }

        /// <summary>ggml_permute(a0..a3): source axis i becomes axis a_i.</summary>
        private static Tensor Permute(Tensor x4, int a0, int a1, int a2, int a3)
        {
            int[] axes = { a0, a1, a2, a3 };
            var perm = new int[4];
            for (int i = 0; i < 4; i++) perm[3 - axes[i]] = 3 - i;
            return x4.Permute(perm);
        }

        private Tensor Same(Tensor src, Tensor like, RunState run)
        {
            if (src.Sizes.SequenceEqual(like.Sizes)) return src;
            if (src.ElementCount() != like.ElementCount()) throw new NotSupportedException("a copy between different element counts");
            // Leading unit extents only (a 4-D view of a 2-D box): the same strided elements, viewed without a copy. Made
            // contiguous first, a conv window's update ran a pitched copy of 6144 rows of 3 floats per layer on CUDA.
            int lead = 0;
            while (src.DimensionCount - lead > like.DimensionCount && src.Sizes[lead] == 1) lead++;
            if (lead > 0 && src.Sizes.Slice(lead).SequenceEqual(like.Sizes))
                return run.Keep(new Tensor(src.Sizes.Slice(lead).ToArray(), src.Strides.Slice(lead).ToArray(), src.Storage, src.StorageOffset));
            return run.Keep(Contig(src, run).View(like.Sizes));
        }

        /// <summary>ggml_set_rows(dst, src, ids): dst row ids[i] (along ne1) takes src row i, for every
        /// higher index.</summary>
        private Tensor SetRows(Tensor dst, Tensor src, Value ids, RunState run)
        {
            BeforeTensorWrite(dst);
            // Rows only on the device (a recorded step's varying input): written there.
            if (ids.Ints == null && ids.Tensor != null && TrySetRowsOnDevice(dst, src, ids.Tensor)) return dst;
            int[] rows = Ints(ids);
            Tensor d4 = As4(dst, run);
            Tensor s4 = As4(F32(src, run.Owned), run);
            int count = (int)s4.Sizes[2];
            if (rows.Length < count) throw new InvalidOperationException($"set_rows of {count} rows got {rows.Length} indices");
            for (int i = 0; i < count; i++)
                if (rows[i] < 0 || rows[i] >= d4.Sizes[2])
                    throw new InvalidOperationException($"set_rows index {rows[i]} outside {d4.Sizes[2]} rows");
            bool run1 = true, ring = true;
            long cells = d4.Sizes[2];
            for (int i = 1; i < count; i++)
            {
                run1 &= rows[i] == rows[0] + i;
                ring &= rows[i] == (rows[0] + i) % cells;
            }
            if (run1 && TryWriteRows(dst, s4, rows[0], count)) return dst;
            // A ring's write past its last cell: one kernel where the backend has one. Its runs copied apart converted F32 rows
            // into an F16 ring through the generic copy, which direct CUDA has no strided converting kernel for.
            if (!run1 && ring && TryWriteRingRows(dst, s4, rows[0], count)) return dst;
            // Rows that lie apart (a kept branch's, moved to the rows its chain would have): one kernel by the ids, which are on the device too.
            if (!run1 && ids.Tensor != null && TrySetRowsOnDevice(dst, s4, ids.Tensor)) return dst;
            // Each run of consecutive rows in one copy: a ring's write that wraps (a block drafter's prompt inject, 1,569 rows
            // into a 2,080-row ring) is two, where a copy a row took 6 ms a layer on CUDA.
            for (int i = 0; i < count;)
            {
                int n = 1;
                while (i + n < count && rows[i + n] == rows[i] + n) n++;
                using Tensor target = d4.Narrow(2, rows[i], n);
                using Tensor part = s4.Narrow(2, i, n);
                CopyInto(target, part);
                i += n;
            }
            return dst;
        }

        /// <summary>ggml_set_rows with the row ids on the device ([n] I32 or I64, every higher index of dst one block): false
        /// where this executor has no kernel for it (the ids are then read on the host).</summary>
        protected virtual bool TrySetRowsOnDevice(Tensor dst, Tensor src, Tensor ids) => false;

        protected virtual Tensor ByteLookup(Tensor packed, Tensor table, int width, int rows)
        {
            int count = width * rows;
            int[] words = packed.GetElementsAsInt((int)packed.ElementCount());
            float[] lut = table.GetElementsAsFloat(256);
            var values = new float[count];
            for (int i = 0; i < count; ++i)
                values[i] = lut[(byte)((uint)words[i / 4] >> (8 * (i % 4)))];
            var output = new Tensor(Allocator, DType.Float32, rows, width);
            try { output.SetElementsAsFloat(values); return output; }
            catch { output.Dispose(); throw; }
        }

        /// <summary>ggml_get_rows(a, ids): a [ne0, ne1, ne2, ne3], ids [n, ne2, ne3]: [ne0, n, ne2, ne3]; the ids are read
        /// on the host (executors with a gather kernel override it).</summary>
        protected virtual Tensor GetRows(Tensor src, Value ids, RunState run)
        {
            long[] na = Ne(src), ni = Ne(ids.Tensor);
            int[] index = Ints(ids);
            long n = ni[0], batches = ni[1] * ni[2];
            if (batches != na[2] * na[3]) throw new NotSupportedException("get_rows batches");
            var flat = new int[index.Length];
            for (long b = 0; b < batches; b++)
                for (long i = 0; i < n; i++)
                    flat[b * n + i] = checked((int)(b * na[1] + index[b * n + i]));
            // ggml's get_rows reads F16 rows as F32 (a family pooling an F16 key cache sums them as F32); the
            // host gather copies 4-byte elements, so an F16 source is widened first.
            Tensor s = Contig(src, run);
            if (s.ElementType == DType.Float16) s = F32(s, run.Owned);
            using Tensor s2 = s.View(na[1] * batches, na[0]);
            Tensor idx = IntTensor(flat, new long[] { flat.Length }, run);
            using Tensor r = Ops.IndexSelect(null, s2, idx);
            return r.View(Sizes(stackalloc long[] { na[0], n, ni[1], ni[2] }));
        }

        /// <summary>
        /// ggml_swiglu_oai (GPT-OSS's experts): with g = min(gate, limit) and u = clamp(up, -limit, limit), g * sigmoid(alpha g)
        /// * (u + 1), elementwise over operands of one shape. Default: the backend's elementwise ops; an executor with a kernel
        /// overrides it.
        /// </summary>
        protected virtual Tensor SwigluOai(Tensor gate, Tensor up, float alpha, float limit, RunState run)
        {
            if (!gate.Sizes.SequenceEqual(up.Sizes)) throw new NotSupportedException("swiglu_oai over operands of different shapes");
            Tensor g = run.Keep(Ops.Clamp(null, gate, float.MinValue, limit));
            Tensor u = run.Keep(Ops.Clamp(null, up, -limit, limit));
            Ops.Add(u, u, 1f);
            Tensor s = run.Keep(Ops.Mul(null, g, alpha));
            Ops.Sigmoid(s, s);
            Ops.Mul(s, s, g);
            return Ops.Mul(null, s, u);
        }

        /// <summary>
        /// ggml_add_id(a, b, ids): a [ne0, ne1, ne2] plus, at each (i1, i2), row ids[i1, i2] of b [ne0, rows] (an expert's bias
        /// for each route of each row). Default: b's rows gathered by the ids (<see cref="GetRows"/>, on the device where the
        /// executor gathers there), then the add.
        /// </summary>
        protected virtual Tensor AddId(Tensor a, Tensor b, Value ids, RunState run)
        {
            long[] na = Ne(a), nb = Ne(b);
            long[] ni = ids.Tensor != null ? Ne(ids.Tensor) : null;
            long routes = na[1] * na[2];
            if (nb[0] != na[0] || nb[2] != 1 || nb[3] != 1 || na[3] != 1 || (ni != null && ni[0] * ni[1] * ni[2] * ni[3] != routes)
                || (ids.Ints != null && ids.Ints.Length != routes))
                throw new NotSupportedException($"add_id of [{string.Join(",", nb)}] rows over [{string.Join(",", na)}]");
            // The ids as one batch of row indices (get_rows' batches must match the table's, which has one).
            Value flat = ids.Ints != null
                ? new Value { Ints = ids.Ints, Tensor = ids.Tensor != null ? run.Keep(Contig(ids.Tensor, run).View(routes)) : null }
                : new Value { Tensor = run.Keep(Contig(ids.Tensor, run).View(routes)) };
            Tensor rows = run.Keep(GetRows(b, flat, run));
            Tensor gathered = run.Keep(rows.View(a.Sizes));
            return Binary(a, gathered, run, (r, x, y) => Ops.Add(r, x, y), GraphOp.Add);
        }

        /// <summary>Each source copied into its slice of the result as it is: a strided view (a fused projection's column block)
        /// takes no contiguous copy of its own first (28 concats of a Qwen3.8 Flash Next verify window took 94 kernels). An F16
        /// source beside an F32 one is widened first: an F16 input arrives here widened to F32 while a cast to F16 stays F16, so
        /// a program that joins the two as one type (DeepSeek V4.1's decode mask: the raw cells' input mask and its gathered
        /// rows' visibility cast to F16) reaches the executor with two.</summary>
        private Tensor Concat(Tensor a, Tensor b, int ggmlDim, RunState run)
        {
            if (a.ElementType != b.ElementType && a.ElementType is DType.Float16 or DType.Float32 && b.ElementType is DType.Float16 or DType.Float32)
            {
                if (a.ElementType == DType.Float16) a = F32(a, run.Owned);
                else b = F32(b, run.Owned);
            }
            using Tensor r = Ops.Concat(null, 3 - ggmlDim, As4(a, run), As4(b, run));
            return r.View(Sizes(Ne(r)));
        }

        /// <summary>view_kv_cache_window (<see cref="GraphOpParams.KvWindow"/>): the cache [kv_heads, cache_size, head_dim]'s
        /// rows start .. start + length (no wrap).</summary>
        private static Tensor KvWindow(Tensor cache, long[] ip)
        {
            long d = ip[GraphOpParams.KvWindow.Ip.HeadDim], cap = ip[GraphOpParams.KvWindow.Ip.CacheSize];
            long heads = ip[GraphOpParams.KvWindow.Ip.KvHeads], length = ip[GraphOpParams.KvWindow.Ip.Length];
            long start = ip[GraphOpParams.KvWindow.Ip.Start] % cap;
            if (start + length > cap) throw new NotSupportedException("a wrapped cache window");
            return Checked(new Tensor(new[] { heads, length, d }, new[] { cap * d, d, 1L }, cache.Storage, cache.StorageOffset + start * d), "cache window");
        }

        /// <summary>q/k/v of ggml's flash attention ([d, n, heads, 1]) as [heads, n, d] (a view).</summary>
        private static Tensor Heads(Tensor t, RunState run)
        {
            Tensor t4 = As4(t, run);
            if (t4.Sizes[0] != 1) throw new NotSupportedException("batched flash attention operands");
            return run.Keep(t4.Select(0, 0));
        }

        /// <summary>A softmax mask with one plane per x plane (ne2, x's planes a whole number of its), its rows cut to x's:
        /// [ne2, rows, ne0], added to x [.., ne2, rows, ne0] as ggml_soft_max_ext reads it.</summary>
        private static Tensor PlaneMask(Tensor mask, long[] xNe, RunState run)
        {
            long[] ne = Ne(mask);
            if (ne[3] != 1 || xNe[2] % ne[2] != 0)
                throw new NotSupportedException($"soft_max_ext mask planes [{ne[2]}, {ne[3]}] over x planes [{xNe[2]}, {xNe[3]}]");
            using Tensor m4 = mask.View(Sizes4(ne));
            using Tensor m3 = m4.Select(0, 0);
            return run.KeepLasting(ne[1] == xNe[1] ? m3.View(m3.Sizes) : m3.Narrow(1, 0, xNe[1]));
        }

        /// <summary>
        /// Softmax of each row of <paramref name="s"/> [planes, rows, n] (in place) with one more logit, its plane's sink
        /// (ggml_soft_max_add_sinks: neither scaled nor masked): exp(s - m) / (sum exp(s - m) + exp(sink - m)).
        /// </summary>
        private void SoftmaxWithSinks(Tensor s, Tensor sinks, RunState run)
        {
            long[] ne = Ne(s);
            long planes = ne[2] * ne[3], rows = ne[1], width = ne[0];
            Tensor sink = Contig(F32(sinks, run.Owned), run);
            if (sink.ElementCount() != ne[2] || ne[3] != 1)
                throw new NotSupportedException($"soft_max_ext sinks of {sink.ElementCount()} values over [{ne[2]}, {ne[3]}] planes");
            using var joined = new Tensor(Allocator, DType.Float32, planes, rows, width + 1);
            using (Tensor view = s.View(planes, rows, width))
            {
                using (Tensor head = joined.Narrow(2, 0, width))
                    Ops.Copy(head, view);
                using (Tensor s3 = sink.View(planes, 1, 1))
                using (Tensor spread = s3.Expand(planes, rows, 1))
                using (Tensor tail = joined.Narrow(2, width, 1))
                    Ops.Copy(tail, spread);
                Ops.Softmax(joined, joined);
                using (Tensor head = joined.Narrow(2, 0, width))
                    Ops.Copy(view, head);
            }
        }

        /// <summary>A mask [nkv, nq_pad(, 1, 1)] narrowed to <paramref name="rows"/> query rows: [rows, nkv].</summary>
        /// <summary>A mask's [rows, keys] view; it is cached for every layer, so it lives to the step's end.</summary>
        private static Tensor Mask(Tensor mask, long rows, RunState run)
        {
            long[] ne = Ne(mask);
            using Tensor m4 = mask.View(Sizes4(ne));
            using Tensor m3 = m4.Select(0, 0);
            Tensor m2 = m3.Select(0, 0);
            if (ne[1] == rows) return run.KeepLasting(m2);
            using (m2) return run.KeepLasting(m2.Narrow(0, 0, rows));
        }

        /// <summary>ggml_lightning_indexer on the host: q [d, heads, rows], keys [d, 1, n], weights [heads, rows],
        /// mask [n, rows]; [n, rows] = sum over heads of weight * relu(q . key) + mask.</summary>
        protected virtual Tensor LightningIndexer(Tensor q, Tensor keys, Tensor weights, Tensor mask, RunState run)
        {
            long[] nq = Ne(q), nk = Ne(keys);
            int d = (int)nq[0], heads = (int)nq[1], rows = (int)nq[2], n = (int)nk[2];
            float[] qv = HostFloats(q, run), kv = HostFloats(keys, run), wv = HostFloats(weights, run), mv = HostFloats(mask, run);
            var result = new float[(long)rows * n];
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < n; j++)
                {
                    double sum = 0;
                    for (int h = 0; h < heads; h++)
                    {
                        long qo = ((long)r * heads + h) * d, ko = (long)j * d;
                        double dot = 0;
                        for (int i = 0; i < d; i++) dot += qv[qo + i] * kv[ko + i];
                        if (dot > 0) sum += wv[(long)r * heads + h] * dot;
                    }
                    result[(long)r * n + j] = (float)sum + mv[(long)r * n + j];
                }
            var t = new Tensor(Allocator, DType.Float32, rows, n);
            t.SetElementsAsFloat(result);
            return t;
        }

        /// <summary>ggml_top_k_mask (see <see cref="GraphOp.TopKMask"/>): an F32 [n_kv, rows] mask; the picks, blocks and
        /// cells read on the host (executors with a kernel override it).</summary>
        protected virtual Tensor TopKMask(Tensor mask, Value picks, Tensor score, Value blocks, Value extra, RunState run)
            => TopKMask(mask, Ints(picks), Ne(picks.Tensor), score, blocks.Tensor == null && blocks.Ints == null ? null : Ints(blocks),
                blocks.Tensor == null && blocks.Ints == null ? null : Ne(blocks.Tensor),
                extra.Tensor == null && extra.Ints == null ? null : Ints(extra), extra.Tensor == null && extra.Ints == null ? null : Ne(extra.Tensor), run);

        private Tensor TopKMask(Tensor mask, int[] picks, long[] pickNe, Tensor score, int[] blocks, long[] blockNe,
            int[] extra, long[] extraNe, RunState run)
        {
            long[] nm = Ne(mask);
            int nkv = (int)nm[0], maskRows = (int)(mask.ElementCount() / nkv), top = (int)pickNe[0];
            int rows = (int)(picks.Length / top);
            float[] mv = HostFloats(mask, run), sv = score != null ? HostFloats(score, run) : null;
            int nPick = score != null ? (int)Ne(score)[0] : 0;
            int cells = blocks != null ? (int)blockNe[0] : 1;
            var result = new float[(long)rows * nkv];
            Array.Fill(result, float.NegativeInfinity);
            for (int r = 0; r < rows; r++)
            {
                long src = (long)(r % maskRows) * nkv, dst = (long)r * nkv;
                void Keep(int c)
                {
                    if (c >= 0 && c < nkv) result[dst + c] = mv[src + c];
                }
                for (int t = 0; t < top; t++)
                {
                    int pick = picks[(long)r * top + t];
                    if (sv != null && (pick < 0 || pick >= nPick || float.IsNegativeInfinity(sv[(long)r * nPick + pick]))) continue;
                    if (blocks == null) { Keep(pick); continue; }
                    if (pick < 0 || pick >= blockNe[1]) continue;
                    for (int c = 0; c < cells; c++) Keep(blocks[(long)pick * cells + c]);
                }
                if (extra != null)
                    for (int e = 0; e < extraNe[0]; e++) Keep(extra[(long)r * extraNe[0] + e]);
            }
            var t2 = new Tensor(Allocator, DType.Float32, rows, nkv);
            t2.SetElementsAsFloat(result);
            return t2;
        }

        /// <summary>A tensor's values on the host as F32 (an F16 mask converted).</summary>
        private float[] HostFloats(Tensor t, RunState run)
        {
            Tensor x = t.ElementType == DType.Float32 ? Contig(t, run) : F32(t, run.Owned);
            return x.GetElementsAsFloat((int)x.ElementCount());
        }

        /// <summary>ggml_top_k on the host (executors with a kernel override it; their result need not carry host ints): each
        /// row's k largest values' indices, largest first, a tie to the lower index. A few picks keep a sorted run of k and
        /// let a value in only past the run's last, which gives a full sort's order: sorting every row of a block drafter's
        /// logits (a DFlash2 block's 16 candidates of Qwen3.8's 248,320 ids, 7 rows a block) took ~165 ms a block on MLX.</summary>
        protected virtual Value TopK(Tensor x, int k, RunState run)
        {
            long cols = x.Sizes[^1], rows = x.ElementCount() / cols;
            float[] v = x.GetElementsAsFloat((int)x.ElementCount());
            var picked = new int[rows * k];
            TopKRows(v, rows, cols, k, picked);
            return new Value { Tensor = IntTensor(picked, Sizes(stackalloc long[] { k, rows }), run), Ints = picked };
        }

        /// <summary>Top-k whose greedy-head marker permits the backend to implement the sampler's argmax.</summary>
        protected virtual Value TopK(Tensor x, int k, bool greedyHead, RunState run) => TopK(x, k, run);

        /// <summary>Picks up to which a row is selected in one pass rather than sorted whole.</summary>
        internal const int TopKSelectionMax = 64;

        /// <summary>
        /// Each row's <paramref name="k"/> largest values' columns into <paramref name="picked"/> [rows, k], largest first, a tie to
        /// the lower column (float.CompareTo's order: a NaN below every number). Up to <see cref="TopKSelectionMax"/> picks a row is
        /// one pass keeping the picks in order, the same columns a whole sort gives: the MLX executor's plain DFlash drafts (one pick
        /// over a 202,048-token vocabulary, 15 rows a block) sorted each row with a comparer, about 300 ms a block on an M5 Pro.
        /// </summary>
        internal static void TopKRows(float[] v, long rows, long cols, int k, int[] picked)
        {
            if (k > TopKSelectionMax)
            {
                var order = new int[cols];
                for (long r = 0; r < rows; r++)
                {
                    for (int c = 0; c < cols; c++) order[c] = c;
                    long b = r * cols;
                    Array.Sort(order, (i, j) => v[b + j].CompareTo(v[b + i]) is var cmp && cmp != 0 ? cmp : i.CompareTo(j));
                    Array.Copy(order, 0, picked, r * k, k);
                }
                return;
            }
            for (long r = 0; r < rows; r++)
            {
                long b = r * cols, at = r * k;
                int held = 0;
                for (int c = 0; c < cols; c++)
                {
                    float value = v[b + c];
                    // A later column ranks above a kept one only by a larger value (ties keep the lower column).
                    if (held == k && value.CompareTo(v[b + picked[at + k - 1]]) <= 0) continue;
                    int i = held < k ? held++ : k - 1;
                    while (i > 0 && value.CompareTo(v[b + picked[at + i - 1]]) > 0)
                    {
                        picked[at + i] = picked[at + i - 1];
                        i--;
                    }
                    picked[at + i] = c;
                }
            }
        }

        /// <summary>ggml's rotary over x [d, heads, tokens] at positions [tokens] (multi-axis: [4 * tokens],
        /// axis-major); the slots are the schema's (<see cref="GraphOpParams.RopeExt"/>, <see cref="GraphOpParams.RopeMulti"/>:
        /// the same positions for dims, mode, n_ctx_orig and the frequency parameters, which the schema requires).</summary>
        private Tensor Rope(Tensor x, Value positions, GraphNode n, bool multi, RunState run, int positionsNode = -1, Tensor factors = null)
        {
            long[] ne = Ne(x);
            int d = (int)ne[0], heads = (int)ne[1], tokens = (int)ne[2];
            int dims = (int)n.Ip[GraphOpParams.RopeExt.Ip.NDims], mode = (int)n.Ip[GraphOpParams.RopeExt.Ip.Mode];
            int ctx = (int)n.Ip[GraphOpParams.RopeExt.Ip.NCtxOrig];
            float freqBase = n.Fp[GraphOpParams.RopeExt.Fp.FreqBase], freqScale = n.Fp[GraphOpParams.RopeExt.Fp.FreqScale];
            float extFactor = n.Fp[GraphOpParams.RopeExt.Fp.ExtFactor], attnFactor = n.Fp[GraphOpParams.RopeExt.Fp.AttnFactor];
            float betaFast = n.Fp[GraphOpParams.RopeExt.Fp.BetaFast], betaSlow = n.Fp[GraphOpParams.RopeExt.Fp.BetaSlow];
            // Read on the host only where the host needs them (multi-axis rows, or no device positions): a recorded step's
            // varying positions are never read back.
            int[] pos = multi || !BroadcastsPositionsOnDevice || positions.Tensor == null ? Ints(positions) : null;
            // A vision tower's 2-D rotary (ggml's VISION mode) rotates pairs (i, i + n_dims) over the whole head, sections
            // reading different axes: never the NeoX shortcut below, and not the interleaved host loop after it.
            if (multi && mode == RopeTypeVision) return RopeVision(x, pos, n, run, positionsNode);
            // Negated positions (DeepSeek's inverse rotary of the attention output: ggml_rope_ext_back's rotation) where the
            // backend's kernel cannot take them: R(-theta) = S R(theta) S, S negating every rotated pair's second element, so
            // the rotary at |p| between two sign flips of the rows at negative positions (exact: the flips move signs only).
            if (!multi && !RopeTakesNegativePositions && pos != null && Array.Exists(pos, v => v < 0))
                return RopeNegated(x, pos, n, run, factors, d, heads, tokens, dims, mode);
            // Multi-axis rotary whose axes all carry the same position (every text token) is NeoX rotary at
            // that position: the device kernel, not the host loop below (which reads and writes the rows).
            if (multi && extFactor == 0f && pos.Length >= 3 * tokens && SameAxes(pos, tokens, n.Ip.Length > GraphOpParams.RopeMulti.Ip.Section3 && n.Ip[GraphOpParams.RopeMulti.Ip.Section3] > 0 ? 4 : 3))
            {
                multi = false;
                mode = 2;   // GGML_ROPE_TYPE_NEOX
            }
            if (!multi)
            {
                if (!run.RowPositions.TryGetValue((positionsNode, heads), out Tensor p) || positionsNode < 0)
                {
                    Tensor device = positions.Tensor;
                    if (BroadcastsPositionsOnDevice && device != null && device.ElementType == DType.Int32 && device.IsContiguous()
                        && ReferenceEquals(device.Allocator, Allocator) && device.ElementCount() >= tokens)
                    {
                        // Every row of a token takes its position: a broadcast copy of the positions already on the
                        // device (no upload per step, so a recorded decode step reads the positions it is given).
                        p = run.KeepLasting(new Tensor(Allocator, DType.Int32, (long)tokens * heads));
                        using Tensor first = device.View(device.ElementCount()).Narrow(0, 0, tokens);
                        using Tensor column = first.View(tokens, 1);
                        using Tensor rows = column.Expand(tokens, heads);
                        using Tensor target = p.View(tokens, heads);
                        Ops.Copy(target, rows);
                    }
                    else
                    {
                        pos ??= Ints(positions);
                        var perRow = new int[tokens * heads];
                        for (int t = 0; t < tokens; t++)
                            for (int h = 0; h < heads; h++) perRow[t * heads + h] = pos[t];
                        p = run.KeepLasting(NewIntTensor(perRow, new long[] { perRow.Length }));
                    }
                    if (positionsNode >= 0) run.RowPositions[(positionsNode, heads)] = p;
                }
                if (factors != null)
                {
                    // Frequency factors: the backend's factored rotary over contiguous rows (no strided shortcut).
                    Tensor factored = Ops.NewContiguous(x);
                    using Tensor f4 = factored.View(1, tokens, heads, d);
                    Ops.RoPEExFactors(f4, f4, p, Contig(factors, run), dims, mode, ctx, freqBase, freqScale, extFactor, attnFactor, betaFast, betaSlow);
                    return factored;
                }
                if (KernelsReadStridedViews)
                {
                    using Tensor rotated = Ops.RoPEEx(null, As4(x, run), p, dims, mode, ctx, freqBase, freqScale, extFactor, attnFactor, betaFast, betaSlow);
                    return rotated.View(Sizes(ne));
                }
                // Rotated where it lies into new rows (a fused projection's q or k block, or contiguous rows), where the backend
                // can: one launch where the copy and the rotary in place took two.
                if (RopeStrided(x, p, tokens, heads, d, dims, mode, ctx, n.Fp) is { } strided)
                {
                    using (strided) return strided.View(Sizes(ne));
                }
                Tensor copy = Ops.NewContiguous(x);
                using Tensor r4 = copy.View(1, tokens, heads, d);
                Ops.RoPEEx(r4, r4, p, dims, mode, ctx, freqBase, freqScale, extFactor, attnFactor, betaFast, betaSlow);
                return copy;
            }
            Tensor result = Ops.NewContiguous(x);
            if (extFactor != 0f) throw new NotSupportedException("YaRN multi-axis rotary");
            // Interleaved multi-axis rotary with NeoX pairs: pair i takes the H position when i mod 3 == 1
            // (i < 3 * sections[1]), W when 2 (< 3 * sections[2]), T when 0 (< 3 * sections[0]), else axis 3.
            int[] sections =
            {
                (int)n.Ip[GraphOpParams.RopeMulti.Ip.Section0], (int)n.Ip[GraphOpParams.RopeMulti.Ip.Section1],
                (int)n.Ip[GraphOpParams.RopeMulti.Ip.Section2],
                n.Ip.Length > GraphOpParams.RopeMulti.Ip.Section3 ? (int)n.Ip[GraphOpParams.RopeMulti.Ip.Section3] : 0,
            };
            int sectDims = sections.Sum(), half = dims / 2;
            float[] v = result.GetElementsAsFloat((int)result.ElementCount());
            float thetaScale = MathF.Pow(freqBase, -2.0f / dims);
            for (int t = 0; t < tokens; t++)
            {
                for (int i = 0; i < half; i++)
                {
                    int sector = i % sectDims;
                    int axis = sector % 3 == 1 && sector < 3 * sections[1] ? 1
                        : sector % 3 == 2 && sector < 3 * sections[2] ? 2
                        : sector % 3 == 0 && sector < 3 * sections[0] ? 0 : 3;
                    float theta = freqScale * pos[axis * tokens + t] * MathF.Pow(thetaScale, i);
                    float c = MathF.Cos(theta) * attnFactor, s = MathF.Sin(theta) * attnFactor;
                    for (int h = 0; h < heads; h++)
                    {
                        long b = ((long)t * heads + h) * d;
                        float x0 = v[b + i], x1 = v[b + i + half];
                        v[b + i] = x0 * c - x1 * s;
                        v[b + i + half] = x0 * s + x1 * c;
                    }
                }
            }
            result.SetElementsAsFloat(v);
            return result;
        }

        /// <summary>Whether the backend's rotary kernel takes negative positions (MLX's per-row offsets do not: its kernel adds an
        /// int offset to an unsigned row index, so a negative position rotates by about 4e9 times its frequency).</summary>
        protected virtual bool RopeTakesNegativePositions => true;

        /// <summary>The rotary at positions some of which are negative, as the rotary at |p| between two flips of the rotated pairs'
        /// second elements in the rows at negative positions (see <see cref="RopeTakesNegativePositions"/>).</summary>
        private Tensor RopeNegated(Tensor x, int[] pos, GraphNode n, RunState run, Tensor factors, int d, int heads, int tokens,
            int dims, int mode)
        {
            var flip = new float[(long)tokens * d];
            int[] abs = new int[pos.Length];
            for (int i = 0; i < pos.Length; i++) abs[i] = pos[i] == int.MinValue ? throw new NotSupportedException("RopeExt at position -2^31") : Math.Abs(pos[i]);
            bool neox = (mode & 2) != 0;
            for (int t = 0; t < tokens; t++)
                for (int c = 0; c < d; c++)
                    flip[(long)t * d + c] = pos[t] < 0 && c < dims && (neox ? c >= dims / 2 : (c & 1) == 1) ? -1f : 1f;
            Tensor signs = run.Keep(new Tensor(Allocator, DType.Float32, tokens, 1, d));
            signs.SetElementsAsFloat(flip);
            Tensor rows = Contig(x, run);
            using Tensor rows3 = rows.View(tokens, heads, d);
            using Tensor signs3 = signs.Expand(tokens, heads, d);
            Tensor flipped = run.Keep(Ops.Mul(null, rows3, signs3));
            Tensor input = run.Keep(flipped.View(Sizes(Ne(x))));
            Tensor rotated = run.Keep(Rope(input, new Value { Ints = abs, Tensor = IntTensor(abs, new long[] { abs.Length }, run) },
                n, multi: false, run, positionsNode: -1, factors));
            using Tensor rotated3 = rotated.View(tokens, heads, d);
            using Tensor product = Ops.Mul(null, rotated3, signs3);
            return product.View(Sizes(Ne(x)));
        }

        private static bool SameAxes(int[] pos, int tokens, int axes)
        {
            for (int a = 1; a < axes; a++)
                for (int t = 0; t < tokens; t++)
                    if (pos[a * tokens + t] != pos[t]) return false;
            return true;
        }

        /// <summary>The host gated delta rule (ggml-cpu's loop).</summary>
        protected Tensor GatedDeltaNetHost(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots)
        {
            long[] nq = Ne(q), nv = Ne(v), ng = Ne(g);
            int sv = (int)nv[0], h = (int)nv[1], nt = (int)nv[2], ns = (int)nv[3], hq = (int)nq[1];
            bool kda = ng[0] == sv && sv > 1;
            float[] qv = q.GetElementsAsFloat((int)q.ElementCount()), kv = k.GetElementsAsFloat((int)k.ElementCount());
            float[] vv = v.GetElementsAsFloat((int)v.ElementCount()), gv = g.GetElementsAsFloat((int)g.ElementCount());
            float[] bv = beta.GetElementsAsFloat((int)beta.ElementCount()), s0 = state.GetElementsAsFloat((int)state.ElementCount());
            int slots = Math.Max(1, snapshots);
            long attn = (long)sv * h * nt * ns, perSnap = (long)sv * sv * h * ns;
            var outv = new float[attn + perSnap * slots];
            float scale = 1f / MathF.Sqrt(sv);
            var s = new float[(long)sv * sv];
            var delta = new float[sv];
            for (int seq = 0; seq < ns; seq++)
            {
                for (int head = 0; head < h; head++)
                {
                    int qh = head % hq;
                    Array.Copy(s0, ((long)seq * h + head) * sv * sv, s, 0, (long)sv * sv);
                    for (int t = 0; t < nt; t++)
                    {
                        long qo = (((long)seq * nt + t) * hq + qh) * sv;
                        long vo = (((long)seq * nt + t) * h + head) * sv;
                        long go = (((long)seq * nt + t) * h + head) * (kda ? sv : 1);
                        float b = bv[((long)seq * nt + t) * h + head];
                        for (int j = 0; j < sv; j++)
                            for (int i = 0; i < sv; i++)
                                s[(long)j * sv + i] *= MathF.Exp(kda ? gv[go + i] : gv[go]);
                        for (int j = 0; j < sv; j++)
                        {
                            float sum = 0;
                            for (int i = 0; i < sv; i++) sum += s[(long)j * sv + i] * kv[qo + i];
                            delta[j] = (vv[vo + j] - sum) * b;
                        }
                        for (int j = 0; j < sv; j++)
                            for (int i = 0; i < sv; i++) s[(long)j * sv + i] += kv[qo + i] * delta[j];
                        for (int j = 0; j < sv; j++)
                        {
                            float sum = 0;
                            for (int i = 0; i < sv; i++) sum += s[(long)j * sv + i] * qv[qo + i];
                            outv[vo + j] = sum * scale;
                        }
                        int slot = nt - 1 - t;
                        if (slot < slots)
                            Array.Copy(s, 0, outv, attn + slot * perSnap + ((long)seq * h + head) * sv * sv, (long)sv * sv);
                    }
                }
            }
            var result = new Tensor(Allocator, DType.Float32, outv.LongLength);
            result.SetElementsAsFloat(outv);
            return result;
        }
    }
}
