// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.Graph;

namespace TensorSharp.Models.Graph
{
    /// <summary>
    /// Emits one <see cref="GraphProgram"/> as a trace: weights, per-run inputs, ops and fusion regions, with the
    /// program's signature over everything that shapes it (ops, parameters, extents and the bound weights). The
    /// per-run inputs' values ride each run and are not part of the signature.
    ///
    /// This is the part of program emission that does not depend on what is emitted: the shared decoder runtime's
    /// step (<c>StandardDecoderModel.GraphStep</c>, which adds slots, caches, positions and advancing) and the
    /// diffusion runtime's denoiser and VAE programs both build on it, so the two runtimes record programs the same
    /// way and every executor plugin runs either.
    /// </summary>
    public class GraphEmitter : IDisposable, IGraphOpEmitter
    {
        private readonly IGraphExecutor _executor;
        private protected readonly GraphProgramBuilder _b;
        private readonly List<GCHandle> _pins = new();
        private protected readonly List<int> _inputs = new();
        private protected readonly List<IntPtr> _inputData = new();
        private protected readonly List<long> _inputBytes = new();
        private protected readonly List<object> _inputHandles = new();
        private readonly HashSet<int> _strided = new();   // nodes whose layout is not contiguous

        /// <summary>A trace for <paramref name="executor"/>: it says how leaves bind (host bytes or objects) and
        /// compiles the program. <paramref name="record"/> false keeps only the signature (a plan lookup).</summary>
        public GraphEmitter(IGraphExecutor executor, bool record = true) : this(record)
        {
            _executor = executor ?? throw new ArgumentNullException(nameof(executor));
        }

        /// <summary>As <see cref="GraphEmitter(IGraphExecutor, bool)"/>, the program's block-format products keeping their
        /// activations in F32 when <paramref name="floatProducts"/> (<see cref="GraphProgram.FloatProducts"/>).</summary>
        public GraphEmitter(IGraphExecutor executor, bool record, bool floatProducts) : this(record, floatProducts)
        {
            _executor = executor ?? throw new ArgumentNullException(nameof(executor));
        }

        /// <summary>A trace whose executor a derived emitter supplies (<see cref="Executor"/>). <paramref name="floatProducts"/>
        /// keeps the program's block-format products' activations in F32 (<see cref="GraphProgram.FloatProducts"/>).</summary>
        private protected GraphEmitter(bool record, bool floatProducts = false)
            => _b = new GraphProgramBuilder(record) { FloatProducts = floatProducts };

        /// <summary>The executor the program is emitted for, read where a leaf's binding depends on it.</summary>
        protected virtual IGraphExecutor Executor => _executor;

        /// <summary>A hash of everything that shapes the program (not its per-run input values).</summary>
        public (ulong, ulong) Signature => _b.Signature;

        /// <summary>The signature without the state leaves' identities: two programs that run the same kernels over
        /// different states share it.</summary>
        public (ulong, ulong) StructuralSignature => _b.StructuralSignature;

        /// <summary>Whether the trace records a program (false: only its signature).</summary>
        public bool Recording => _b.Recording;

        /// <summary>The program <see cref="ToProgram"/> (or a derived emitter's build) recorded last.</summary>
        public GraphProgram Program { get; private protected set; }

        /// <summary>A streaming executor's sink: entries and input values go there as they are emitted.</summary>
        public IGraphSink Sink { get => _b.Sink; init => _b.Sink = value; }

        /// <summary>Mix a value that shapes the program but no leaf or op carries into its signature.</summary>
        public void Mix(long value) => _b.Mix(value);

        /// <summary>The builder the trace records on, for helpers that emit onto a builder (the diffusion-transformer
        /// regions, <see cref="GraphDitRegions"/>); what they record is part of this trace.</summary>
        public GraphProgramBuilder Builder => _b;

        // ---- ops

        public int Op(GraphOp op, int a) => Op(op, stackalloc[] { a });
        public int Op(GraphOp op, int a, int b) => Op(op, stackalloc[] { a, b });
        public int Op(GraphOp op, int a, int b, int c) => Op(op, stackalloc[] { a, b, c });

        public int Op(GraphOp op, ReadOnlySpan<int> srcs, ReadOnlySpan<long> ip = default, ReadOnlySpan<float> fp = default)
            => _b.Op(op, srcs, ip, fp);

        /// <summary>Run <paramref name="node"/> for its side effect (a cache or state write).</summary>
        public void Effect(int node) => _b.Effect(node);

        /// <summary>A layer's output: a point where a lazily building executor may start running.</summary>
        public void Boundary(int node) => _b.Boundary(node);

        /// <summary>The ops up to <see cref="EndFused"/> are a region of <paramref name="kind"/> (see
        /// <see cref="GraphFusion"/>): an executor with its kernel computes the results in one dispatch.</summary>
        public void BeginFused(GraphFusion kind, ReadOnlySpan<int> inputs, ReadOnlySpan<long> ip = default, ReadOnlySpan<float> fp = default)
        {
            _openRegions++;
            _b.BeginFused(kind, inputs, ip, fp);
        }

        private int _openRegions;

        /// <summary>Whether a region (<see cref="BeginFused"/>) is open: its ops' results are not read after it.</summary>
        public bool InFusedRegion => _openRegions > 0;

        public void EndFused(ReadOnlySpan<int> results)
        {
            _openRegions--;
            _b.EndFused(results);
        }

        /// <summary>Write <paramref name="node"/>'s result in place inside the state leaf
        /// <paramref name="baseLeaf"/> at <paramref name="offset"/> bytes; where the base is not
        /// resident, the <paramref name="fallback"/> copy runs instead (see GgmlGraph.Alias).</summary>
        public void Alias(int node, int baseLeaf, long offset, int fallback) => _b.Alias(node, baseLeaf, offset, fallback);

        /// <summary>A program result: <paramref name="floats"/> F32 values of <paramref name="node"/>;
        /// returns its index among the program's results.</summary>
        public int Output(int node, long floats) => _b.Output(node, floats);

        // ---- leaves

        private protected int Leaf(GraphLeafRole role, int type, ReadOnlySpan<long> ne, IntPtr data, long bytes, object handle = null)
            => _b.Leaf(role, type, ne, data, bytes, handle);

        /// <summary>A weight held in a block layout (<see cref="IGraphWeight"/>): bound by its device-cache key.</summary>
        public int Weight(IGraphWeight weight)
        {
            ArgumentNullException.ThrowIfNull(weight);
            IntPtr key = weight.CacheKey != IntPtr.Zero ? weight.CacheKey : weight.Data;
            ReadOnlySpan<long> ne = weight.Ne2 > 1 ? stackalloc long[] { weight.Ne0, weight.Ne1, weight.Ne2 } : stackalloc long[] { weight.Ne0, weight.Ne1 };
            return Leaf(GraphLeafRole.Weight, weight.Format, ne, key, weight.Bytes, weight);
        }

        /// <summary>Read-only model bytes of <paramref name="format"/> at a host address (a mapped file's tensor, a
        /// family constant), with the given extents. An executor that binds host pointers keeps its device copy under
        /// <paramref name="data"/>; <paramref name="handle"/> is what an executor binding objects reads.</summary>
        public int HostWeight(int format, ReadOnlySpan<long> ne, IntPtr data, long bytes, object handle = null)
            => Leaf(GraphLeafRole.Weight, format, ne, data, bytes, handle);

        /// <summary>An F32 tensor (device constants, norms) as a read-only leaf.</summary>
        public virtual int TensorWeight(Tensor t, params long[] ne)
            => TensorLeaf(GraphLeafRole.Weight, t, GraphFormat.F32, ne.Length == 0 ? Extents(t) : ne);

        private protected int TensorLeaf(GraphLeafRole role, Tensor t, int type, ReadOnlySpan<long> ne)
            => Leaf(role, type, ne, LeafIdentity(t), t.Storage.ByteLength, t);

        /// <summary>A tensor leaf's bytes for an executor that binds host memory, else a stable identity
        /// (a device storage's host pointer would sync it every step).</summary>
        private protected IntPtr LeafIdentity(Tensor t) => Executor.Capabilities.BindsHostPointers
            ? TensorComputePrimitives.GetStoragePointer(t)
            : GraphIdentity.Of(t.Storage, t.StorageOffset);

        /// <summary>A tensor's extents innermost first (ggml order).</summary>
        private protected static long[] Extents(Tensor t)
        {
            var ne = new long[t.DimensionCount];
            for (int i = 0; i < ne.Length; i++) ne[i] = t.Sizes[t.DimensionCount - 1 - i];
            return ne;
        }

        // ---- per-run inputs

        /// <summary>An F32 activation [cols, rows] read from a host tensor every run.</summary>
        public int Input(Tensor t, long cols, long rows)
        {
            int node = Leaf(GraphLeafRole.Input, GraphFormat.F32, stackalloc long[] { cols, rows }, IntPtr.Zero, 0);
            IntPtr data = Executor.Capabilities.BindsHostPointers ? TensorComputePrimitives.GetStoragePointer(t) : IntPtr.Zero;
            RecordInput(node, data, cols * rows * sizeof(float), t, null);
            return node;
        }

        /// <summary>I32 values [count] read from <paramref name="values"/> every run.</summary>
        public int InputI32(int[] values, long count)
        {
            int node = Leaf(GraphLeafRole.Input, GraphFormat.I32, stackalloc long[] { count }, IntPtr.Zero, 0);
            RecordInput(node, Pin(values), count * sizeof(int), null, values);
            return node;
        }

        /// <summary>I32 values [<paramref name="ne0"/>, <paramref name="ne1"/>] read from <paramref name="values"/> every run (a
        /// segment table: <see cref="GraphDitRegions.SegmentTable"/>).</summary>
        public int InputI32(int[] values, long ne0, long ne1)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.LongLength != ne0 * ne1) throw new ArgumentException($"[{ne0}, {ne1}] I32 values need {ne0 * ne1} ints, not {values.LongLength}");
            int node = Leaf(GraphLeafRole.Input, GraphFormat.I32, stackalloc long[] { ne0, ne1 }, IntPtr.Zero, 0);
            RecordInput(node, Pin(values), values.LongLength * sizeof(int), null, values);
            return node;
        }

        /// <summary>F32 values [ne...] read from <paramref name="values"/> every run.</summary>
        public int InputF32(float[] values, params long[] ne)
        {
            int node = Leaf(GraphLeafRole.Input, GraphFormat.F32, ne, IntPtr.Zero, 0);
            RecordInput(node, Pin(values), (long)values.Length * sizeof(float), null, values);
            return node;
        }

        /// <summary>Bind prepacked rows in their original block format as a per-run input.</summary>
        internal int InputQuantizedRows(byte[] values, int format, long width, long rows)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.LongLength != checked(NativeDequant.RowSize(format, width) * rows))
                throw new ArgumentException("The packed input must contain exactly the declared rows.", nameof(values));
            int node = Leaf(GraphLeafRole.Input, format, stackalloc long[] { width, rows }, IntPtr.Zero, 0);
            RecordInput(node, Pin(values), values.LongLength, null, values);
            return node;
        }

        /// <summary>An F16 input [ne...] read from <paramref name="values"/> every run (a family's mask).</summary>
        public int InputF16(ushort[] values, params long[] ne)
        {
            int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, ne, IntPtr.Zero, 0);
            RecordInput(node, Pin(values), values.LongLength * sizeof(ushort), null, values);
            return node;
        }

        /// <summary>An F16 input [ne...] read from the first <paramref name="elements"/> of <paramref name="values"/> every run (a
        /// reused buffer, which may be longer).</summary>
        public int InputF16Prefix(ushort[] values, long elements, params long[] ne)
        {
            if (elements < 0 || elements > values.LongLength)
                throw new ArgumentOutOfRangeException(nameof(elements), elements, "the input's values must lie inside the buffer");
            int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, ne, IntPtr.Zero, 0);
            RecordInput(node, Pin(values), elements * sizeof(ushort), null, values);
            return node;
        }

        /// <summary>An F16 input mask described by its causal pattern, with no host array.</summary>
        internal int InputF16(CausalMaskInput mask)
        {
            int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { mask.Width, mask.Count }, IntPtr.Zero, 0);
            RecordInput(node, IntPtr.Zero, mask.Values * sizeof(ushort), mask, null);
            return node;
        }

        /// <summary>Keep an input's run binding. A derived emitter that tracks how its inputs change between runs
        /// records the input's kind here; <paramref name="values"/> is the bound array, if any.</summary>
        protected virtual void RecordInput(int node, IntPtr data, long bytes, object handle, Array values)
            => AppendInput(node, data, bytes, handle);

        /// <summary>The binding every input keeps: its node, host bytes, byte count and handle, and the sink's copy.</summary>
        private protected void AppendInput(int node, IntPtr data, long bytes, object handle)
        {
            _b.Sink?.InputData(node, data, bytes, handle);
            _inputs.Add(node);
            _inputData.Add(data);
            _inputBytes.Add(bytes);
            _inputHandles.Add(handle);
        }

        /// <summary>Pin <paramref name="values"/> for the trace's lifetime (its runs read them in place).</summary>
        private protected IntPtr Pin(Array values)
        {
            GCHandle handle = GCHandle.Alloc(values, GCHandleType.Pinned);
            _pins.Add(handle);
            return handle.AddrOfPinnedObject();
        }

        /// <summary>Emit depthwise causal convolution and SiLU. With <paramref name="normalizedHeads"/> the
        /// leading 128-wide heads are L2 normalized and returned separately from the activated remainder.
        /// The caller decides whether to commit the next history.</summary>
        public (int Output, int NextHistory, int Normalized) PrefillCausalConvSilu(int rows, int history, int weights,
            long channels, long count, long historyRows, int normalizedHeads = 0, float eps = 0)
        {
            const int headWidth = 128;
            const int f = sizeof(float);
            bool normalize = normalizedHeads > 0;
            ReadOnlySpan<long> options = stackalloc long[] { normalizedHeads };
            ReadOnlySpan<float> parameters = stackalloc float[] { eps };
            BeginFused(GraphFusion.PrefillCausalConvSilu, stackalloc[] { rows, history, weights },
                options[..(normalize ? 1 : 0)], parameters[..(normalize ? 1 : 0)]);
            int input = Op(GraphOp.Concat, stackalloc[] { history, Transpose(rows) }, stackalloc long[] { 0 });
            int output = Op(GraphOp.Silu, Op(GraphOp.SsmConv, input, weights));
            int nextHistory = View2(input, historyRows, channels, (historyRows + count) * f, count * f);
            int normalized = -1;
            if (normalize)
            {
                normalized = L2Norm(View3(output, headWidth, normalizedHeads, count, headWidth * f, channels * f, 0),
                    headWidth, eps);
                long prefix = (long)normalizedHeads * headWidth;
                output = Cont(View2(output, channels - prefix, count, channels * f, prefix * f));
            }
            ReadOnlySpan<int> results = stackalloc[] { output, nextHistory, normalized };
            EndFused(results[..(normalize ? 3 : 2)]);
            return (output, nextHistory, normalized);
        }

        // ---- layout

        public int Reshape(int x, params long[] ne) => Op(GraphOp.Reshape, stackalloc[] { x }, ne);

        /// <summary>A view of an F32 node; recorded as strided unless its rows are packed.</summary>
        public int View2(int x, long ne0, long ne1, long nb1, long offset)
        {
            int node = Op(GraphOp.View, stackalloc[] { x }, stackalloc long[] { 2, ne0, ne1, 1, 1, nb1, 0, 0, offset });
            if (ne1 > 1 && nb1 != ne0 * 4) _strided.Add(node);
            return node;
        }

        public int View3(int x, long ne0, long ne1, long ne2, long nb1, long nb2, long offset)
        {
            int node = Op(GraphOp.View, stackalloc[] { x }, stackalloc long[] { 3, ne0, ne1, ne2, 1, nb1, nb2, 0, offset });
            if ((ne1 > 1 && nb1 != ne0 * 4) || (ne2 > 1 && nb2 != ne0 * ne1 * 4)) _strided.Add(node);
            return node;
        }

        public int View4(int x, long ne0, long ne1, long ne2, long ne3, long nb1, long nb2, long nb3, long offset)
        {
            int node = Op(GraphOp.View, stackalloc[] { x }, stackalloc long[] { 4, ne0, ne1, ne2, ne3, nb1, nb2, nb3, offset });
            if ((ne1 > 1 && nb1 != ne0 * 4) || (ne2 > 1 && nb2 != ne0 * ne1 * 4) || (ne3 > 1 && nb3 != ne0 * ne1 * ne2 * 4))
                _strided.Add(node);
            return node;
        }

        /// <summary>Permute axes (strided).</summary>
        public int Permute(int x, long a0, long a1, long a2, long a3)
        {
            int node = Op(GraphOp.Permute, stackalloc[] { x }, stackalloc long[] { a0, a1, a2, a3 });
            _strided.Add(node);
            return node;
        }

        public int Transpose(int x)
        {
            int node = Op(GraphOp.Transpose, x);
            _strided.Add(node);
            return node;
        }

        /// <summary>A contiguous copy of <paramref name="x"/>, or <paramref name="x"/> itself when it
        /// already is contiguous (every op result is; views, permutes and transposes may not be).</summary>
        public int Cont(int x) => _strided.Contains(x) ? Op(GraphOp.Cont, x) : x;

        /// <summary>The backend's norms, unary ops and recurrent kernels read row-contiguous strided
        /// views (ggml-metal, ggml-cuda); elsewhere a strided input is copied contiguous first.</summary>
        public bool StridedInputs => Executor.Capabilities.StridedViews;

        // ---- composites

        public int RmsNorm(int x, int weight, float eps)
            => Op(GraphOp.Mul, Op(GraphOp.RmsNorm, stackalloc[] { x }, default, stackalloc[] { eps }), weight);

        /// <summary>rms_norm(x, eps / n) / sqrt(n) over ne0: the L2 normalization ggml's GDN path uses.</summary>
        public int L2Norm(int x, long n, float eps)
            => Op(GraphOp.Scale, stackalloc[] { Op(GraphOp.RmsNorm, stackalloc[] { x }, default, stackalloc[] { eps / n }) },
                default, stackalloc[] { 1.0f / MathF.Sqrt(n) });

        /// <summary>Flash attention of q [d, rows, heads] over k/v [d, kv, kv_heads]: [dv, heads, rows]. <paramref name="mask"/>
        /// -1 attends every key. <paramref name="kvMax"/> &gt; 0 bounds the finite entries of every mask row, which lets a
        /// backend attend only those (ggml_flash_attn_ext_set_n_kv_max). <paramref name="promptChunk"/>: the rows are one
        /// sequence's prompt chunk (<see cref="GraphAttentionRows.PromptChunk"/>).</summary>
        /// <param name="band">A sliding-window layer's window (ip[3]; ip[2] is then the rows' kind, see
        /// <see cref="GraphAttentionRows"/>) where the executor reads such masks on the device
        /// (<see cref="GraphCapabilities.BandMasksOnDevice"/>), 0 elsewhere.</param>
        /// <param name="sinks">An F32 [heads] node of per-head attention sinks (one extra logit in each query's softmax,
        /// ggml_flash_attn_ext_add_sinks), or -1; it needs a mask.</param>
        /// <param name="exactF32">Every product in F32, operands included (<see cref="GraphAttentionPrecision.ExactF32"/>).</param>
        /// <param name="rowViews">A row-invariant step's window of several rows over a bucket window
        /// (<see cref="GraphProgram.RowSteps"/>): the cells its one-row steps' key windows grow by and their sliding window's
        /// band (ip[4], ip[5]), with which the executor attends each row over its one-row step's keys; default (0, 0) for every
        /// other attention (the window's keys are every row's own).</param>
        public int FlashAttention(int q, int k, int v, int mask, float scale, int kvMax = 0, bool promptChunk = false, int band = 0, int sinks = -1,
            bool exactF32 = false, AttentionRowViews rowViews = default)
        {
            if (sinks >= 0 && mask < 0) throw new ArgumentException("Attention sinks ride after the mask operand.", nameof(sinks));
            // ip[2] only on a prompt chunk's op or a device band's (GraphAttentionRows), ip[3] only on a device band's, ip[4] and
            // ip[5] only on a row-invariant window's: every other op keeps the ip, bytes and signature it had.
            long rows = promptChunk ? GraphAttentionRows.PromptChunk : GraphAttentionRows.Unsaid;
            long precision = exactF32 ? GraphAttentionPrecision.ExactF32 : GraphAttentionPrecision.F32Accumulation;
            ReadOnlySpan<long> ip = rowViews.Bucket > 0 ? stackalloc long[] { precision, Math.Max(kvMax, 0), rows, Math.Max(band, 0), rowViews.Bucket, Math.Max(rowViews.Band, 0) }
                : band > 0 ? stackalloc long[] { precision, Math.Max(kvMax, 0), rows, band }
                : promptChunk ? stackalloc long[] { precision, Math.Max(kvMax, 0), rows }
                : kvMax > 0 ? stackalloc long[] { precision, kvMax } : stackalloc long[] { precision };
            ObserveAttention(ip, band);
            // The schema's typed emitter, given exactly the slots the forms above carry (a trailing slot left null is left out).
            return this.EmitFlashAttnExt(q, k, v, mask, sinks >= 0 ? sinks : -1, accPrecision: precision,
                kvMax: ip.Length > GraphOpParams.FlashAttnExt.Ip.KvMax ? ip[GraphOpParams.FlashAttnExt.Ip.KvMax] : null,
                rowsKind: ip.Length > GraphOpParams.FlashAttnExt.Ip.RowsKind ? rows : null,
                band: ip.Length > GraphOpParams.FlashAttnExt.Ip.Band ? ip[GraphOpParams.FlashAttnExt.Ip.Band] : null,
                rowBucket: ip.Length > GraphOpParams.FlashAttnExt.Ip.RowBucket ? ip[GraphOpParams.FlashAttnExt.Ip.RowBucket] : null,
                rowBand: ip.Length > GraphOpParams.FlashAttnExt.Ip.RowBand ? ip[GraphOpParams.FlashAttnExt.Ip.RowBand] : null,
                scale: scale, maxBias: 0f, softcap: 0f);
        }

        /// <summary>Called with every attention op's ip (and its device band, 0 for none) before it is emitted.</summary>
        protected virtual void ObserveAttention(ReadOnlySpan<long> ip, int band) { }

        // ---- programs and runs

        /// <summary>Marks the program as a step whose products have thousands of rows, a diffusion denoiser's step over a
        /// whole image (<see cref="GraphProgramBuilder.MarkWideTokenProducts"/>). Call it before the first entry.</summary>
        public void MarkWideTokenProducts() => _b.MarkWideTokenProducts();

        /// <summary>A wide program with its family's measured tuning as a key (<see cref="GraphProgram.WideTokenProfile"/>): what
        /// it means on a backend is that backend's lowering policy, which the family registered with it.</summary>
        public void MarkWideTokenProducts(GraphWideTokenProfile profile) => _b.MarkWideTokenProducts(profile);

        /// <summary>The program's NVFP4 products quantize their activation rows to 8 bits
        /// (<see cref="GraphProgramBuilder.MarkQ8Nvfp4Activations"/>). Call it before the first entry.</summary>
        public void MarkQ8Nvfp4Activations() => _b.MarkQ8Nvfp4Activations();

        /// <summary>The program's MXFP4 products quantize their activation rows to 8 bits
        /// (<see cref="GraphProgramBuilder.MarkQ8Mxfp4Activations"/>). Call it before the first entry.</summary>
        public void MarkQ8Mxfp4Activations() => _b.MarkQ8Mxfp4Activations();

        /// <summary>The program carries <see cref="GraphProgram.BackendFusions"/>; before the first entry.</summary>
        public void MarkBackendFusions() => _b.MarkBackendFusions();

        /// <summary>The program carries <see cref="GraphProgram.RowSteps"/>; before the first entry.</summary>
        public void MarkRowSteps() => _b.MarkRowSteps();

        /// <summary>The program carries <see cref="GraphProgram.TokenInt8Activations"/>; before the first entry.</summary>
        public void MarkTokenInt8Activations() => _b.MarkTokenInt8Activations();

        /// <summary>The program carries <see cref="GraphProgram.PromptInt8Activations"/>; before the first entry.</summary>
        public void MarkPromptInt8Activations() => _b.MarkPromptInt8Activations();

        /// <summary>The program carries <see cref="GraphProgram.GroupedRowProducts"/>; before the first entry.</summary>
        public void MarkGroupedRowProducts() => _b.MarkGroupedRowProducts();

        /// <summary>The recorded program (see <see cref="GraphProgramBuilder.ToProgram"/>).</summary>
        public GraphProgram ToProgram(bool replayable, bool reorder = false)
        {
            if (!_b.Recording) throw new InvalidOperationException("a hash-only trace records no program");
            return Program = _b.ToProgram(replayable, reorder);
        }

        /// <summary>Compile the recorded program with <see cref="Executor"/>.</summary>
        public IGraphPlan Compile(bool replayable, bool reorder = false) => Executor.Compile(ToProgram(replayable, reorder));

        /// <summary>This trace's per-run inputs, for a run of several plans together.</summary>
        public GraphRunInputs RunInputs() => new(_inputs.ToArray(), _inputData.ToArray(), _inputBytes.ToArray(), _inputHandles.ToArray());

        /// <summary>Run <paramref name="plan"/> (compiled from this trace or one of the same signature) on this trace's inputs.</summary>
        public virtual bool Run(IGraphPlan plan) => plan.Run(CollectionsMarshal.AsSpan(_inputs), CollectionsMarshal.AsSpan(_inputData),
            CollectionsMarshal.AsSpan(_inputBytes), CollectionsMarshal.AsSpan(_inputHandles));

        public void Dispose()
        {
            foreach (GCHandle pin in _pins) pin.Free();
            _pins.Clear();
        }
    }
}
