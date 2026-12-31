// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using TensorSharp.Graph;

namespace TensorSharp.GGML
{
    /// <summary>How a graph leaf's host bytes are bound (ggml_ops_graph_builder.cpp).</summary>
    public enum GgmlLeafRole
    {
        /// <summary>Read-only: the cached device copy keyed by the host pointer, a zero-copy wrap, or an upload.</summary>
        Weight = 0,
        /// <summary>Read-write state the graph updates in place (KV caches, recurrent states).</summary>
        State = 1,
        /// <summary>Per-run values supplied to <see cref="GgmlGraph.Run"/>.</summary>
        Input = 2,
        /// <summary>Read-write state whose used bytes are produced by this program before they are read.</summary>
        OverwrittenState = 3,
    }

    /// <summary>ggml tensor types used by graph leaves (ggml.h's enum ggml_type).</summary>
    public static class GgmlType
    {
        public const int F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, I32 = 26, I64 = 27, BF16 = 30;
    }

    /// <summary>
    /// One ggml graph built node by node from managed code and run as a whole on the active
    /// device (ggml_ops_graph_builder.cpp). Node handles are small integers in emission order.
    /// After the first <see cref="Run"/> the graph is fixed; later runs replay it with new
    /// inputs. Not thread-safe; one graph is built and run by one thread at a time.
    /// </summary>
    public sealed class GgmlGraph : IDisposable
    {
        private IntPtr _handle;
        private bool _hasCausalMasks;
        private static readonly Lazy<bool> s_overwrittenState = new(() =>
        {
            try { return GgmlNative.TSGgml_GraphSupportsOverwrittenState() != 0; }
            catch (EntryPointNotFoundException) { return false; }
        });

        /// <param name="replayable">True for a graph run more than once (it then keeps its own
        /// compute memory); false borrows the backend's shared compute memory for one run.</param>
        /// <param name="reorder">Let the backend reorder nodes for concurrency (ggml-metal's graph
        /// optimizer); a family opts in where it measures faster.</param>
        public GgmlGraph(int maxNodes, bool replayable = false, bool reorder = false)
            : this(maxNodes, replayable, reorder, wholeCudaReplay: false) { }

        internal GgmlGraph(int maxNodes, bool replayable, bool reorder, bool wholeCudaReplay)
        {
            GgmlNative.EnsureGraphSchema();
            const int Replayable = 1, PreferWholeCudaReplay = 2;
            int replayFlags = replayable ? Replayable | (wholeCudaReplay ? PreferWholeCudaReplay : 0) : 0;
            _handle = GgmlNative.TSGgml_GraphCreate(maxNodes, replayFlags, reorder ? 1 : 0);
            if (_handle == IntPtr.Zero)
                throw new InvalidOperationException("ggml graph creation failed: " + GgmlBasicOps.LastNativeError());
            _censusNodes = maxNodes;
            _censusReplayable = replayable;
            _censusRank = Math.Clamp(GgmlNative.GetActiveRank(), 0, CensusRanks - 1);
            Census(+1);
        }

        // Diagnostics (GgmlBasicOps.LiveGraphCensus): the graphs alive in the process, the node slots their contexts were made
        // for (each a ggml context of about 2 x ggml_tensor_overhead() a slot, malloc'd), the replayable ones (each a CUDA graph
        // instance on ggml_cuda once it replays), by the device each was made on.
        private const int CensusRanks = 16;
        private static readonly long[] s_censusGraphs = new long[CensusRanks], s_censusNodes = new long[CensusRanks],
            s_censusReplayable = new long[CensusRanks], s_censusBuilt = new long[CensusRanks];
        private readonly int _censusNodes, _censusRank;
        private readonly bool _censusReplayable;

        private void Census(int sign)
        {
            System.Threading.Interlocked.Add(ref s_censusGraphs[_censusRank], sign);
            System.Threading.Interlocked.Add(ref s_censusNodes[_censusRank], sign * (long)_censusNodes);
            if (_censusReplayable) System.Threading.Interlocked.Add(ref s_censusReplayable[_censusRank], sign);
            if (sign > 0) System.Threading.Interlocked.Increment(ref s_censusBuilt[_censusRank]);
        }

        /// <summary>Diagnostics: per device, the graphs alive, their node slots, the replayable ones and the graphs built in all.</summary>
        internal static (long Graphs, long NodeSlots, long Replayable, long Built)[] LiveCensus()
        {
            var census = new (long, long, long, long)[CensusRanks];
            for (int r = 0; r < CensusRanks; r++)
                census[r] = (System.Threading.Interlocked.Read(ref s_censusGraphs[r]), System.Threading.Interlocked.Read(ref s_censusNodes[r]),
                    System.Threading.Interlocked.Read(ref s_censusReplayable[r]), System.Threading.Interlocked.Read(ref s_censusBuilt[r]));
            return census;
        }

        public bool IsBuilt { get; private set; }

        /// <summary>The program's products have thousands of rows (<see cref="TensorSharp.Graph.GraphProgram.WideTokenProducts"/>):
        /// on ggml_cuda the run takes the DiT offload's wide routes and the diffusion-transformer regions are served as its
        /// fused nodes. Before the first node.</summary>
        public void MarkWideTokenProducts()
        {
            if (GgmlNative.TSGgml_GraphWideTokenProducts(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph WideTokenProducts failed: " + GgmlBasicOps.LastNativeError());
            WideTokenProducts = true;
        }

        /// <summary>The wide routes of a wide-token program (its profile's, <see cref="GgmlWideTokenLowering"/>), marking it wide
        /// as well. Before the first node.</summary>
        public void MarkWideTokenRoutes(GgmlWideTokenRoutes routes)
        {
            ArgumentNullException.ThrowIfNull(routes);
            if (GgmlNative.TSGgml_GraphWideTokenRoutes(Handle, routes.MinRows, routes.Flags) == 0)
                throw new InvalidOperationException("ggml graph WideTokenRoutes failed: " + GgmlBasicOps.LastNativeError());
            WideTokenProducts = true;
            WideTokenRoutes = routes;
        }

        /// <summary>The native graph was marked wide (<see cref="MarkWideTokenProducts"/> or <see cref="MarkWideTokenRoutes"/>).</summary>
        public bool WideTokenProducts { get; private set; }

        /// <summary>The routes handed to the native graph (<c>TSGgml_GraphWideTokenRoutes</c> takes their
        /// <see cref="GgmlWideTokenRoutes.MinRows"/> and <see cref="GgmlWideTokenRoutes.Flags"/>), or null where it was marked
        /// wide alone or not at all.</summary>
        public GgmlWideTokenRoutes WideTokenRoutes { get; private set; }

        /// <summary>The program's products of these FP4 types quantize their activation rows to 8 bits
        /// (<see cref="TensorSharp.Graph.GraphProgram.Q8Nvfp4Activations"/>, <see cref="TensorSharp.Graph.GraphProgram.Q8Mxfp4Activations"/>):
        /// every such product asks ggml for q8 activations. Before the first node.</summary>
        public void MarkQ8Fp4Activations(bool nvfp4, bool mxfp4)
        {
            int types = (nvfp4 ? 1 : 0) | (mxfp4 ? 2 : 0);
            if (types != 0 && GgmlNative.TSGgml_GraphQ8Nvfp4Activations(Handle, types) == 0)
                throw new InvalidOperationException("ggml graph Q8Nvfp4Activations failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>The backend's fusions of this graph's chains get their allocation dependencies
        /// (<see cref="TensorSharp.Graph.GraphProgram.BackendFusions"/>; ggml-cuda's graph optimizer hook). Before the first node.</summary>
        public void MarkBackendFusions()
        {
            if (GgmlNative.TSGgml_GraphBackendFusions(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph BackendFusions failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>A drafter's step (<see cref="TensorSharp.Graph.IGraphExecutor.Drafting"/>): its proposals are verified, so its
        /// steps of several rows keep ggml's own kernels where the row-invariant steps
        /// (<see cref="GgmlNative.SetRowInvariantDecode"/>) compute each row as a one-row step. Before the first node.</summary>
        public void MarkDrafting()
        {
            if (GgmlNative.TSGgml_GraphDrafting(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph Drafting failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>The program is a decoder's decode step or verify window (<see cref="TensorSharp.Graph.GraphProgram.RowSteps"/>):
        /// with the row-invariant steps on (<see cref="GgmlNative.SetRowInvariantDecode"/>) each of its rows is computed as the
        /// one-row step computes it; every other graph keeps ggml's kernels. Before the first node.</summary>
        public void MarkRowSteps()
        {
            if (GgmlNative.TSGgml_GraphRowSteps(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph RowSteps failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>The graph is one rank's of a ranked run (<see cref="GgmlGraphExecutor.CompileForRank"/>), which executes
        /// ggml's own nodes between the ranks' sums: its regions are lowered to those, never to a DiT offload node. Before
        /// the first node.</summary>
        public void MarkRanked()
        {
            if (GgmlNative.TSGgml_GraphRanked(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph Ranked failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>The program's products of group-256 INT4 weights take int8 activations a token
        /// (<see cref="TensorSharp.Graph.GraphProgram.TokenInt8Activations"/>), where the backend has kernels for them. Before the
        /// first node.</summary>
        public void MarkTokenInt8Activations()
        {
            if (GgmlNative.TSGgml_GraphTokenInt8Activations(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph TokenInt8Activations failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>The program's dense products of many rows may round them to INT8
        /// (<see cref="TensorSharp.Graph.GraphProgram.PromptInt8Activations"/>), where the backend has kernels that gain by it. Before the
        /// first node.</summary>
        public void MarkPromptInt8Activations()
        {
            if (GgmlNative.TSGgml_GraphPromptInt8Activations(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph PromptInt8Activations failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>The program's products of a few rows with several quantized matrices may run as one node
        /// (<see cref="TensorSharp.Graph.GraphProgram.GroupedRowProducts"/>), where the backend has a kernel for it. Before the first
        /// node.</summary>
        public void MarkGroupedRowProducts()
        {
            if (GgmlNative.TSGgml_GraphGroupedRowProducts(Handle, 1) == 0)
                throw new InvalidOperationException("ggml graph GroupedRowProducts failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>Whether <paramref name="backend"/>'s device runs those products on kernels for them (tsg_int4_groups.h).</summary>
        internal static bool TakesTokenInt8Products(GgmlBackendType backend)
        {
            if (backend is not (GgmlBackendType.Metal or GgmlBackendType.Cuda)) return false;
            // An executor may be made for a backend this process does not run (its capabilities read beside another's).
            try { GgmlBasicOps.EnsureBackendAvailable(backend); }
            catch (Exception ex) when (ex is PlatformNotSupportedException or InvalidOperationException) { return false; }
            return GgmlNative.TSGgml_TokenInt8Products() != 0;
        }

        /// <summary>Nodes emitted so far.</summary>
        public int NodeCount { get; private set; }

        public unsafe int Leaf(GgmlLeafRole role, int type, ReadOnlySpan<long> ne, IntPtr data, long bytes)
        {
            if (role == GgmlLeafRole.OverwrittenState && !s_overwrittenState.Value)
                role = GgmlLeafRole.State;
            fixed (long* pne = ne)
                return Check(GgmlNative.TSGgml_GraphLeaf(Handle, (int)role, type, ne.Length, pne, data, bytes), "leaf");
        }

        public int Op(GgmlGraphOp op, int a) => Op(op, stackalloc[] { a });

        public int Op(GgmlGraphOp op, int a, int b) => Op(op, stackalloc[] { a, b });

        public int Op(GgmlGraphOp op, int a, int b, int c) => Op(op, stackalloc[] { a, b, c });

        public unsafe int Op(GgmlGraphOp op, ReadOnlySpan<int> srcs, ReadOnlySpan<long> ip = default, ReadOnlySpan<float> fp = default)
        {
            fixed (int* ps = srcs)
            fixed (long* pi = ip)
            fixed (float* pf = fp)
                return Check(GgmlNative.TSGgml_GraphOp(Handle, (int)op, ps, srcs.Length, pi, ip.Length, pf, fp.Length), op.ToString());
        }

        /// <summary>A fused region of <paramref name="kind"/> (GraphFusion) begins: true when a kernel of the backend's computes
        /// it (its ops up to <see cref="FusedEnd"/> are numbered but not built).</summary>
        public bool FusedBegin(int kind, ReadOnlySpan<int> srcs, ReadOnlySpan<long> ip, ReadOnlySpan<float> fp)
            => FusedBegin(kind, srcs, ip, fp, out _);

        /// <summary>As <see cref="FusedBegin(int, ReadOnlySpan{int}, ReadOnlySpan{long}, ReadOnlySpan{float})"/>;
        /// <paramref name="lowered"/> is true when the backend builds the region as other graph nodes instead of its ops
        /// (GraphFusion.DitAttention: MiniMax-H3's attention nodes), which does not count as served.</summary>
        public unsafe bool FusedBegin(int kind, ReadOnlySpan<int> srcs, ReadOnlySpan<long> ip, ReadOnlySpan<float> fp, out bool lowered)
        {
            fixed (int* ps = srcs)
            fixed (long* pi = ip)
            fixed (float* pf = fp)
            {
                int served = GgmlNative.TSGgml_GraphFusedBegin(Handle, kind, ps, srcs.Length, pi, ip.Length, pf, fp.Length);
                if (served < 0) throw new InvalidOperationException("ggml graph fused region failed: " + GgmlBasicOps.LastNativeError());
                lowered = served == 2;
                return served == 1;
            }
        }

        /// <summary>The innermost open region ends with <paramref name="results"/>.</summary>
        public unsafe void FusedEnd(ReadOnlySpan<int> results)
        {
            fixed (int* pr = results)
                if (GgmlNative.TSGgml_GraphFusedEnd(Handle, pr, results.Length) == 0)
                    throw new InvalidOperationException("ggml graph fused region end failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>ne0..ne3, nb0..nb3 and the ggml type of a node.</summary>
        public unsafe (long[] Ne, long[] Nb, int Type) Shape(int node)
        {
            long* ne = stackalloc long[4];
            long* nb = stackalloc long[4];
            int type;
            if (GgmlNative.TSGgml_GraphShape(Handle, node, ne, nb, &type) == 0)
                throw new InvalidOperationException("ggml graph shape query failed: " + GgmlBasicOps.LastNativeError());
            return (new[] { ne[0], ne[1], ne[2], ne[3] }, new[] { nb[0], nb[1], nb[2], nb[3] }, type);
        }

        /// <summary>Download <paramref name="node"/> into <paramref name="data"/> after every run.</summary>
        public void Output(int node, IntPtr data, long bytes)
        {
            if (GgmlNative.TSGgml_GraphOutput(Handle, node, data, bytes) == 0)
                throw new InvalidOperationException("ggml graph output failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>Leave outputs <paramref name="outputs"/> (by their <see cref="Output"/> order) on the device in the next runs
        /// (empty: none): a layer split's stage rows for <see cref="HandOff"/>.</summary>
        public void KeepOutputs(int[] outputs)
        {
            outputs ??= Array.Empty<int>();
            if (GgmlNative.TSGgml_GraphKeepOutputs(Handle, outputs, outputs.Length) == 0)
                throw new InvalidOperationException("ggml graph keep-outputs failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>A copy of kept output <paramref name="output"/> of the last run on device <paramref name="targetRank"/>, ordered
        /// behind that run on the devices (the host waits for nothing); <see cref="IntPtr.Zero"/> where the backend cannot.
        /// <paramref name="path"/>: 1 within one device, 2 peer to peer, 3 through the link's page-locked buffer.</summary>
        public IntPtr HandOff(int output, int targetRank, out int path) => GgmlNative.TSGgml_GraphHandOff(Handle, output, targetRank, out path);

        /// <summary>Run <paramref name="node"/> for its side effect (a cache or state write).</summary>
        public void Effect(int node)
        {
            if (GgmlNative.TSGgml_GraphEffect(Handle, node) == 0)
                throw new InvalidOperationException("ggml graph effect failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>Place <paramref name="node"/>'s result in <paramref name="baseLeaf"/>'s buffer at
        /// <paramref name="offset"/> bytes (an in-place state update); <paramref name="fallback"/> (a copy
        /// of the state out of the result) runs instead when the base is not in a persistent buffer.</summary>
        public void Alias(int node, int baseLeaf, long offset, int fallback)
        {
            if (GgmlNative.TSGgml_GraphAlias(Handle, node, baseLeaf, offset, fallback) == 0)
                throw new InvalidOperationException("ggml graph alias failed: " + GgmlBasicOps.LastNativeError());
        }

        /// <summary>Run the graph with this run's input values. False (with the native error) when it failed.</summary>
        public unsafe bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes)
        {
            if (inputs.Length != data.Length || inputs.Length != bytes.Length)
                throw new ArgumentException("one data pointer and byte count per input");
            int ok;
            fixed (int* pi = inputs)
            fixed (IntPtr* pd = data)
            fixed (long* pb = bytes)
                ok = GgmlNative.TSGgml_GraphRun(Handle, pi, (void**)pd, pb, inputs.Length);
            IsBuilt = true;
            return ok != 0;
        }

        /// <summary>Run a graph without inputs or outputs; on ggml_metal it may return with its work queued
        /// (TSGgml_GraphRunQueued). False (with the native error) when it failed.</summary>
        public bool RunQueued()
        {
            int ok = GgmlNative.TSGgml_GraphRunQueued(Handle);
            IsBuilt = true;
            return ok != 0;
        }

        /// <summary>Point the built graph at other host memory for its states: <paramref name="data"/>, each of
        /// <paramref name="bytes"/>, in the order their leaves were added (TSGgml_GraphRebindStates). The next runs are those of a
        /// graph built over them. False (with the native error), and the graph as it was, where the backend or a state refuses.</summary>
        internal unsafe bool TryRebindStates(ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes)
        {
            if (data.Length != bytes.Length) throw new ArgumentException("one byte count per state", nameof(bytes));
            fixed (IntPtr* pd = data)
            fixed (long* pb = bytes)
                return GgmlNative.TSGgml_GraphRebindStates(Handle, (void**)pd, pb, data.Length) != 0;
        }

        /// <summary>The next run's inputs whose handle is a <see cref="HostTableRead"/> take its rows: a graph that pauses for host
        /// experts on ggml_cuda, and one with nodes of TensorSharp's own on ggml_metal, starts while they are read; any other
        /// waits for them.</summary>
        internal unsafe bool SetLateInputs(ReadOnlySpan<int> inputs, ReadOnlySpan<object> handles)
        {
            int count = 0;
            foreach (object handle in handles)
                if (handle is HostTableRead) count++;
            if (count == 0) return true;
            int* nodes = stackalloc int[count];
            IntPtr* reads = stackalloc IntPtr[count];
            for (int i = 0, at = 0; i < handles.Length; i++)
                if (handles[i] is HostTableRead read) (nodes[at], reads[at++]) = (inputs[i], read.Handle);
            return GgmlNative.TSGgml_GraphLateInputs(Handle, nodes, reads, count) != 0;
        }

        internal unsafe bool SetCausalMasks(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes,
            ReadOnlySpan<object> handles)
        {
            if (!handles.IsEmpty && (handles.Length != inputs.Length || handles.Length != data.Length || handles.Length != bytes.Length))
                throw new ArgumentException("one handle per input", nameof(handles));
            int count = 0;
            foreach (object handle in handles)
                if (handle is CausalMaskInput) count++;
            if (count == 0 && !_hasCausalMasks) return true;

            const int fields = 6;
            Span<int> descriptors = count <= 32 ? stackalloc int[fields * count] : new int[fields * count];
            int at = 0;
            for (int i = 0; i < handles.Length; i++)
            {
                if (handles[i] is not CausalMaskInput mask) continue;
                if (data[i] != IntPtr.Zero || bytes[i] != mask.Values * sizeof(ushort))
                    throw new ArgumentException("a structural causal mask supplies its shape and no host bytes", nameof(handles));
                descriptors[at++] = inputs[i];
                descriptors[at++] = mask.Width;
                descriptors[at++] = mask.Count;
                descriptors[at++] = mask.Start;
                descriptors[at++] = mask.Floor;
                descriptors[at++] = mask.BlockSize;
            }
            fixed (int* masks = descriptors)
            {
                if (GgmlNative.TSGgml_GraphCausalMasks(Handle, masks, count) == 0) return false;
            }
            _hasCausalMasks = count != 0;
            return true;
        }

        /// <summary>
        /// One tensor-parallel step: <paramref name="graphs"/>[r], built on rank r, runs with input set r, all ranks
        /// segment by segment, and each <see cref="GgmlGraphOp"/> 57 (all-reduce) partial is summed in place across the
        /// ranks between segments (the context's device collective; exactly in F32 when <paramref name="exactF32"/>).
        /// False (with the native error) when any rank failed.
        /// </summary>
        public static bool RunRanked(GgmlGraph[] graphs, int[][] inputs, IntPtr[][] data, long[][] bytes, bool exactF32)
            => RunRanked(graphs, inputs, data, bytes, exactF32, null, out _);

        /// <summary>The state of one distributed ranked run's cross-node reducer, reached from the native callback.</summary>
        private sealed class CrossNode
        {
            public Action<float[], int> Reduce;
            public float[] Scratch = Array.Empty<float>();
            public Exception Failure;
        }

        /// <summary>The native callback of <see cref="CrossNode"/>: the node's partial through the reducer, in place; 0 on failure
        /// (no exception crosses the ABI).</summary>
        [UnmanagedCallersOnly(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static unsafe int ReduceAcrossNodes(IntPtr user, float* values, int count)
        {
            var state = (CrossNode)GCHandle.FromIntPtr(user).Target!;
            try
            {
                if (count < 0) return 0;
                if (state.Scratch.Length < count) state.Scratch = new float[count];
                new ReadOnlySpan<float>(values, count).CopyTo(state.Scratch);
                state.Reduce(state.Scratch, count);
                state.Scratch.AsSpan(0, count).CopyTo(new Span<float>(values, count));
                return 1;
            }
            catch (Exception e)
            {
                state.Failure ??= e;
                return 0;
            }
        }

        /// <summary>
        /// <see cref="RunRanked(GgmlGraph[], int[][], IntPtr[][], long[][], bool)"/> of one node of a multi-node group
        /// (<paramref name="crossNode"/> non-null): each all-reduce partial, summed over this node's ranks, is summed over the nodes
        /// by <paramref name="crossNode"/> before the ranks read it (TSGgml_GraphRunRankedDistributed). <paramref name="failure"/>:
        /// what the reducer threw, where it did.
        /// </summary>
        public static unsafe bool RunRanked(GgmlGraph[] graphs, int[][] inputs, IntPtr[][] data, long[][] bytes, bool exactF32,
            Action<float[], int> crossNode, out Exception failure)
        {
            failure = null;
            ArgumentNullException.ThrowIfNull(graphs);
            int n = graphs.Length;
            if (inputs.Length != n || data.Length != n || bytes.Length != n)
                throw new ArgumentException("one input set per graph");
            var handles = new IntPtr[n];
            var pins = new System.Runtime.InteropServices.GCHandle[3 * n];
            var pi = new IntPtr[n];
            var pd = new IntPtr[n];
            var pb = new IntPtr[n];
            var counts = new int[n];
            try
            {
                for (int r = 0; r < n; r++)
                {
                    if (inputs[r].Length != data[r].Length || inputs[r].Length != bytes[r].Length)
                        throw new ArgumentException("one data pointer and byte count per input");
                    handles[r] = graphs[r].Handle;
                    counts[r] = inputs[r].Length;
                    pins[3 * r] = System.Runtime.InteropServices.GCHandle.Alloc(inputs[r], System.Runtime.InteropServices.GCHandleType.Pinned);
                    pins[3 * r + 1] = System.Runtime.InteropServices.GCHandle.Alloc(data[r], System.Runtime.InteropServices.GCHandleType.Pinned);
                    pins[3 * r + 2] = System.Runtime.InteropServices.GCHandle.Alloc(bytes[r], System.Runtime.InteropServices.GCHandleType.Pinned);
                    pi[r] = pins[3 * r].AddrOfPinnedObject();
                    pd[r] = pins[3 * r + 1].AddrOfPinnedObject();
                    pb[r] = pins[3 * r + 2].AddrOfPinnedObject();
                }
                int ok;
                var state = crossNode == null ? null : new CrossNode { Reduce = crossNode };
                GCHandle stateHandle = state == null ? default : GCHandle.Alloc(state);
                try
                {
                    fixed (IntPtr* ph = handles)
                    fixed (IntPtr* ppi = pi)
                    fixed (IntPtr* ppd = pd)
                    fixed (IntPtr* ppb = pb)
                    fixed (int* pc = counts)
                        ok = state == null
                            ? GgmlNative.TSGgml_GraphRunRanked(ph, n, ppi, ppd, ppb, pc, exactF32 ? 1 : 0)
                            : GgmlNative.TSGgml_GraphRunRankedDistributed(ph, n, ppi, ppd, ppb, pc, exactF32 ? 1 : 0,
                                &ReduceAcrossNodes, GCHandle.ToIntPtr(stateHandle));
                }
                finally
                {
                    if (stateHandle.IsAllocated) stateHandle.Free();
                }
                failure = state?.Failure;
                foreach (GgmlGraph g in graphs) g.IsBuilt = true;
                return ok != 0;
            }
            finally
            {
                foreach (var pin in pins) if (pin.IsAllocated) pin.Free();
            }
        }

        /// <summary>Greedy-head rows (<see cref="GgmlGraphOp.TopK"/> with ip[1] = 1) whose id the host took from their full
        /// logits since the process started: every candidate tied, or the row held a NaN or an infinity. For tests.</summary>
        public static long GreedyFullRows => GgmlNative.TSGgml_GreedyFullRows();

        /// <summary>Whether a STATE leaf lives in device memory that outlives the run.</summary>
        public bool IsResident(int leaf) => GgmlNative.TSGgml_GraphLeafIsResident(Handle, leaf) != 0;

        private static bool s_noCensus;

        /// <summary>What one run of the built graph evaluates and moves (TSGgml_GraphCensus): its ggml nodes (those it had for the
        /// allocator alone included), those that run a kernel, the leaves every run uploads besides its inputs and their bytes, the
        /// state leaves it downloads and their bytes, the device bytes it keeps for its intermediates between runs, and the nodes
        /// whose results start off a cache line (both 0 from a native library that does not report them). Null before the graph is
        /// built (on its first run) or with a native library that has no census.</summary>
        public unsafe long[] Census()
        {
            if (_handle == IntPtr.Zero || !IsBuilt || s_noCensus) return null;
            long* values = stackalloc long[8];
            values[6] = values[7] = 0;
            try
            {
                int written = GgmlNative.TSGgml_GraphCensus(_handle, values, 8);
                return written >= 6 ? new System.ReadOnlySpan<long>(values, 8).ToArray() : null;
            }
            catch (EntryPointNotFoundException)
            {
                s_noCensus = true;
                return null;
            }
        }

        private IntPtr Handle => _handle != IntPtr.Zero ? _handle : throw new ObjectDisposedException(nameof(GgmlGraph));

        private int Check(int node, string what)
        {
            if (node < 0)
                throw new InvalidOperationException($"ggml graph {what} failed: {GgmlBasicOps.LastNativeError()}");
            NodeCount = node + 1;
            return node;
        }

        public void Dispose()
        {
            if (_handle == IntPtr.Zero) return;
            GgmlNative.TSGgml_GraphFree(_handle);
            _handle = IntPtr.Zero;
            Census(-1);
        }
    }

    internal static partial class GgmlNative
    {
        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial IntPtr TSGgml_GraphCreate(int maxNodes, int replayable, int reorder);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_GraphFree(IntPtr graph);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_CudaGraphCensus(long* output, int count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphLeaf(IntPtr graph, int role, int type, int nd, long* ne, IntPtr data, long bytes);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphSupportsOverwrittenState();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphOp(IntPtr graph, int op, int* srcs, int nsrc, long* ip, int nip, float* fp, int nfp);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphShape(IntPtr graph, int node, long* ne, long* nb, int* type);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphOutput(IntPtr graph, int node, IntPtr data, long bytes);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphEffect(IntPtr graph, int node);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphKeepOutputs(IntPtr graph, int[] outputs, int n);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial IntPtr TSGgml_GraphHandOff(IntPtr graph, int output, int targetRank, out int path);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_DeviceRowsRegister(IntPtr rows, IntPtr token);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_DeviceRowsUnregister(IntPtr token);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_DeviceRowsDownload(IntPtr rows, IntPtr host, long bytes);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_DeviceRowsFree(IntPtr rows);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_TestStageStagingCap(long bytes);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_TestStageStagingCensus(out long held, out long most, out long sliced);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphRun(IntPtr graph, int* inputs, void** data, long* bytes, int ninputs);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphCausalMasks(IntPtr graph, int* masks, int count);
        [LibraryImport(DllName)]
        internal static unsafe partial int TSGgml_GraphLateInputs(IntPtr graph, int* nodes, IntPtr* reads, int count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphRunQueued(IntPtr graph);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphRebindStates(IntPtr graph, void** data, long* bytes, int n);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial void TSGgml_GraphQueuedRunCounters(long* counters3);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_GraphDelayQueuedRuns(int milliseconds);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphMetalCausalMasksSupported();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_GraphOverlapSteps(int open);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphRunRanked(IntPtr* graphs, int nranks, IntPtr* inputs, IntPtr* data, IntPtr* bytes,
            int* ninputs, int exactF32);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphRunRankedDistributed(IntPtr* graphs, int nranks, IntPtr* inputs, IntPtr* data,
            IntPtr* bytes, int* ninputs, int exactF32, delegate* unmanaged[Cdecl]<IntPtr, float*, int, int> crossNode, IntPtr user);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphLeafIsResident(IntPtr graph, int node);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphCensus(IntPtr graph, long* values, int count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_GreedyFullRows();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphAlias(IntPtr graph, int node, int baseLeaf, long offset, int fallback);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphFusedBegin(IntPtr graph, int kind, int* srcs, int nsrc, long* ip, int nip, float* fp, int nfp);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphFusedEnd(IntPtr graph, int* results, int nresults);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphWideTokenProducts(IntPtr graph, int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphWideTokenRoutes(IntPtr graph, long minRows, int flags);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_FlashAttnSupported(long headDim, long qRows, long kvRows, long heads, int kvType,
            long maskCols, long maskRows, int prec);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphQ8Nvfp4Activations(IntPtr graph, int types);
        [LibraryImport(DllName)]
        internal static partial int TSGgml_GraphBackendFusions(IntPtr graph, int on);
        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphDrafting(IntPtr graph, int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphRowSteps(IntPtr graph, int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphRanked(IntPtr graph, int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphTokenInt8Activations(IntPtr graph, int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphPromptInt8Activations(IntPtr graph, int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GraphGroupedRowProducts(IntPtr graph, int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_CudaStepNodes(int which);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_TokenInt8Products();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_PackedInt4Copies(long* bytes);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_MetalBlockQuantProducts();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_SetMetalGroupedExperts(int mode);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GetMetalGroupedExperts();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_SetMetalStepKernels(int mask);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_GetMetalStepKernels();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalStepKernelsRun();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalKernelsLeftOut();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalDeltaNetStepRuns(int whatever_the_parts);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalDeltaProductRuns();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalStepAttentionRuns(int whatever_the_parts);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalFullAttentionRuns(int whatever_the_parts);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalPromptAttentionRuns(int whatever_the_parts);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_MetalPromptAttentionNodes(int which);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalStepAttentionTakes(int head_dim, int heads, int kv_heads);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalDeltaNetBlocksRun();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_MetalStepNodes(int which);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_MetalPromptExperts();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial void TSGgml_MetalPromptExpertsEnable(int on);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_MetalPromptExpertLayers();

        [LibraryImport(DllName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphPreloadWeights(GgmlPreloadWeight* items, int count, string tag, int* uploaded);

        [LibraryImport(DllName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_GraphPreloadWideWeights(GgmlPreloadWeight* items, int count, string tag, int flags,
            int* uploaded, int* rotated);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial int TSGgml_Int8RotAvailable();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static partial long TSGgml_Int8RotFormBytes(IntPtr data, int type, long k, long n, int flags);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_Int8RotRegisterCodes(IntPtr codes, IntPtr scales, int group, long k, long n);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial void TSGgml_Int8RotUnregisterCodes(IntPtr codes);

        [LibraryImport(DllName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_PreloadWeightFiles(GgmlFileWeight* items, int count, IntPtr* paths, int pathCount,
            int threads, long mappedBytes, string tag, int* resident, int* uploaded, long* uploadedBytes, int* droppedCache);

        [LibraryImport(DllName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        internal static unsafe partial int TSGgml_PreloadWeightFilePieces(GgmlFileWeight* items, int count, GgmlFilePiece* pieces,
            int pieceCount, IntPtr* paths, int pathCount, int threads, long mappedBytes, string tag, int* resident, int* uploaded,
            long* uploadedBytes, int* droppedCache);
    }

    /// <summary>One piece of a weight TSGgml_PreloadWeightFilePieces assembles on its device (ggml_ops_weight_files.cpp's
    /// TSGgmlFilePiece).</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct GgmlFilePiece
    {
        public int Item;
        public int Path;
        public long FileOffset;
        public long TensorOffset;
        public long Length;
        public long SourceRow;
        public long RowBytes;
        public long Group;
    }

    /// <summary>One weight of TSGgml_PreloadWeightFiles (ggml_ops_weight_files.cpp's TSGgmlFileWeight): the key of its device
    /// copy, its host bytes and their count, the ggml type and extents, the device slot that holds it, and the file (an index
    /// into the call's paths; -1: written from the host bytes) and offset its bytes are at.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct GgmlFileWeight
    {
        public IntPtr Key;
        public IntPtr Host;
        public long Bytes;
        public int Type;
        public int Nd;
        public fixed long Ne[4];
        public int Rank;
        public int Path;
        public long Offset;
        public int Packed;
        public int Reserved;
    }

    /// <summary>One weight of TSGgml_GraphPreloadWeights (ggml_ops_graph_builder.cpp's TSGgmlPreloadWeight): its host bytes,
    /// their count, the ggml type and up to four extents.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct GgmlPreloadWeight
    {
        public IntPtr Data;
        public long Bytes;
        public int Type;
        public int Nd;
        public fixed long Ne[4];
    }
}
