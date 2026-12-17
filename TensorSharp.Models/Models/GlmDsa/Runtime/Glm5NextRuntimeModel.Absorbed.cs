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

namespace TensorSharp.Models
{
    /// <summary>
    /// The MLA layers' absorbed per-head weights <c>attn_k_b</c> [key_mla, latent, heads] and <c>attn_v_b</c> [latent, value_mla,
    /// heads], which the family multiplies in F32 (decision D19; quantized in the checkpoint, Q8_0 in UD-Q3_K_XL). On the GGML
    /// backends they are made where the graphs read them (stage S9, docs/design/glm53flash-unified.md): the checkpoint's rows stay
    /// in the model file's mapping (file-backed), and one program a device dequantizes them once (<see cref="GraphOp.GetRows"/>
    /// over every row, the same F32 values as the host's dequantization) into an F32 tensor the step graphs bind as a read-only
    /// state, whose device copy is the only one written. On ggml_cuda and ggml_vulkan the host pages of that tensor are never
    /// touched: before, each MLA layer's 64 MiB of F32 lived in anonymous host memory beside its device copy (738 MB on GLM-5.3
    /// Flash's 22 tensors, most of the runtime's anonymous memory above the legacy's on ggml_cuda layer split 4). Under tensor
    /// parallelism each rank's tensor holds its heads (the checkpoint's rows of a contiguous head block, contiguous in the file).
    /// Elsewhere (the managed executor, MLX, the CUDA executor) they load as F32 host tensors as before.
    /// </summary>
    internal sealed partial class Glm5NextRuntimeModel
    {
        /// <summary>Tests: whether the absorbed weights are made on the devices (null: on the GGML backends), to hold the two paths
        /// to each other.</summary>
        internal static readonly System.Threading.AsyncLocal<bool?> AbsorbedOnDeviceForTests = new();

        private readonly bool? _absorbedOnDeviceForTests = AbsorbedOnDeviceForTests.Value;

        /// <summary>Whether this model makes the absorbed weights on its GGML devices (decided once, before the weights load).</summary>
        private bool AbsorbedOnDevice => IsGgmlBackend && (_absorbedOnDeviceForTests ?? true);

        private static readonly string[] AbsorbedParts = { "attn_k_b.weight", "attn_v_b.weight" };

        private static bool IsAbsorbedName(string name)
            => name.EndsWith(".attn_k_b.weight", StringComparison.Ordinal) || name.EndsWith(".attn_v_b.weight", StringComparison.Ordinal);

        /// <summary>Per absorbed weight, per local rank (one where the layer is not sharded: one device, a whole-layer stage, the
        /// NextN draft layer), the F32 tensor the graphs bind, written on its device by <see cref="MakeAbsorbedOnDevices"/>.</summary>
        private readonly Dictionary<string, Tensor[]> _absorbed = new();

        /// <summary>Per absorbed weight and local rank, the checkpoint's rows the rank's tensor is made from (views of the model
        /// file's mapping, or a copy where the file is not mapped), until they are made.</summary>
        private readonly Dictionary<string, QuantizedWeight[]> _absorbedSource = new();

        /// <summary>
        /// The absorbed weights of every MLA layer this process holds (and the NextN draft layer's when it loads): the rows of the
        /// rank's heads in the checkpoint, and the F32 tensor on the rank's device each becomes. Called from
        /// <see cref="PrepareLoadedWeights"/> (the mesh is built; the base loader skipped these tensors, <see cref="ShouldLoadWeight"/>).
        /// </summary>
        private void PlanAbsorbedOnDevices()
        {
            Glm5NextSpec p = Spec;
            int ranks = Mesh.TensorParallel;
            for (int l = 0; l < p.Layers + DraftLayerCount; l++)
            {
                bool draft = l >= p.Layers;
                if (!draft && (p.IsKda[l] || !OwnsLayer(l))) continue;
                if (draft && LayerPlacement != null && !LayerPlacement.IsLast) continue;
                // The draft layer runs unsharded on the last stage's first rank (the runtime's draft layer under per-rank graphs).
                int stage = draft ? Mesh.Stages - 1 : Mesh.StageOf(l), holders = draft ? 1 : ranks;
                foreach (string part in AbsorbedParts)
                {
                    string name = LayerName(l, part);
                    if (!_gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.Shape.Length != 3 || (int)info.Shape[2] != p.Heads)
                        throw new NotSupportedException($"{Family}: {name} is not a [., ., {p.Heads}] tensor.");
                    long ne0 = (long)info.Shape[0], perHead = (long)info.Shape[1];
                    long rowBytes = NativeDequant.RowSize((int)info.Type, ne0), headBytes = rowBytes * perHead;
                    long total = _gguf.GetTensorByteCount(info);
                    if (headBytes * p.Heads != total)
                        throw new NotSupportedException($"{Family}: {name} holds {total} bytes, not {p.Heads} heads of {perHead} rows of {ne0}.");
                    IntPtr mapped = _gguf.TryGetTensorDataPointer(info, out IntPtr ptr) ? ptr : IntPtr.Zero;
                    if (mapped == IntPtr.Zero)
                    {
                        mapped = QuantizedWeight.AllocateBuffer(total);
                        _gguf.ReadTensorDataToNative(info, mapped, total);
                        _absorbedCopies.Add(mapped);
                    }
                    var sources = new QuantizedWeight[holders];
                    var tensors = new Tensor[holders];
                    for (int r = 0; r < holders; r++)
                    {
                        (int global, int degree) = draft ? (0, 1) : RankOf(r);
                        int heads = p.Heads / degree;
                        IntPtr at = mapped + (nint)((long)global * heads * headBytes);
                        sources[r] = QuantizedWeight.CreateExternalView(at, heads * headBytes, (int)info.Type, ne0, perHead * heads, _gguf);
                        // Sizes [heads, per-head rows, ne0]: the F32 host tensor's layout before (Extents: [ne0, rows, heads]).
                        tensors[r] = new Tensor(Mesh.Allocator(stage, r), DType.Float32, heads, perHead, ne0);
                    }
                    _absorbedSource[name] = sources;
                    _absorbed[name] = tensors;
                }
            }
        }

        /// <summary>Copies of the checkpoint's rows where the model file is not mapped (freed once made).</summary>
        private readonly List<IntPtr> _absorbedCopies = new();

        /// <summary>
        /// Each device's absorbed weights, made by one program a device (stage, rank): every row of the checkpoint's rank slice
        /// through <see cref="GraphOp.GetRows"/> (the backend's dequantization, F32 out) into the rank's tensor, bound as a state
        /// (its device copy is written; the host pages of a GGML GPU device's tensor are never touched). The checkpoint rows'
        /// own device copies are dropped afterwards (the weights' bytes in VRAM are the F32 tensors', as before).
        /// </summary>
        private void MakeAbsorbedOnDevices()
        {
            if (_absorbed.Count == 0) return;
            long maxRows = 0;
            foreach (QuantizedWeight[] sources in _absorbedSource.Values)
                foreach (QuantizedWeight s in sources) maxRows = Math.Max(maxRows, s.Ne1);
            var ids = new int[maxRows];
            for (int i = 0; i < ids.Length; i++) ids[i] = i;
            GCHandle pin = GCHandle.Alloc(ids, GCHandleType.Pinned);
            var ranges = new List<(IntPtr, long)>();
            try
            {
                for (int stage = 0; stage < Mesh.Stages; stage++)
                    for (int rank = 0; rank < Mesh.TensorParallel; rank++)
                    {
                        var g = new GraphProgramBuilder(record: true);
                        int idsNode = g.Leaf(GraphLeafRole.Input, GraphFormat.I32, stackalloc long[] { maxRows }, IntPtr.Zero, 0);
                        int writes = 0;
                        foreach (var (name, tensors) in _absorbed)
                        {
                            if (rank >= tensors.Length || !ReferenceEquals(tensors[rank].Allocator, Mesh.Allocator(stage, rank))) continue;
                            QuantizedWeight source = _absorbedSource[name][rank];
                            Tensor target = tensors[rank];
                            long ne0 = source.Ne0, rows = source.Ne1;
                            int weight = g.Leaf(GraphLeafRole.Weight, source.GgmlType, stackalloc long[] { ne0, rows }, source.Data, source.RawBytes, source);
                            int select = rows == maxRows ? idsNode
                                : g.Op(GraphOp.View, stackalloc[] { idsNode }, stackalloc long[] { 1, rows, 1, 1, 1, rows * sizeof(int), 0, 0, 0 });
                            int values = g.Op(GraphOp.GetRows, weight, select);                                              // [ne0, rows] F32
                            int state = g.Leaf(GraphLeafRole.State, GraphFormat.F32, stackalloc long[] { ne0, rows }, LeafIdentityOf(target),
                                target.Storage.ByteLength, handle: target);
                            g.Effect(g.Op(GraphOp.Cpy, values, state));
                            ranges.Add((source.Data, source.RawBytes));
                            writes++;
                        }
                        if (writes == 0) continue;
                        if (Mesh.Stages > 1) EnterGraphStage(stage);
                        try
                        {
                            using IGraphPlan plan = CompileForDevice(g.ToProgram(replayable: false, reorder: false), stage, rank);
                            if (!plan.Run(stackalloc[] { idsNode }, stackalloc[] { pin.AddrOfPinnedObject() }, stackalloc[] { maxRows * sizeof(int) }))
                                throw new InvalidOperationException($"{Family}: making the absorbed MLA weights on device (stage {stage}, rank {rank}) failed: {plan.LastError}");
                        }
                        finally
                        {
                            if (Mesh.Stages > 1) EnterGraphStage(0);
                        }
                    }
            }
            finally
            {
                pin.Free();
            }
            // The checkpoint rows' device copies (keyed by their bytes in the mapping) go; the rows stay in the file.
            if (IsGgmlBackend) TensorSharp.GGML.GgmlBasicOps.ReleaseHostRanges(ranges, Array.Empty<IntPtr>());
            foreach (QuantizedWeight[] sources in _absorbedSource.Values)
                foreach (QuantizedWeight s in sources) s.Dispose();
            _absorbedSource.Clear();
            foreach (IntPtr copy in _absorbedCopies) QuantizedWeight.FreeBuffer(copy);
            _absorbedCopies.Clear();
        }

        private IntPtr LeafIdentityOf(Tensor t) => GraphExecutor.Capabilities.BindsHostPointers
            ? TensorComputePrimitives.GetStoragePointer(t)
            : GraphIdentity.Of(t.Storage, t.StorageOffset);

        /// <summary>The absorbed weight <paramref name="part"/> of <paramref name="layer"/> as <paramref name="step"/>'s rank reads it:
        /// the device-made tensor (a read-only state) where this model makes them, else the weight.</summary>
        private int AbsorbedWeight(GraphStep step, int layer, string part)
        {
            string name = LayerName(layer, part);
            if (!_absorbed.TryGetValue(name, out Tensor[] tensors)) return step.Weight(name);
            Tensor t = tensors[tensors.Length == 1 ? 0 : step.RankIndex];
            return step.State(t, GraphFormat.F32, t.Sizes[2], t.Sizes[1], t.Sizes[0]);
        }

        private bool HasAbsorbed(string name) => _absorbed.ContainsKey(name);

        /// <summary>Tests: the absorbed weights made on the devices (0: loaded as F32 host tensors).</summary>
        internal int AbsorbedOnDeviceCountForTests => _absorbed.Count;

        private void DisposeAbsorbed()
        {
            foreach (Tensor[] tensors in _absorbed.Values)
                foreach (Tensor t in tensors) t?.Dispose();
            _absorbed.Clear();
            foreach (QuantizedWeight[] sources in _absorbedSource.Values)
                foreach (QuantizedWeight s in sources) s?.Dispose();
            _absorbedSource.Clear();
            foreach (IntPtr copy in _absorbedCopies) QuantizedWeight.FreeBuffer(copy);
            _absorbedCopies.Clear();
        }
    }
}
