// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// Gated DeltaNet on the GGML backends: each rank's block is one native graph
    /// (<c>TSGgml_Qwen35GdnLayerTP</c>: input RMSNorm, the packed in-projection, ssm_conv,
    /// SiLU, q/k L2-norm, ggml_gated_delta_net, the gated RMSNorm and the SiLU(z) gate) on the
    /// rank's device, with the conv window and delta state kept there across calls. The same
    /// kernel serves one device, every stage of a layer split and every rank of tensor
    /// parallelism; the runtime finishes the block with the row-parallel ssm_out.
    /// </summary>
    public partial class Qwen35RuntimeModel
    {
        private bool DeviceRecurrence => IsGgmlBackend;

        /// <summary>Exact capacity to reserve when first building a recurrent verify window, or zero for geometric growth.</summary>
        protected virtual int InitialVerifySnapshotCapacity => 0;

        /// <summary>The initial verify capacity for a step's lane count and position.</summary>
        protected virtual int ResolveInitialVerifySnapshotCapacity(int sequences, int position) => InitialVerifySnapshotCapacity;

        private protected void EnsureVerifyBuffers(DeviceGdnState state, int rows, GraphStep step, int sequence)
        {
            bool hadBuffers = state.SnapshotCapacity > 0;
            // Buffers this state gave back (a retained slot's, ReleaseSpecBuffers; the device room's reclaim, ReleaseWindowBuffers):
            // the steps traced over them are still in the graph cache, and on an executor that binds host addresses (ggml) a new
            // buffer the allocator puts where a freed one was gives the slot's next verify window the signature of that window's
            // cached plan, whose device copies of the freed buffers are gone.
            bool released = state.TakeReleasedSpecBuffers();
            int capacity = step.InitialVerifySnapshotCapacity;
            if (capacity > rows && !hadBuffers)
            {
                bool allocated;
                try { allocated = state.EnsureSpecBuffers(rows, capacity); }
                catch (OutOfMemoryException ex) { throw new VerifySnapshotReservationException(ex); }
                if (allocated) DropCommitGraphs();
                if (allocated && released) NoteGraphBindingsChanged();
                return;
            }
            if (capacity == 0)
                capacity = ResolveInitialVerifySnapshotCapacity(step.Sequences, step.Starts[sequence]);
            bool moved = capacity == 0 ? state.EnsureSpecBuffers(rows) : state.EnsureSpecBuffers(rows, capacity);
            // A commit program is found by its first recurrent layer's verify buffer alone (RunRecurrentCommitGraph) and binds
            // every layer's buffers and live states. Buffers allocated where a released slot's were (a retained slot gives its
            // buffers back, ReleaseSpecBuffers, and the graph cache stays) found that slot's program: on an A40, a Qwen3.5-4B
            // DFlash request after four had ended copied through their freed buffers (CUDA error: invalid argument,
            // cudaMemcpy2DAsync). Any allocation drops the commit programs; they are rebuilt at the next commit.
            if (moved) DropCommitGraphs();
            // A state's first buffers cannot invalidate a graph's existing addresses: other slots' plans, including warmed verify
            // widths, stay when a new slot speculates for the first time. Buffers that move, or that come back after the state
            // released its own, drop the plans that bound the old ones: on an A40, Qwen4-35B-A3B's next speculative request on a
            // slot whose verify buffers had been given back ran its window through the cached plan's freed device copies (CUDA
            // error: invalid argument in ggml_cuda_cpy's cudaMemcpyAsync, or an illegal memory access): with DFlash2 at three
            // drafts on the second request, with the MTP head on later ones.
            if (moved && (hadBuffers || released)) NoteGraphBindingsChanged();
        }

        /// <summary>The recurrence runs as program nodes over tensor-held states (every backend with a
        /// graph executor on one shard; GGML's per-rank native block under tensor parallelism).</summary>
        private bool TensorRecurrence => DeviceRecurrence || ((ShardDegree == 1 || RankGraphs) && GraphExecutor != null);

        protected override bool RecurrentMixerTakesRawInput => TensorRecurrence;

        private Tensor[][] _deviceConvW;   // [layer][rank] [channels, kernel] (one filter per channel)
        private Tensor[][] _deviceDtBias;  // [layer][rank] [localV]
        private Tensor[][] _deviceA;       // [layer][rank] [localV]
        private Tensor[] _deviceSsmNorm;   // [layer] [headVDim]

        private static string InProjName(int layer) => $"blk.{layer}.ssm_in_proj.weight";

        private static string[] InProjSources(int layer)
            => new[] { $"blk.{layer}.attn_qkv.weight", $"blk.{layer}.attn_gate.weight", $"blk.{layer}.ssm_beta.weight", $"blk.{layer}.ssm_alpha.weight" };

        /// <summary>The four in-projection sources are quantized alike (so packing copies rows).</summary>
        private bool InProjectionSharesType(int layer)
        {
            int type = -1;
            foreach (string name in InProjSources(layer))
            {
                if (!_quantWeights.TryGetValue(name, out QuantizedWeight q)) return false;
                if (type >= 0 && q.GgmlType != type) return false;
                type = q.GgmlType;
            }
            return true;
        }

        /// <summary>
        /// Pack the four input projections into the native block's in-projection,
        /// <c>[qkv | z | beta | alpha]</c> rows in the rank's channel order: rows move as they are
        /// when all four share one quantized type; otherwise they are packed as F32 on one
        /// device and re-encoded as Q8_0 per rank under tensor parallelism (as Qwen35Model does).
        /// The four sources are dropped.
        /// </summary>
        private void PackInProjection(int layer, int ranks, int rankOffset, int degree, Func<int, IAllocator> allocatorOf)
        {
            string[] sources = InProjSources(layer);
            Func<int, int[]>[] rowsOf =
            {
                r => QkvChannelsOf(r, degree), r => ValueChannelsOf(r, degree),
                r => ValueHeadsOf(r, degree), r => ValueHeadsOf(r, degree),
            };
            int hidden = Config.HiddenSize;
            var quant = new QuantizedWeight[sources.Length];
            var dense = new Tensor[sources.Length];
            int sharedType = -1;
            bool sameQuant = true;
            for (int i = 0; i < sources.Length; i++)
            {
                if (_quantWeights.TryGetValue(sources[i], out quant[i]))
                {
                    if (sharedType < 0) sharedType = quant[i].GgmlType;
                    sameQuant &= quant[i].GgmlType == sharedType;
                }
                else if (_weights.TryGetValue(sources[i], out dense[i])) sameQuant = false;
                else throw new InvalidOperationException($"{Config.Architecture}: '{sources[i]}' is missing.");
            }

            var packedQuant = new QuantizedWeight[ranks];
            var packedDense = new Tensor[ranks];
            for (int r = 0; r < ranks; r++)
            {
                int[][] rows = new int[sources.Length][];
                int total = 0;
                for (int i = 0; i < sources.Length; i++) { rows[i] = rowsOf[i](rankOffset + r); total += rows[i].Length; }
                // One device takes every row in the order the file holds them: the four end to end, as a load's other fusions
                // (a view where they lie so in the file, else read with the batch: ModelBase.BeginFusionCopies). Copied here
                // instead, Qwen4-35B-A3B's 30 layers, 0.8 GB, took 0.6-1.0 s of its load.
                if (sameQuant && ranks == 1 && AreWholeSources(quant, rows)
                    && TryCreateFusedQuantizedWeight(out QuantizedWeight whole, quant))
                    packedQuant[r] = whole;
                else if (sameQuant)
                    packedQuant[r] = CopyQuantRows(quant, rows, total);
                else if (ranks > 1 && hidden % 32 == 0)
                    packedQuant[r] = RequantRows(quant, dense, rows, total, hidden);
                else
                    packedDense[r] = DenseRows(quant, dense, rows, total, hidden, allocatorOf(r));
            }

            string name = InProjName(layer);
            if (ranks == 1)
            {
                if (packedQuant[0] != null) _quantWeights[name] = packedQuant[0];
                else _weights[name] = packedDense[0];
            }
            else if (packedQuant[0] != null) _tpQuantWeights[name] = packedQuant;
            else _tpWeights[name] = packedDense;

            for (int i = 0; i < sources.Length; i++)
            {
                if (_quantWeights.Remove(sources[i], out var q)) q.Dispose();
                if (_weights.Remove(sources[i], out var d)) d.Dispose();
            }
        }

        /// <summary>Whether <paramref name="rows"/> names every row of every source, in order.</summary>
        private static bool AreWholeSources(QuantizedWeight[] sources, int[][] rows)
        {
            for (int i = 0; i < sources.Length; i++)
            {
                if (rows[i].Length != sources[i].Ne1) return false;
                for (int k = 0; k < rows[i].Length; k++)
                    if (rows[i][k] != k) return false;
            }
            return true;
        }

        private static unsafe QuantizedWeight CopyQuantRows(QuantizedWeight[] sources, int[][] rows, int total)
        {
            QuantizedWeight first = sources[0];
            long rowBytes = NativeDequant.RowSize(first.GgmlType, first.Ne0);
            long bytes = total * rowBytes;
            IntPtr dst = QuantizedWeight.AllocateBuffer(bytes);
            byte* d = (byte*)dst.ToPointer();
            long at = 0;
            for (int i = 0; i < sources.Length; i++)
            {
                byte* src = (byte*)sources[i].Data.ToPointer();
                foreach (int row in rows[i])
                {
                    Buffer.MemoryCopy(src + row * rowBytes, d + at * rowBytes, rowBytes, rowBytes);
                    at++;
                }
            }
            return new QuantizedWeight(dst, bytes, first.GgmlType, first.Ne0, total);
        }

        /// <summary>Row <paramref name="row"/> of source i as F32.</summary>
        private unsafe void ReadRow(QuantizedWeight q, Tensor d, int row, int hidden, float* dst)
        {
            if (q != null)
            {
                long rowBytes = NativeDequant.RowSize(q.GgmlType, q.Ne0);
                NativeDequant.DequantizeToFloat32Native(q.GgmlType, (IntPtr)((byte*)q.Data.ToPointer() + row * rowBytes), (IntPtr)dst, hidden);
                if (q.Scale != 1.0f)
                    for (int c = 0; c < hidden; c++) dst[c] *= q.Scale;
            }
            else
            {
                float* src = GetFloatPtr(d) + (long)row * hidden;
                Buffer.MemoryCopy(src, dst, hidden * sizeof(float), hidden * sizeof(float));
            }
        }

        private unsafe QuantizedWeight RequantRows(QuantizedWeight[] quant, Tensor[] dense, int[][] rows, int total, int hidden)
        {
            const int q8 = (int)GgmlTensorType.Q8_0;
            long rowBytes = NativeDequant.RowSize(q8, hidden);
            long bytes = total * rowBytes;
            IntPtr dst = QuantizedWeight.AllocateBuffer(bytes);
            var row = new float[hidden];
            long at = 0;
            fixed (float* f = row)
            {
                for (int i = 0; i < rows.Length; i++)
                    foreach (int r in rows[i])
                    {
                        ReadRow(quant[i], dense[i], r, hidden, f);
                        ManagedQuantizedOps.QuantizeRowFromFloat32(q8, f, (IntPtr)((byte*)dst.ToPointer() + at * rowBytes), hidden);
                        at++;
                    }
            }
            return new QuantizedWeight(dst, bytes, q8, hidden, total);
        }

        private unsafe Tensor DenseRows(QuantizedWeight[] quant, Tensor[] dense, int[][] rows, int total, int hidden, IAllocator allocator)
        {
            var packed = new Tensor(allocator, DType.Float32, total, hidden);
            float* d = GetFloatPtr(packed);
            long at = 0;
            for (int i = 0; i < rows.Length; i++)
                foreach (int r in rows[i])
                    ReadRow(quant[i], dense[i], r, hidden, d + (at++) * hidden);
            HostWritten(packed);
            return packed;
        }

        /// <summary>The block's small F32 inputs per (layer, rank), as host-backed GGML tensors on
        /// the rank's device; the conv filters stay one per channel, as the kernel reads them.</summary>
        private void BuildDeviceConstants()
        {
            int layers = Config.NumLayers;
            int ranks = Mesh.TensorParallel;
            int qkvDim = 2 * QkDim + VDim;
            _deviceConvW = new Tensor[layers][];
            _deviceDtBias = new Tensor[layers][];
            _deviceA = new Tensor[layers][];
            _deviceSsmNorm = new Tensor[layers];
            for (int l = 0; l < layers; l++)
            {
                if (!_isRecurrent[l] || !OwnsLayer(l)) continue;
                string p = $"blk.{l}.";
                int stage = Mesh.StageOf(l);
                float[] conv = _weights[p + "ssm_conv1d.weight"].GetElementsAsFloat(qkvDim * _convKernel);
                _deviceSsmNorm[l] = Upload(Mesh.Allocator(stage, 0), _ssmNorm[l]);
                _deviceConvW[l] = new Tensor[ranks];
                _deviceDtBias[l] = new Tensor[ranks];
                _deviceA[l] = new Tensor[ranks];
                for (int r = 0; r < ranks; r++)
                {
                    IAllocator alloc = Mesh.Allocator(stage, r);
                    int[] channels = QkvChannelsOf(ShardRankOffset + r, ShardDegree);
                    var w = new float[channels.Length * _convKernel];
                    for (int c = 0; c < channels.Length; c++)
                        Array.Copy(conv, (long)channels[c] * _convKernel, w, (long)c * _convKernel, _convKernel);
                    _deviceConvW[l][r] = Upload(alloc, w);
                    _deviceDtBias[l][r] = Upload(alloc, _dtBias[l][r]);
                    _deviceA[l][r] = Upload(alloc, _ssmA[l][r]);
                }
            }
        }

        private Tensor Upload(IAllocator allocator, float[] values)
        {
            var t = new Tensor(allocator, DType.Float32, values.Length);
            t.SetElementsAsFloat(values);
            HostWritten(t);
            return t;
        }

        /// <summary>A rank's state as tensors on its device: the conv window [channels, kernel-1] (oldest
        /// first per channel) and the delta state [vHeads, Dv, Dk]. Programs bind them as state leaves.
        /// Where the executor binds host bytes (GGML), the tensors are host-backed and the device copy is
        /// authoritative: a reset zeroes the host bytes and drops the device copy; elsewhere they are the
        /// backend's own tensors.</summary>
        protected internal class DeviceGdnState : RecurrentState
        {
            protected readonly Func<Tensor, IntPtr> _hostPointer;
            protected readonly IGraphExecutor _executor;
            protected readonly bool _host;
            private readonly Tensor[] _graphTensors;

            /// <param name="gateFloatsPerRow">A row's decay gate in the saved scan inputs (<see cref="SavedInputFloats"/>): 0, one a
            /// value head (a scalar gate, Qwen 3.5's); a per-channel gate (KDA, GLM-5.3 Flash's) saves vHeads x dk.</param>
            /// <param name="lazyHostReset">A reset (<see cref="Reset"/>, <see cref="ResetInPlace"/>) of a state whose device copy is
            /// authoritative zeroes its host allocation by giving its pages back (<see cref="IHostStateGraphExecutor.TryZeroOwnedHostStorage"/>,
            /// ggml_cuda on Linux) instead of writing zeros into them, and the device copy from those (untouched) pages: a reused
            /// slot's states then hold no host memory (GLM-5.3 Flash: 34 KDA layers' 4 MiB states a slot, written on the host at
            /// every reuse, were most of the runtime's host-memory growth over concurrent requests, stage S9). Elsewhere, and where
            /// the executor declines, the host bytes are cleared as before.</param>
            public DeviceGdnState(IAllocator allocator, IGraphExecutor executor, Func<Tensor, IntPtr> hostPointer,
                int convRows, int channels, int vHeads, int dv, int dk, int backingRows = 1, bool lazyHostZero = false,
                bool replaysVerifyPrefix = false, int gateFloatsPerRow = 0, bool lazyHostReset = false)
            {
                _lazyHostReset = lazyHostReset;
                GateFloatsPerRow = gateFloatsPerRow > 0 ? gateFloatsPerRow : vHeads;
                _hostPointer = hostPointer;
                _executor = executor;
                _host = executor?.Capabilities.BindsHostPointers ?? true;
                _allocator = allocator;
                ConvRows = Math.Max(1, convRows);
                Channels = channels;
                StateFloats = (long)vHeads * dv * dk;
                Conv = new Tensor(allocator, DType.Float32, channels, Math.Max(1, convRows));
                // [one token's outputs | state]: a decode-row graph writes the recurrence's result
                // into Backing, so its state part lands on Ssm in place (no state copy per token). Where verify windows
                // update the state in place, room for a window's rows in front of it.
                RowFloats = (long)vHeads * dv;
                VHeads = vHeads;
                BackingRows = Math.Max(1, backingRows);
                ReplaysVerifyPrefix = replaysVerifyPrefix;
                Backing = new Tensor(allocator, DType.Float32, StateOffset + (long)vHeads * dv * dk);
                using (Tensor tail = Backing.Narrow(0, StateOffset, (long)vHeads * dv * dk))
                    Ssm = tail.View(vHeads, dv, dk);
                // A fresh mapping is zero already: clearing it only faulted every page in (Qwen3.8-27B's 48 states took
                // 64-102 ms of every new slot on ggml_cuda and ggml_vulkan). Subclasses reset their own tensors.
                foreach (Tensor t in new[] { Conv, Backing })
                {
                    if (_host && (t.Storage.TakeAllocationZeroGuarantee()
                        || (executor is IHostStateGraphExecutor hostState && hostState.TryZeroOwnedHostStorage(t.Storage, lazyHostZero))))
                        Invalidate(t);
                    else Clear(t);
                }
                if (_host) Invalidate(Ssm);
                if (_host) _graphTensors = [Conv, _executor?.Capabilities.InPlaceStateAlias == true ? Backing : Ssm];
            }

            private readonly IAllocator _allocator;

            public Tensor Conv { get; }
            public Tensor Ssm { get; }
            public int ConvRows { get; }
            public int Channels { get; }
            public long StateFloats { get; }

            /// <summary>A verify window's recurrence result, written there in place: [outputs of its rows |
            /// state after the last row | state 1 row before it | ...], room for SnapshotCapacity rows.</summary>
            public Tensor Verify { get; private set; }
            /// <summary>The conv inputs of a verify window of n rows, [channels, ConvRows + n] at the window's own pitch (room
            /// for ConvRows + capacity a channel): columns [k, k + ConvRows) are the window after k of its rows.</summary>
            public Tensor ConvHistory { get; private set; }
            public int SnapshotCapacity { get; private set; }

            /// <summary>Scan input planes saved by verification. The commit steps the kept rows on the live state.</summary>
            public Tensor SavedInputs { get; private set; }

            /// <summary>Keep scan inputs instead of materializing every recurrent snapshot during verification.</summary>
            public bool ReplaysVerifyPrefix { get; }

            /// <summary>The commit can advance a <paramref name="rows"/>-row window directly on <see cref="Backing"/>.</summary>
            public bool WindowInPlace(int rows) => !ReplaysVerifyPrefix && BackingRows > 1 && rows <= BackingRows;

            /// <summary>What a commit after a <paramref name="rows"/>-row window reads (null: no window ran on this state).</summary>
            public Tensor CommitSource(int rows)
                => ConvHistory == null ? null : (WindowInPlace(rows) || ReplaysVerifyPrefix ? SavedInputs : Verify);

            /// <summary>Floats of a window's saved scan inputs: q and k [rows, kHeads, dk], v [rows, vHeads, dv], the gates
            /// [rows, <see cref="GateFloatsPerRow"/>] and the betas [rows, vHeads], each a region of <see cref="SavedInputRows"/> rows
            /// (the conv channels are q|k|v).</summary>
            public int SavedInputRows => ReplaysVerifyPrefix ? SnapshotCapacity : BackingRows;
            public long SavedInputFloats => SavedInputRows * ((long)Channels + GateFloatsPerRow + VHeads);

            /// <summary>A row's decay gate in the saved scan inputs: vHeads (a scalar gate) or vHeads x dk (a per-channel one).</summary>
            public int GateFloatsPerRow { get; }

            /// <summary>A retained slot drops its verify buffers: [rows | states] for up to SnapshotCapacity rows is
            /// several GB on a 27B DFlash2 slot, which the prefix cache's budget did not see (a 24 GB A5000 ran out of
            /// memory on the fourth request). With <paramref name="keepInPlaceBuffers"/> that buffer alone goes, which a window
            /// updating the state in place never allocates (<see cref="WindowInPlace"/>): the conv history and the saved
            /// inputs stay, and the windows recorded over them replay when the slot runs again. Freed, a conversation's next
            /// turn on its retained slot traced and recorded its verify windows again (Qwen3.8-27B DFlash2, issue #376), and
            /// the change of bindings dropped the kept steps of the requests still running.</summary>
            protected internal override void ReleaseSpecBuffers(bool keepInPlaceBuffers)
            {
                if (keepInPlaceBuffers)
                {
                    if (Verify == null) return;
                    NoteBindingsChanged();
                    Free(Verify);
                    Verify = null;
                    _releasedSpecBuffers = true;
                    return;
                }
                if (Verify != null || ConvHistory != null || SavedInputs != null)
                {
                    NoteBindingsChanged();
                    _releasedSpecBuffers = true;
                }
                Free(Verify);
                Free(ConvHistory);
                Free(SavedInputs);
                Verify = null;
                ConvHistory = null;
                SavedInputs = null;
                SnapshotCapacity = 0;
            }

            private bool _releasedSpecBuffers;

            /// <summary>Whether the state gave verify buffers back (<see cref="ReleaseSpecBuffers"/>) since the last call: the
            /// next allocation then drops the plans traced over the freed ones (EnsureVerifyBuffers).</summary>
            internal bool TakeReleasedSpecBuffers()
            {
                bool released = _releasedSpecBuffers;
                _releasedSpecBuffers = false;
                return released;
            }

            protected internal override long StateBytes
                => Conv.Storage.ByteLength + Backing.Storage.ByteLength
                   + (Verify?.Storage.ByteLength ?? 0) + (ConvHistory?.Storage.ByteLength ?? 0)
                   + (SavedInputs?.Storage.ByteLength ?? 0);

            protected internal override long SpecBufferBytes
                => (Verify?.Storage.ByteLength ?? 0) + (ConvHistory?.Storage.ByteLength ?? 0) + (SavedInputs?.Storage.ByteLength ?? 0);

            /// <summary>Room for a <paramref name="rows"/>-row verify; true when the buffers moved.</summary>
            public virtual bool EnsureSpecBuffers(int rows) => EnsureSpecBuffers(rows, 0);

            internal virtual bool EnsureSpecBuffers(int rows, int initialCapacity)
            {
                bool moved = false;
                if (rows > SnapshotCapacity)
                {
                    // The first few verify widths may use a shorter window than the draft's preferred one.
                    // Reserve them together without rounding up if the model supplies an initial capacity.
                    int capacity = SnapshotCapacity == 0 && initialCapacity >= rows ? initialCapacity : 4;
                    while (capacity < rows) capacity *= 2;
                    Free(Verify);
                    Free(ConvHistory);
                    Verify = null;
                    if (ReplaysVerifyPrefix)
                    {
                        Free(SavedInputs);
                        SavedInputs = null;
                    }
                    ConvHistory = new Tensor(_allocator, DType.Float32, Channels, ConvRows + capacity);
                    SnapshotCapacity = capacity;
                    moved = true;
                }
                if (WindowInPlace(rows) || ReplaysVerifyPrefix)
                {
                    if (SavedInputs == null)
                    {
                        SavedInputs = new Tensor(_allocator, DType.Float32, SavedInputFloats);
                        moved = true;
                    }
                }
                else if (Verify == null)
                {
                    Verify = new Tensor(_allocator, DType.Float32, SnapshotCapacity * (RowFloats + StateFloats));
                    moved = true;
                }
                if (moved) NoteBindingsChanged();
                return moved;
            }
            /// <summary>The recurrence outputs of <see cref="BackingRows"/> tokens followed by the state (Ssm views its tail).</summary>
            public Tensor Backing { get; }
            public long RowFloats { get; }
            public int VHeads { get; }

            /// <summary>Rows of outputs in front of the state in <see cref="Backing"/>: one (a decode row's [row | state] is
            /// the backing), or more where a verify window's [rows | state] ends on the state too.</summary>
            public int BackingRows { get; }

            /// <summary>Floats in front of the state in <see cref="Backing"/>.</summary>
            public long StateOffset => BackingRows * RowFloats;

            public override void Reset()
            {
                Clear(Conv);
                Clear(Backing);
                // The state is also bound through its own view.
                if (_host) Invalidate(Ssm);
            }

            /// <summary>Zero the host bytes and write them into each existing device copy (the backing's, the state
            /// view's): nothing a cached graph binds is freed.</summary>
            public override bool ResetInPlace()
            {
                if (!_host)
                {
                    Reset();   // the backend's own tensors, filled where they live
                    return true;
                }
                ClearInPlace(Conv);
                ClearInPlace(Backing);
                long stateBytes = Ssm.ElementCount() * sizeof(float);
                GgmlBasicOps.UploadHostBufferRanges(_hostPointer(Ssm), stackalloc long[] { 0 }, stackalloc long[] { stateBytes });
                return true;
            }

            protected unsafe void ClearInPlace(Tensor t)
            {
                long bytes = t.ElementCount() * sizeof(float);
                IntPtr p = _hostPointer(t);
                // Given-back pages read as zero without becoming resident: the upload below writes zeros either way.
                if (!GiveBackHostPages(t))
                    new Span<float>((float*)p, checked((int)t.ElementCount())).Clear();
                GgmlBasicOps.UploadHostBufferRanges(p, stackalloc long[] { 0 }, stackalloc long[] { bytes });
            }

            private readonly bool _lazyHostReset;

            /// <summary>With <c>lazyHostReset</c>: zero <paramref name="t"/>'s whole host allocation by giving its pages back to the
            /// system (no write, no resident page); false where it is not a whole allocation or the executor declines.</summary>
            private bool GiveBackHostPages(Tensor t)
                => _lazyHostReset && _host && t.StorageOffset == 0 && t.ElementCount() * sizeof(float) == t.Storage.ByteLength
                   && _executor is IHostStateGraphExecutor hostState && hostState.TryZeroOwnedHostStorage(t.Storage, enabledForModel: true);

            protected internal override bool CopyFromInPlace(RecurrentState source)
            {
                if (!_host)
                {
                    CopyFrom(source);
                    return true;
                }
                var other = (DeviceGdnState)source;
                CopyInPlace(other.Conv, Conv);
                CopyInPlace(other.Backing, Backing);
                long stateBytes = Ssm.ElementCount() * sizeof(float);
                GgmlBasicOps.UploadHostBufferRanges(_hostPointer(Ssm), stackalloc long[] { 0 }, stackalloc long[] { stateBytes });
                return true;
            }

            /// <summary>Host bytes copied, then written into the target's device copy if it has one.</summary>
            protected unsafe void CopyInPlace(Tensor from, Tensor to)
            {
                long bytes = to.ElementCount() * sizeof(float);
                Buffer.MemoryCopy((void*)_hostPointer(from), (void*)_hostPointer(to), bytes, bytes);
                GgmlBasicOps.UploadHostBufferRanges(_hostPointer(to), stackalloc long[] { 0 }, stackalloc long[] { bytes });
            }

            protected internal override IEnumerable<Tensor> HostTensors => new[] { Conv, Ssm, Backing };

            protected internal override int CachedResetTargetCount => _host ? 3 : 0;

            /// <summary>With <c>lazyHostReset</c>: the conv window's and the backing's host pages given back (<see cref="GiveBackHostPages"/>).</summary>
            protected internal override bool TryGiveBackHostBytes(int index)
                => index switch { 0 => GiveBackHostPages(Conv), 1 => GiveBackHostPages(Backing), _ => false };

            protected internal override (Tensor Tensor, bool ClearHost) CachedResetTarget(int index)
                => index switch
                {
                    0 => (Conv, true),
                    1 => (Backing, true),
                    // This view may be bound independently. Its host bytes are in Backing.
                    2 => (Ssm, false),
                    _ => base.CachedResetTarget(index),
                };

            protected internal override bool CanCopy => true;

            /// <summary>The conv window, the backing and its state view are all zeros after <see cref="Reset"/> (a subclass
            /// binding more tensors in graphs revisits this).</summary>
            protected internal override bool GraphTensorsResetToZero => true;

            protected internal override IEnumerable<Tensor> CheckpointTensors => new[] { Conv, Backing };

            /// <summary>Graphs bind the conv window and, per backend, the backing (in place) or the state view.</summary>
            protected internal override Tensor[] GraphTensors => _graphTensors;

            protected internal override unsafe void CopyFrom(RecurrentState source)
            {
                var other = (DeviceGdnState)source;
                foreach (var (from, to) in new[] { (other.Conv, Conv), (other.Backing, Backing) })
                {
                    if (!_host)
                    {
                        Ops.Copy(to, from);
                        continue;
                    }
                    long bytes = to.ElementCount() * sizeof(float);
                    Buffer.MemoryCopy((void*)_hostPointer(from), (void*)_hostPointer(to), bytes, bytes);
                }
                OnHostWritten();
            }

            /// <summary>Every key the state is bound through: the conv window, the backing and the state view.</summary>
            protected internal override void OnHostWritten()
            {
                if (!_host) return;
                foreach (Tensor t in new[] { Conv, Backing, Ssm }) Invalidate(t);
            }

            // A per-op verify window (BeginVerify .. CommitVerify, a multi-node pipeline's): the state before it, and the
            // mixer's recorded run over the window, replayed over the kept rows when the window is cut.
            private float[] _verifyConv, _verifyBacking;
            private Tensor _verifyInput;
            private Func<Tensor, Tensor> _verifyReplay;
            private int _verifyWindow;

            /// <summary>A per-op verify window is open on this state.</summary>
            public bool Verifying { get; private set; }

            /// <summary>The per-op path verifies on this state: it keeps the state before the window, and a cut window
            /// runs the recurrence again over its kept rows (the attention layers' rows past them are dead).</summary>
            protected internal override bool SupportsVerify => true;

            protected internal override void BeginVerify()
            {
                DropVerify();
                if (_host)
                    foreach (Tensor t in new[] { Conv, Backing })
                        _executor?.SyncToHost(_hostPointer(t), t.ElementCount() * sizeof(float));
                _verifyConv = Conv.GetElementsAsFloat(checked((int)Conv.ElementCount()));
                _verifyBacking = Backing.GetElementsAsFloat(checked((int)Backing.ElementCount()));
                Verifying = true;
            }

            /// <summary>The mixer ran the window's <paramref name="input"/> rows (kept, taken over by the state) through
            /// <paramref name="replay"/>, which runs the recurrence over rows like them again.</summary>
            public void RecordVerifyWindow(Tensor input, Func<Tensor, Tensor> replay)
            {
                _verifyInput?.Dispose();
                _verifyInput = input;
                _verifyReplay = replay;
                _verifyWindow = (int)input.Sizes[0];
            }

            protected internal override void CommitVerify(int kept)
            {
                if (!Verifying) return;
                Verifying = false;
                try
                {
                    if (_verifyInput == null || kept >= _verifyWindow) return;   // the live state is the window's end
                    Conv.SetElementsAsFloat(_verifyConv);
                    Backing.SetElementsAsFloat(_verifyBacking);
                    OnHostWritten();
                    if (kept <= 0) return;
                    using Tensor head = _verifyInput.Narrow(0, 0, kept);
                    using Tensor rows = Ops.NewContiguous(head);
                    using Tensor discarded = _verifyReplay(rows);
                }
                finally
                {
                    DropVerify();
                }
            }

            private void DropVerify()
            {
                _verifyInput?.Dispose();
                _verifyInput = null;
                _verifyReplay = null;
                _verifyConv = _verifyBacking = null;
                _verifyWindow = 0;
            }

            protected void Invalidate(Tensor t)
            {
                _executor?.Invalidate(_hostPointer(t));
                GgmlBasicOps.InvalidateTensorHostBuffer(t);
            }

            /// <summary>Dispose <paramref name="t"/> (null: nothing) with the device copies graphs made of its host bytes.
            /// Keyed by host pointer, those copies outlived the tensor: Qwen3.8-Flash-Next on Metal kept ~0.9 GB of them
            /// a request (5.4 GB after six), and an allocation reusing the address could have bound a stale one.</summary>
            protected void Free(Tensor t)
            {
                if (t == null) return;
                if (_host) Invalidate(t);
                t.Dispose();
            }

            public IntPtr ConvPointer => _hostPointer(Conv);

            /// <summary>Before GGML's per-rank native block binds the state view: whatever the graphs left
            /// in a device copy of the backing is already on the host (SyncToHost); make the view re-upload.</summary>
            public void BeforePerOp() => _executor?.Invalidate(_hostPointer(Ssm));

            /// <summary>After it: bring its state back to the host and make the backing re-upload.</summary>
            public void AfterPerOp()
            {
                _executor?.SyncToHost(_hostPointer(Ssm), Ssm.ElementCount() * sizeof(float));
                _executor?.Invalidate(_hostPointer(Backing));
            }

            public IntPtr SsmPointer => _hostPointer(Ssm);

            protected unsafe void Clear(Tensor t)
            {
                if (!_host)
                {
                    Ops.Fill(t, 0);
                    return;
                }
                if (!GiveBackHostPages(t))
                {
                    IntPtr p = _hostPointer(t);
                    new Span<float>((float*)p, checked((int)t.ElementCount())).Clear();
                }
                Invalidate(t);
            }

            public override void Dispose()
            {
                Free(Conv);
                Free(Ssm);
                Free(Backing);
                Free(Verify);
                Free(ConvHistory);
                Free(SavedInputs);
            }
        }

        private Tensor DeviceGatedDeltaNet(RankScope scope, Tensor raw, int layer, DeviceGdnState state)
        {
            string p = $"blk.{layer}.";
            int tokens = (int)raw.Sizes[0];
            int kHeads = _numKHeads / ShardDegree;
            int vHeads = _numVHeads / ShardDegree;
            int qk = kHeads * _headKDim;
            int v = vHeads * _headVDim;
            int qkv = 2 * qk + v;
            int packed = qkv + v + 2 * vHeads;
            if (state.Verifying)
            {
                // A per-op verify window: the state keeps its input, so a cut window runs the recurrence again over its
                // kept rows (CommitVerify; the state is no longer verifying then, so the replay records nothing).
                var input = new Tensor(scope.Allocator, DType.Float32, tokens, Config.HiddenSize);
                Ops.Copy(input, raw);
                state.RecordVerifyWindow(input, rows => DeviceGatedDeltaNet(scope, rows, layer, state));
            }

            // One device keeps in-projections of mixed types unpacked (packing them would mean a
            // dense or requantized copy): the family's graph lowering runs them as quantized.
            // One shard runs the family's mixer program (every backend's executor); GGML's native
            // block serves tensor parallelism. On one device it also keeps in-projections of mixed
            // types unpacked (packing them would mean a dense or requantized copy).
            string name = InProjName(layer);
            if (scope.Degree == 1 && (!IsGgmlBackend || (!_quantWeights.ContainsKey(name) && !_weights.ContainsKey(name))))
                return RunRecurrentMixerGraph(scope, raw, layer, state);
            IntPtr w; int type; long ne0, ne1, bytes;
            QuantizedWeight q = scope.Degree == 1
                ? (_quantWeights.TryGetValue(name, out var single) ? single : null)
                : (_tpQuantWeights.TryGetValue(name, out var shards) ? shards[scope.Rank] : null);
            if (q != null)
            {
                w = q.CacheKey; type = q.GgmlType; ne0 = q.Ne0; ne1 = q.Ne1; bytes = q.RawBytes;
            }
            else
            {
                Tensor d = scope.Degree == 1 ? _weights[name] : _tpWeights[name][scope.Rank];
                unsafe { w = (IntPtr)GetFloatPtr(d); }
                type = 0; ne0 = d.Sizes[1]; ne1 = d.Sizes[0]; bytes = d.ElementCount() * sizeof(float);
            }

            var gated = new Tensor(scope.Allocator, DType.Float32, tokens, v);
            try
            {
                // The graphs may bind the state through the backing buffer; this native block binds the
                // state view. Hand the bytes over through the host in both directions.
                state.BeforePerOp();
                unsafe
                {
                    GgmlBasicOps.Qwen35GdnLayerTP(
                        (IntPtr)GetFloatPtr(raw), Config.HiddenSize, tokens,
                        (IntPtr)GetFloatPtr(Replica(_weights[p + "attn_norm.weight"], scope.Stage, scope.Rank)),
                        w, type, ne0, ne1, bytes,
                        (IntPtr)GetFloatPtr(_deviceConvW[layer][scope.Rank]),
                        (IntPtr)GetFloatPtr(_deviceDtBias[layer][scope.Rank]),
                        (IntPtr)GetFloatPtr(_deviceA[layer][scope.Rank]),
                        (IntPtr)GetFloatPtr(_deviceSsmNorm[layer]),
                        state.ConvPointer,
                        state.SsmPointer,
                        (IntPtr)GetFloatPtr(gated),
                        packed, qkv, qk, v, kHeads, vHeads, _headKDim, _headVDim, _convKernel, Config.Eps);
                }
                state.AfterPerOp();
                HostWritten(gated);
                return Linear(scope, gated, p + "ssm_out.weight");
            }
            finally
            {
                gated.Dispose();
            }
        }
    }
}
