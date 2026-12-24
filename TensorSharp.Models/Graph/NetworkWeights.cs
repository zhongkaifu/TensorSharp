// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Threading;
using System.Threading.Tasks;
using System.Collections.Generic;
using System.Runtime.InteropServices;

using TensorSharp.Cuda;
using TensorSharp.Graph;
using TensorSharp.MLX;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Graph
{
    /// <summary>
    /// One weight of a <see cref="NetworkWeights"/> set: a product weight kept in its GGUF block format (rows of
    /// <see cref="RowWidth"/> values: what a <see cref="GraphOp.MulMat"/> or <see cref="GraphOp.GetRows"/> reads), or a dense
    /// F32 tensor on the set's allocator (norms, biases, conv kernels, and product weights the backend has no kernel for).
    /// </summary>
    public sealed class NetworkWeight
    {
        internal NetworkWeight(string name, long[] ne, int sourceFormat, QuantizedWeight quantized, Tensor dense, bool ownsQuantized = true,
            Task reads = null)
        {
            Name = name;
            Ne = ne;
            SourceFormat = sourceFormat;
            _quantized = quantized;
            _dense = dense;
            OwnsQuantized = ownsQuantized;
            _reads = reads;
        }

        private readonly QuantizedWeight _quantized;
        private readonly Tensor _dense;
        private Task _reads;

        public string Name { get; }

        /// <summary>The extents the weight was loaded with (ggml order: innermost first).</summary>
        public long[] Ne { get; }

        /// <summary>The GGUF tensor type it was read from (GraphFormat / GgmlTensorType ids).</summary>
        public int SourceFormat { get; }

        /// <summary>Kept in a block format (a product weight); otherwise <see cref="Dense"/> holds it as F32.</summary>
        public bool IsQuantized => _quantized != null;

        /// <summary>The format the graph reads: the block format, or F32.</summary>
        public int Format => _quantized?.GgmlType ?? GraphFormat.F32;

        public long Elements
        {
            get
            {
                long n = 1;
                foreach (long d in Ne) n *= d;
                return n;
            }
        }

        /// <summary>Values a row (ne0).</summary>
        public long RowWidth => Ne[0];

        /// <summary>Rows: every extent past ne0 folded.</summary>
        public long Rows => Elements / Ne[0];

        /// <summary>The product weight (rows of <see cref="RowWidth"/>), or null. Waits for the weight's bytes where they are
        /// still being read (<see cref="CompanionReads"/>).</summary>
        public QuantizedWeight Quantized
        {
            get
            {
                WaitForBytes();
                return _quantized;
            }
        }

        /// <summary>The F32 tensor (sizes the reverse of <see cref="Ne"/>), or null. Waits for the weight's bytes as
        /// <see cref="Quantized"/> does.</summary>
        public Tensor Dense
        {
            get
            {
                WaitForBytes();
                return _dense;
            }
        }

        internal bool OwnsQuantized { get; }

        /// <summary>The reads that fill the weight while they may still run (null once they are done): a view of the weight
        /// waits for the same ones.</summary>
        internal Task Reads
        {
            get => Volatile.Read(ref _reads);
            set => Volatile.Write(ref _reads, value);
        }

        /// <summary><see cref="Quantized"/> for its address and extents: its bytes may not have been read.</summary>
        internal QuantizedWeight QuantizedUnread => _quantized;

        /// <summary><see cref="Dense"/> for its address and extents: its values may not have been read.</summary>
        internal Tensor DenseUnread => _dense;

        /// <summary>A failed read throws here, for everyone who asks.</summary>
        private void WaitForBytes()
        {
            if (Reads is not { } reads) return;
            reads.GetAwaiter().GetResult();
            Reads = null;
        }

        /// <summary>Wait until nothing writes the weight's memory any more, whether its reads succeeded or not: before it is
        /// released.</summary>
        internal void Settle()
        {
            if (Reads is not { } reads) return;
            try { reads.Wait(); }
            catch (AggregateException) { }
        }
    }

    /// <summary>
    /// The weights of a non-decoder network (a vision tower, an audio encoder, a speech decoder) on one backend: read from a
    /// GGUF (an mmproj) or added from host values, held in host memory (product weights in their block format, so every
    /// executor makes its own resident copy on first use, as the decoder's weights) or as F32 tensors on the allocator. Whether
    /// a product weight stays in its block format follows the decoder's rule for the backend
    /// (<see cref="ModelBase.ShouldStoreWeightQuantized(BackendType, GgufTensorInfo)"/>): where the backend has no kernel for
    /// the format it is dequantized to F32 at load. Disposing releases the backends' resident copies and the host memory.
    /// </summary>
    public sealed class NetworkWeights : IDisposable
    {
        private readonly Dictionary<string, NetworkWeight> _weights = new(StringComparer.Ordinal);
        private readonly object _sync = new();
        private bool _disposed;

        public NetworkWeights(IAllocator allocator, BackendType backend)
        {
            Allocator = allocator ?? throw new ArgumentNullException(nameof(allocator));
            Backend = backend;
        }

        public IAllocator Allocator { get; }

        public BackendType Backend { get; }

        public int Count
        {
            get { lock (_sync) return _weights.Count; }
        }

        /// <summary>Bytes held in block formats (host copies).</summary>
        public long QuantizedBytes { get; private set; }

        /// <summary>Bytes held as dense F32 tensors.</summary>
        public long DenseBytes { get; private set; }

        /// <summary>Bytes every weight takes once a backend binds it: block-format weights at their size (views of a file's
        /// mapping included, <see cref="MapFileBlocks"/>), dense ones as F32.</summary>
        public long BoundBytes
        {
            get
            {
                lock (_sync)
                {
                    long total = 0;
                    foreach (NetworkWeight w in _weights.Values)
                        total += w.IsQuantized ? w.QuantizedUnread.RawBytes : w.Elements * sizeof(float);
                    return total;
                }
            }
        }

        public IReadOnlyCollection<string> Names
        {
            get { lock (_sync) return new List<string>(_weights.Keys); }
        }

        public bool Contains(string name)
        {
            lock (_sync) return _weights.ContainsKey(name);
        }

        public bool TryGet(string name, out NetworkWeight weight)
        {
            lock (_sync) return _weights.TryGetValue(name, out weight);
        }

        public NetworkWeight Get(string name)
        {
            lock (_sync)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_weights.TryGetValue(name, out NetworkWeight w)) return w;
            }
            throw new KeyNotFoundException($"network weight '{name}' is not loaded");
        }

        /// <summary>The weight called <paramref name="name"/>, made by <paramref name="make"/> on first use (a re-laid or
        /// derived weight: an im2col kernel, a pre-summed patch kernel).</summary>
        public NetworkWeight GetOrAdd(string name, Func<NetworkWeights, NetworkWeight> make)
        {
            lock (_sync)
                if (_weights.TryGetValue(name, out NetworkWeight w)) return w;
            NetworkWeight made = make(this);
            if (!ReferenceEquals(made, Get(name)))
                throw new InvalidOperationException($"the maker of network weight '{name}' added another name");
            return made;
        }

        /// <summary>Load every tensor of <paramref name="file"/> whose name <paramref name="include"/> accepts (null: all);
        /// returns how many were loaded.</summary>
        /// <remarks>The tensors' bytes are read and converted by several workers at once, straight into the memory that keeps
        /// them (<see cref="LoadTensors"/>); the weights are then added in the file's order, as when each was loaded by
        /// itself.</remarks>
        public int LoadGguf(GgufFile file, Func<string, bool> include = null) => LoadGguf(file, include, null);

        /// <summary><see cref="LoadGguf(GgufFile, Func{string, bool})"/> where some tensors' rows are stored in another
        /// order than the network reads them: <paramref name="transform"/> gives what is done to such a tensor's bytes before
        /// they are converted or kept (null for a tensor read as stored). A transformed tensor is a copy of the file's bytes
        /// in any case, held as <see cref="AddRaw"/> holds raw blocks: in its format where the backend keeps it, else as
        /// F32.</summary>
        public int LoadGguf(GgufFile file, Func<string, bool> include, Func<string, RawBytesTransform> transform)
        {
            ArgumentNullException.ThrowIfNull(file);
            var names = new List<(string Name, string AsName)>();
            foreach (GgufTensorInfo info in file.Tensors.Values)
                if (include == null || include(info.Name)) names.Add((info.Name, info.Name));
            LoadTensors(file, names, transform);
            return names.Count;
        }

        /// <summary>Load tensor <paramref name="name"/> of <paramref name="file"/> as the dense F32 weight
        /// <paramref name="asName"/> with ggml extents <paramref name="ne"/> (as many values, in the file's order): a table or a
        /// kernel the network reads in another shape than the file states. What <see cref="AddF32"/> made of the values read into
        /// an array, read with the tower's other weights.</summary>
        public NetworkWeight LoadF32(GgufFile file, string name, string asName, params long[] ne)
        {
            ArgumentNullException.ThrowIfNull(file);
            ArgumentException.ThrowIfNullOrEmpty(asName);
            ArgumentNullException.ThrowIfNull(ne);
            return LoadTensors(file, new[] { (name, asName) }, null, ne)[0];
        }

        /// <summary>Load tensor <paramref name="name"/> of <paramref name="file"/>.</summary>
        public NetworkWeight LoadTensor(GgufFile file, string name) => LoadTensor(file, name, name);

        /// <summary>Load tensor <paramref name="name"/> of <paramref name="file"/> as weight <paramref name="asName"/> (a
        /// network whose program reads another file layout's names: MiniMax-H3's vision tower under its Hugging Face names).</summary>
        public NetworkWeight LoadTensor(GgufFile file, string name, string asName)
        {
            ArgumentNullException.ThrowIfNull(file);
            ArgumentException.ThrowIfNullOrEmpty(asName);
            return LoadTensors(file, new[] { (name, asName) })[0];
        }

        /// <summary>
        /// Load the named tensors of <paramref name="file"/>, each as the weight its <c>AsName</c> says. Three passes: on this
        /// thread and in the given order, what each tensor becomes and the memory that takes it (a view of the file's mapping,
        /// a buffer of its blocks, an F32 tensor); then the bytes, read and converted by several workers
        /// (<see cref="DenseTensorReads"/>: no managed array on the way, each page of the weights touched once), on this thread
        /// or in the background of a host that has other work meanwhile (<see cref="CompanionReads"/>); then the
        /// weights added in the given order. A projector's towers load in the time its largest tensors take on a few cores:
        /// Gemma 4 E4B's 112 + 752 tensors (990 MB of F16 held as F32) had taken 5.6 s of an A40 host's 12 s start, one
        /// tensor after another through a byte[] and a float[] each.
        /// </summary>
        private NetworkWeight[] LoadTensors(GgufFile file, IReadOnlyList<(string Name, string AsName)> names,
            Func<string, RawBytesTransform> transform = null, long[] asF32 = null)
        {
            var planned = new NetworkWeight[names.Count];
            var now = new PlannedReads();
            var later = new PlannedReads();
            int made = 0, added = 0;
            try
            {
                for (; made < names.Count; made++)
                {
                    PlannedReads into = ReadsFirst?.Invoke(names[made].AsName) == true ? now : later;
                    planned[made] = Plan(file, names[made].Name, names[made].AsName, transform?.Invoke(names[made].Name), asF32, into);
                    into.Weights.Add(planned[made]);
                }
                now.Prepare(file)(0);
                // Now too, or beside what the host does next (then these weights are added with their bytes on the way).
                if (!later.IsEmpty && CompanionReads.Run(file, later.Prepare(file)) is { } reads)
                    foreach (NetworkWeight w in later.Weights) w.Reads = reads;
                while (added < planned.Length)
                {
                    // (A name that is already loaded: Add releases the weight it was given and throws.)
                    NetworkWeight w = planned[added++];
                    AddFresh(w);
                }
                return planned;
            }
            catch
            {
                // What was made and not added is this call's to release; the added weights are the set's.
                IGraphExecutor bound = BoundExecutor();
                for (int i = added; i < made; i++) Release(planned[i], bound);
                throw;
            }
        }

        /// <summary>Weights with their memory made and what has yet to be read into it.</summary>
        private sealed class PlannedReads
        {
            public readonly List<NetworkWeight> Weights = new();
            public readonly List<DenseTensorReads.Request> Dense = new();
            public readonly List<(GgufTensorInfo Info, IntPtr Buffer, long Bytes, RawBytesTransform Transform)> Blocks = new();

            public bool IsEmpty => Dense.Count + Blocks.Count == 0;

            /// <summary>What needs the caller's thread done here; the returned action, given its workers (0: its own choice),
            /// reads, on any thread.</summary>
            public Action<int> Prepare(GgufFile file)
            {
                if (IsEmpty) return static _ => { };
                Action<int> readBlocks = PrepareBlocks(file, Blocks), readDense = DenseTensorReads.Prepare(file, Dense);
                long blockBytes = 0, denseBytes = 0;
                foreach (var block in Blocks) blockBytes += block.Bytes;
                foreach (DenseTensorReads.Request request in Dense) denseBytes += request.Info.NumElements * sizeof(float);
                return workers =>
                {
                    long started = System.Diagnostics.Stopwatch.GetTimestamp();
                    readBlocks(workers);
                    if (blockBytes > 0) StartupTimeline.Add("network weights: blocks read", started, blockBytes);
                    started = System.Diagnostics.Stopwatch.GetTimestamp();
                    readDense(workers);
                    if (denseBytes > 0) StartupTimeline.Add("network weights: read as F32 in place", started, denseBytes);
                };
            }
        }

        /// <summary>What tensor <paramref name="name"/> becomes here, with its memory: a view of the file's mapping or a BF16
        /// weight converted to F16 (complete), or a buffer for its blocks or an F32 tensor, listed in <paramref name="reads"/> to
        /// be filled later. Not added to the set yet.</summary>
        /// <param name="transform">What is done to the tensor's bytes first, or null. A transformed tensor follows
        /// <see cref="AddRaw"/>'s rule (its blocks kept wherever the backend keeps the format, whatever its shape; never a
        /// view of the file, never BF16 as F16): the loaders that reorder rows added their tensors through it.</param>
        /// <param name="asF32">The extents of a dense F32 weight, whatever the tensor's own shape and format
        /// (<see cref="LoadF32"/>), or null.</param>
        private NetworkWeight Plan(GgufFile file, string name, string asName, RawBytesTransform transform, long[] asF32, PlannedReads reads)
        {
            if (!file.Tensors.TryGetValue(name, out GgufTensorInfo info))
                throw new KeyNotFoundException($"the GGUF has no tensor '{name}'");
            bool nearestTf32 = RoundToNearestTf32 != null && RoundToNearestTf32(asName);
            if (asF32 != null)
            {
                long values = 1;
                foreach (long d in asF32) values *= d;
                if (values != info.NumElements)
                    throw new ArgumentException($"network weight '{asName}': '{name}' holds {info.NumElements} values, not [{string.Join(", ", asF32)}]");
                var sizes = new long[asF32.Length];
                for (int i = 0; i < sizes.Length; i++) sizes[i] = asF32[sizes.Length - 1 - i];
                var reshaped = new Tensor(Allocator, DType.Float32, sizes);
                reads.Dense.Add(new DenseTensorReads.Request(info, reshaped, nearestTf32));
                return new NetworkWeight(asName, (long[])asF32.Clone(), GraphFormat.F32, null, reshaped);
            }
            long[] ne = new long[info.Shape.Length];
            for (int i = 0; i < ne.Length; i++) ne[i] = (long)info.Shape[i];
            long elements = info.NumElements;
            long rows = elements / Math.Max(1, ne[0]);
            var flat = new GgufTensorInfo { Name = info.Name, Type = info.Type, Offset = info.Offset, Shape = new[] { (ulong)ne[0], (ulong)rows } };
            bool keeps = transform != null
                ? info.Type != GgmlTensorType.F32 && KeepsBlocks(flat)
                : ne.Length >= 2 && info.Type != GgmlTensorType.F32 && (IsProductShape(info.Type, ne[0]) || IsFloatProductShape(info.Type, ne[0]))
                    && KeepsBlocks(flat);
            if (keeps)
            {
                if (transform != null)
                    ne = new[] { ne[0], rows };   // (AddRaw's extents: rows of the first extent's width)
                else if (info.Type == GgmlTensorType.BF16 && BFloat16ProductsAsF16 && BFloat16AsHalf(file, info, asName, ne, rows) is { } half)
                    return half;
                long bytes = file.GetTensorByteCount(info);
                if (transform == null && MapFileBlocks && file.TryGetTensorDataPointer(info, out IntPtr mapped) && mapped != IntPtr.Zero)
                    return new NetworkWeight(asName, ne, (int)info.Type,
                        QuantizedWeight.CreateExternalView(mapped, bytes, (int)info.Type, ne[0], rows, file), null, ownsQuantized: false);
                IntPtr ptr = QuantizedWeight.AllocateBuffer(bytes);
                NetworkWeight kept;
                try
                {
                    kept = new NetworkWeight(asName, ne, (int)info.Type, new QuantizedWeight(ptr, bytes, (int)info.Type, ne[0], rows), null);
                }
                catch
                {
                    QuantizedWeight.FreeBuffer(ptr);
                    throw;
                }
                reads.Blocks.Add((info, ptr, bytes, transform));
                return kept;
            }
            Tensor tensor = DenseTensorReads.NewTensorFor(Allocator, info);
            reads.Dense.Add(new DenseTensorReads.Request(info, tensor, nearestTf32, transform));
            return new NetworkWeight(asName, ne, (int)info.Type, null, tensor);
        }

        /// <summary>The block-format tensors' bytes into their buffers, in pieces of up to 4 MB that several workers take in
        /// turn: copied out of the file's mapping where it has one (the page cache, no other file handle: opening more
        /// handles of a file drops its cached pages on some network mounts, see <see cref="GgufFile.ReadHandles"/>), by
        /// positional reads where it has none. Here on the caller's thread what needs it (the mapping is made on first use);
        /// the returned action, given its workers (0: its own choice), reads, on any thread.</summary>
        private static unsafe Action<int> PrepareBlocks(GgufFile file, List<(GgufTensorInfo Info, IntPtr Buffer, long Bytes, RawBytesTransform Transform)> blocks)
        {
            const long Chunk = 4L << 20;
            var pieces = new List<(GgufTensorInfo Info, IntPtr Mapped, long Offset, IntPtr Destination, long Bytes)>();
            long total = 0;
            foreach (var (info, buffer, bytes, _) in blocks)
            {
                IntPtr mapped = file.TryGetTensorDataPointer(info, out IntPtr pointer) ? pointer : IntPtr.Zero;
                for (long at = 0; at < bytes; at += Chunk)
                    pieces.Add((info, mapped == IntPtr.Zero ? IntPtr.Zero : mapped + (nint)at, at, buffer + (nint)at, Math.Min(Chunk, bytes - at)));
                total += bytes;
            }
            return workers => ReadBlocks(file, blocks, pieces, workers > 0 ? workers : DenseTensorReads.WorkersFor(total / sizeof(float)));
        }

        private static unsafe void ReadBlocks(GgufFile file, List<(GgufTensorInfo Info, IntPtr Buffer, long Bytes, RawBytesTransform Transform)> blocks,
            List<(GgufTensorInfo Info, IntPtr Mapped, long Offset, IntPtr Destination, long Bytes)> pieces, int workers)
        {
            if (pieces.Count == 0) return;
            int next = -1;
            GgufFile.RunReaders(Math.Min(pieces.Count, workers), worker =>
            {
                for (int i; (i = Interlocked.Increment(ref next)) < pieces.Count;)
                {
                    var (info, mapped, offset, destination, bytes) = pieces[i];
                    if (mapped != IntPtr.Zero) Buffer.MemoryCopy((void*)mapped, (void*)destination, bytes, bytes);
                    else file.ReadTensorBytesAt(info, offset, destination, bytes, worker);
                }
            });
            // Kept blocks whose rows the loader reorders: in their buffers, once every byte is there.
            foreach (var (info, buffer, bytes, transform) in blocks)
            {
                if (transform == null) continue;
                if (bytes > int.MaxValue)
                    throw new NotSupportedException($"'{info.Name}': a transformed tensor is at most 2 GiB of file bytes.");
                transform(new Span<byte>((void*)buffer, (int)bytes));
            }
        }

        /// <summary>Add an F32 weight from host values with ggml extents <paramref name="ne"/> (innermost first).</summary>
        public NetworkWeight AddF32(string name, float[] values, params long[] ne)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (ne == null || ne.Length == 0) ne = new long[] { values.LongLength };
            long n = 1;
            foreach (long d in ne) n *= d;
            if (n != values.LongLength) throw new ArgumentException($"network weight '{name}': {values.LongLength} values for extents [{string.Join(", ", ne)}]");
            return AddFresh(new NetworkWeight(name, (long[])ne.Clone(), GraphFormat.F32, null, NewDense(Tf32(name, values), ne)));
        }

        /// <summary>Add a product weight from the raw blocks of <paramref name="rows"/> rows of <paramref name="rowWidth"/>
        /// values in GGUF type <paramref name="ggmlType"/>. Where the backend has no kernel for the format it is stored
        /// dequantized, as <see cref="LoadTensor"/> stores it.</summary>
        public NetworkWeight AddRaw(string name, int ggmlType, ReadOnlySpan<byte> raw, long rowWidth, long rows)
        {
            long expected = RowBytes(ggmlType, rowWidth) * rows;
            if (raw.Length != expected) throw new ArgumentException($"network weight '{name}': {raw.Length} bytes for {rows} rows of {rowWidth} (expected {expected})");
            long[] ne = { rowWidth, rows };
            var flat = new GgufTensorInfo { Name = name, Type = (GgmlTensorType)ggmlType, Shape = new[] { (ulong)rowWidth, (ulong)rows } };
            if (ggmlType != GraphFormat.F32 && KeepsBlocks(flat))
            {
                IntPtr ptr = QuantizedWeight.AllocateBuffer(raw.Length);
                unsafe
                {
                    fixed (byte* src = raw) Buffer.MemoryCopy(src, (void*)ptr, raw.Length, raw.Length);
                }
                return AddFresh(new NetworkWeight(name, ne, ggmlType, new QuantizedWeight(ptr, raw.Length, ggmlType, rowWidth, rows), null));
            }
            var values = new float[rowWidth * rows];
            NativeDequant.DequantizeToFloat32(ggmlType, raw.ToArray(), 0, values, 0, values.LongLength);
            return AddFresh(new NetworkWeight(name, ne, ggmlType, null, NewDense(Tf32(name, values), ne)));
        }

        /// <summary>
        /// Weight <paramref name="name"/> read as <paramref name="rowWidth"/>-wide rows (a 4-D patch kernel as a
        /// [KW * KH * C, out] matrix): the same bytes, a weight of its own (named "name@width"; executors that key resident
        /// copies on the weight make one for it). A block-format weight keeps whole blocks a row.
        /// </summary>
        public NetworkWeight Reshaped(string name, long rowWidth)
        {
            NetworkWeight w = Get(name);
            if (w.RowWidth == rowWidth) return w;
            if (w.Elements % rowWidth != 0) throw new ArgumentException($"network weight '{name}' ({w.Elements} values) is not rows of {rowWidth}");
            string key = $"{name}@{rowWidth}";
            return GetOrAdd(key, set =>
            {
                long[] ne = { rowWidth, w.Elements / rowWidth };
                // (A view of memory whose bytes may still be on their way: it waits for the same reads.)
                if (!w.IsQuantized)
                {
                    using Tensor view = w.DenseUnread.View(ne[1], ne[0]);
                    return set.Add(new NetworkWeight(key, ne, w.SourceFormat, null, view.CopyRef(), reads: w.Reads));
                }
                long block = GgufFile.GetBlockSize((GgmlTensorType)w.Format);
                if (rowWidth % block != 0 || w.RowWidth % block != 0)
                    throw new ArgumentException($"network weight '{name}' ({(GgmlTensorType)w.Format}) cannot be read as rows of {rowWidth}: rows hold whole blocks of {block}");
                QuantizedWeight whole = w.QuantizedUnread;
                var view2 = QuantizedWeight.CreateExternalView(whole.Data, whole.RawBytes, w.Format, ne[0], ne[1], whole);
                return set.Add(new NetworkWeight(key, ne, w.SourceFormat, view2, null, ownsQuantized: false, reads: w.Reads));
            });
        }

        /// <summary>
        /// Rows [<paramref name="firstRow"/>, + <paramref name="rows"/>) of product weight <paramref name="name"/> as a weight
        /// of their own (named "name#first+rows"): a product with it computes those rows only (one codebook's logits of a
        /// stacked table) on every executor. A dense weight's block is a view of its tensor.
        /// </summary>
        public NetworkWeight RowBlock(string name, long firstRow, long rows)
        {
            NetworkWeight w = Get(name);
            if (firstRow < 0 || rows < 1 || firstRow + rows > w.Rows)
                throw new ArgumentOutOfRangeException(nameof(rows), $"rows [{firstRow}, {firstRow + rows}) of network weight '{name}' ({w.Rows} rows)");
            if (firstRow == 0 && rows == w.Rows) return w;
            string key = $"{name}#{firstRow}+{rows}";
            return GetOrAdd(key, set =>
            {
                long[] ne = { w.RowWidth, rows };
                if (!w.IsQuantized)
                {
                    using Tensor all = w.DenseUnread.View(w.Rows, w.RowWidth);
                    using Tensor block = all.Narrow(0, firstRow, rows);
                    return set.Add(new NetworkWeight(key, ne, w.SourceFormat, null, block.CopyRef(), reads: w.Reads));
                }
                QuantizedWeight whole = w.QuantizedUnread;
                long rowBytes = whole.RawBytes / w.Rows;
                var view = QuantizedWeight.CreateExternalView(whole.Data + (nint)(firstRow * rowBytes), rowBytes * rows, w.Format,
                    w.RowWidth, rows, whole);
                return set.Add(new NetworkWeight(key, ne, w.SourceFormat, view, null, ownsQuantized: false, reads: w.Reads));
            });
        }

        /// <summary>
        /// Product weight <paramref name="name"/> [width, experts * rows] read as <paramref name="experts"/> stacked matrices
        /// [width, rows, experts] (a GraphOp.MulMatId operand, built once a name and count): the same bytes, each expert a
        /// <see cref="RowBlock"/> member for the executors that run routed products one expert at a time. A product per
        /// selected expert then reads only that expert's rows, the selection riding the run (one codebook's logits of a stacked
        /// table, chosen per call, with one program). Null where the weight is held dense (a format the backend has no
        /// product kernel for): the caller computes every expert then (<see cref="NetworkBuilder.MatMul"/> over the dense
        /// [width, rows, experts] view).
        /// </summary>
        public IGraphExpertWeights ExpertStack(string name, long experts)
        {
            NetworkWeight w = Get(name);
            if (experts < 1 || w.Rows % experts != 0)
                throw new ArgumentException($"network weight '{name}' ({w.Rows} rows) is not {experts} stacked experts");
            if (w.Quantized == null) return null;
            lock (_sync)
                if (_expertStacks.TryGetValue((name, experts), out NetworkExpertStack stack)) return stack;
            long rows = w.Rows / experts;
            var members = new QuantizedWeight[experts];
            for (long e = 0; e < experts; e++) members[e] = RowBlock(name, e * rows, rows).Quantized ?? w.Quantized;
            var made = new NetworkExpertStack(w.Quantized, members, rows);
            lock (_sync)
            {
                if (_expertStacks.TryGetValue((name, experts), out NetworkExpertStack raced)) return raced;
                _expertStacks[(name, experts)] = made;
            }
            return made;
        }

        private readonly Dictionary<(string, long), NetworkExpertStack> _expertStacks = new();

        /// <summary>A block-format product weight read as stacked experts: GGML binds the whole table's bytes as a 3-D tensor;
        /// the tensor executors run each selected expert through its member (a row block with its own resident copy).</summary>
        private sealed class NetworkExpertStack : IGraphExpertWeights
        {
            private readonly QuantizedWeight _whole;
            private readonly QuantizedWeight[] _members;

            public NetworkExpertStack(QuantizedWeight whole, QuantizedWeight[] members, long rows)
            {
                _whole = whole;
                _members = members;
                Ne1 = rows;
                CacheKey = GraphIdentity.Of(this);
            }

            public int Format => _whole.GgmlType;
            public long Ne0 => _whole.Ne0;
            public long Ne1 { get; }
            public long Ne2 => _members.Length;
            public IntPtr Data => _whole.Data;
            public IntPtr CacheKey { get; }
            public long Bytes => _whole.RawBytes;
            public IGraphWeight Expert(int index) => _members[index];
        }

        /// <summary>Weight <paramref name="name"/>'s values as F32 on the host (dequantized where it is held in a block
        /// format), in ggml order.</summary>
        public float[] ReadF32(string name)
        {
            NetworkWeight w = Get(name);
            var values = new float[w.Elements];
            if (w.Quantized != null)
                NativeDequant.DequantizeToFloat32(w.Format, w.Quantized.Data, values, 0, values.LongLength);
            else
                w.Dense.CopyToArray(values);
            return values;
        }

        /// <summary><paramref name="values"/> at their nearest TF32 values where <see cref="RoundToNearestTf32"/> takes
        /// <paramref name="name"/> (a copy: the caller's array is left alone).</summary>
        private float[] Tf32(string name, float[] values)
        {
            if (RoundToNearestTf32 == null || !RoundToNearestTf32(name)) return values;
            var rounded = new float[values.LongLength];
            for (long i = 0; i < rounded.LongLength; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits(values[i]);
                // Round half away from zero on the magnitude's bits; Inf and NaN stay (their low bits are not carried into
                // the exponent: an all-ones exponent is left as it is).
                rounded[i] = (bits & 0x7F800000u) == 0x7F800000u ? values[i] : BitConverter.UInt32BitsToSingle((bits + 0x1000u) & 0xFFFFE000u);
            }
            return rounded;
        }

        private Tensor NewDense(float[] values, long[] ne)
        {
            var sizes = new long[ne.Length];
            for (int i = 0; i < ne.Length; i++) sizes[i] = ne[ne.Length - 1 - i];
            var t = new Tensor(Allocator, DType.Float32, sizes);
            t.SetElementsAsFloat(values);
            return t;
        }

        /// <summary>
        /// <see cref="Add"/> for a weight in memory just allocated or mapped: any copy the backend still keeps by that address
        /// (the GGML backends' pointer cache) is a stale one, of bytes another owner freed there without releasing it, and is
        /// dropped first. Bound by address and size alone, such a copy would hand this weight the freed bytes: a GLM-OCR tower
        /// loaded on ggml_metal after the legacy encoder was disposed (which leaves its wrapped buffers behind) read another
        /// weight's pages (rows 0.6 relative L2 from the same tower loaded first).
        /// </summary>
        private NetworkWeight AddFresh(NetworkWeight w)
        {
            if (DeviceResidency.KeepsHostCopies(Allocator))
                DeviceResidency.InvalidateHostCopy(Allocator, HostPointer(w));
            return Add(w);
        }

        private NetworkWeight Add(NetworkWeight w)
        {
            lock (_sync)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_weights.ContainsKey(w.Name))
                {
                    Release(w);
                    throw new InvalidOperationException($"network weight '{w.Name}' is already loaded");
                }
                _weights[w.Name] = w;
                if (w.IsQuantized && w.OwnsQuantized) QuantizedBytes += w.QuantizedUnread.RawBytes;
                if (w.DenseUnread != null) DenseBytes += w.Elements * sizeof(float);
                return w;
            }
        }

        /// <summary>
        /// A BF16 product weight as an F16 one: each value rounded to the nearest half (BF16's 7-bit mantissa fits F16's 10, so a
        /// value in F16's normal range is exact; one below 6.1e-5 keeps F16's subnormal spacing of 6e-8). Null, nothing made,
        /// where a value is beyond F16's range: the weight then stays BF16. The weight is not added to the set
        /// (<see cref="LoadTensors"/> adds it in its turn).
        /// </summary>
        private unsafe NetworkWeight BFloat16AsHalf(GgufFile file, GgufTensorInfo info, string name, long[] ne, long rows)
        {
            long elements = info.NumElements;
            byte[] raw = file.ReadTensorData(info);
            if (raw.LongLength < elements * 2) return null;
            long bytes = elements * 2;
            IntPtr ptr = QuantizedWeight.AllocateBuffer(bytes);
            int overflow = 0;
            try
            {
                ushort* dst = (ushort*)ptr;
                fixed (byte* srcBytes = raw)
                {
                    ushort* src = (ushort*)srcBytes;
                    const long chunk = 1 << 20;
                    long chunks = (elements + chunk - 1) / chunk;
                    System.Threading.Tasks.Parallel.For(0L, chunks, c =>
                    {
                        long first = c * chunk, end = Math.Min(elements, first + chunk);
                        for (long i = first; i < end; i++)
                        {
                            float v = BitConverter.Int32BitsToSingle(src[i] << 16);
                            System.Half h = (System.Half)v;
                            if (System.Half.IsInfinity(h) && !float.IsInfinity(v)) Interlocked.Exchange(ref overflow, 1);
                            dst[i] = BitConverter.HalfToUInt16Bits(h);
                        }
                    });
                }
                if (overflow != 0)
                {
                    QuantizedWeight.FreeBuffer(ptr);
                    return null;
                }
            }
            catch
            {
                QuantizedWeight.FreeBuffer(ptr);
                throw;
            }
            var q = new QuantizedWeight(ptr, bytes, (int)GgmlTensorType.F16, ne[0], rows);
            return new NetworkWeight(name, ne, (int)GgmlTensorType.F16, q, null);
        }

        private static readonly HashSet<(BackendType, GgmlTensorType)> s_denseNoted = new();

        /// <summary>
        /// Whether a product weight stays in its block format here: the decoder's rule for the backend, and on MLX only formats
        /// its executor multiplies on the device - its quantized kernels and the F32/F16/BF16 products over the weights' own
        /// bytes (MlxQuantizedOps.TryAddmmFloatWeight); any other format's products would run on the host. A format that is
        /// not kept is held as F32, noted once.
        /// </summary>
        /// <summary>
        /// Hold F16 and BF16 product weights as F32 tensors (set before loading): their products then run as dense F32 products
        /// (the managed CPU executor's packed GEMM, which beat its F16 kernel 1,198 to 1,965 ms over a Qwen3.5-0.8B vision
        /// tower's 4096-patch encode on an M5 Pro), at twice the bytes. Default off: the backend's rule.
        /// </summary>
        public bool FloatProductsAsF32 { get; set; }

        /// <summary>
        /// Hold every product weight as F32 (set before loading), the block formats (Q8_0, Q4_K, ...) too: their products then
        /// multiply F32 activations on every executor, where a kept block format has some executors round the activations
        /// (the managed executor's and direct CUDA's 8-bit dots). A network held to an F32 oracle whose file stores its weights
        /// quantized sets it; it implies <see cref="FloatProductsAsF32"/>.
        /// </summary>
        public bool ProductsAsF32 { get; set; }

        /// <summary>The weights (by their names in the set) whose values the network reads while it is made (a patch kernel it
        /// re-lays): read before the load returns, also where the others' reads go on beside the host
        /// (<see cref="CompanionReads"/>), which that would otherwise wait for. Null: none.</summary>
        public Func<string, bool> ReadsFirst { get; set; }

        /// <summary>
        /// The F32 weights whose names it accepts are held at their nearest TF32 values (10 mantissa bits; set before loading).
        /// For a backend whose F32 GEMM truncates its operands to TF32 (MLX on M5's NAX path: every product biased toward zero
        /// by about 2^-11 of each operand), a weight held so loses nothing to the truncation and its products half that bias.
        /// Default null: every weight as loaded.
        /// </summary>
        public Func<string, bool> RoundToNearestTf32 { get; set; }

        /// <summary>
        /// Block-format product weights kept in their file's format bind the GGUF's memory mapping (set before loading) instead
        /// of a copy of it: the file must outlive the set. For a network read out of a file another component keeps open
        /// (MiniMax-H3's vision tower inside its text encoder's GGUF: 1.2 GB of BF16 the per-op tower read in place). A
        /// weight the backend converts (BF16 held as F16, a format held as F32) is still a copy. Default off.
        /// </summary>
        public bool MapFileBlocks { get; set; }

        /// <summary>
        /// Hold BF16 product weights as F16 (set before loading) where the backend's F16 products are both faster and closer:
        /// direct CUDA's prompt-size BF16 product rounds its activations to BF16 (8 significant bits), and ggml_cuda's BF16
        /// products miss TensorSharp's F16 linear kernel. A tensor with a value beyond F16's range stays BF16.
        /// </summary>
        public bool BFloat16ProductsAsF16 { get; set; }

        /// <summary>
        /// Values a row an F16 or BF16 tensor needs (a multiple of this, at least 32) to be held as a product weight in its
        /// format, set before loading; narrower or other rows stay dense (a conv kernel's). Default 32, the block formats'
        /// rule; 8 keeps an FFN's 4304-wide down projection F16 where the backend's kernels take any multiple of 8.
        /// </summary>
        public int FloatProductWidthMultiple { get; set; } = 32;

        private bool KeepsBlocks(GgufTensorInfo flat)
        {
            if (ProductsAsF32 || (FloatProductsAsF32 && (flat.Type == GgmlTensorType.F16 || flat.Type == GgmlTensorType.BF16))) return false;
            bool keep = Backend == BackendType.Mlx
                ? MlxQuantizedOps.CanPreloadDirectFloatType((int)flat.Type) || MlxQuantizedOps.IsFloatWeightType((int)flat.Type)
                : ModelBase.ShouldStoreWeightQuantized(Backend, flat);
            if (!keep)
            {
                lock (s_denseNoted)
                    if (s_denseNoted.Add((Backend, flat.Type)))
                        Console.WriteLine($"  network weights: {flat.Type} products run on {Backend} as F32 copies (its graph executor has no " +
                            $"{flat.Type} product kernel on the device): those weights take {4.0 * GgufFile.GetBlockSize(flat.Type) / GgufFile.GetTypeSize(flat.Type):F1}x their file size.");
            }
            return keep;
        }

        /// <summary>Whether a tensor of rows <paramref name="width"/> wide is a product weight: whole 32-value blocks a row (every
        /// projection; a conv kernel's [3, 3, 1, C] or a patch kernel's [16, 16, 3, C] stays a dense tensor the graph re-reads in
        /// any shape).</summary>
        private static bool IsProductShape(GgmlTensorType type, long width)
            => width >= 32 && width % 32 == 0 && width % GgufFile.GetBlockSize(type) == 0;

        /// <summary>An F16 / BF16 row of <paramref name="width"/> values held as a product weight under
        /// <see cref="FloatProductWidthMultiple"/>.</summary>
        private bool IsFloatProductShape(GgmlTensorType type, long width)
            => type is GgmlTensorType.F16 or GgmlTensorType.BF16 && width >= 32 && width % Math.Max(1, FloatProductWidthMultiple) == 0;

        /// <summary>Row bytes of <paramref name="width"/> values of a GGUF type.</summary>
        internal static long RowBytes(int ggmlType, long width)
        {
            var type = (GgmlTensorType)ggmlType;
            long block = GgufFile.GetBlockSize(type);
            if (width % block != 0) throw new ArgumentException($"{type} rows hold whole blocks of {block} values; {width} is not");
            return width / block * GgufFile.GetTypeSize(type);
        }

        /// <summary>Drops weight <paramref name="name"/> (its device copies first, then its bytes); false where none is
        /// loaded. A weight other weights view (<see cref="Reshaped"/>, <see cref="RowBlock"/>) must outlive them.</summary>
        public bool Remove(string name)
        {
            NetworkWeight w;
            lock (_sync)
            {
                if (_disposed || !_weights.Remove(name, out w)) return false;
                if (w.IsQuantized && w.OwnsQuantized) QuantizedBytes -= w.QuantizedUnread.RawBytes;
                if (w.DenseUnread != null) DenseBytes -= w.Elements * sizeof(float);
            }
            Release(w);
            return true;
        }

        /// <summary>
        /// Drops the device copies a backend keeps of these weights by their host address (the GGML backends' pointer cache:
        /// a resident copy on ggml_cuda / ggml_vulkan, a wrapped mapping on ggml_metal); the host bytes stay and the next
        /// program binds them again. The copies other backends keep under a weight's cache key (direct CUDA's and MLX's
        /// resident weights) are left. Returns how many weights it went through.
        /// </summary>
        public int ReleaseHostBoundCopies()
        {
            List<NetworkWeight> all;
            lock (_sync)
            {
                if (_disposed || !DeviceResidency.KeepsHostCopies(Allocator)) return 0;
                all = new List<NetworkWeight>(_weights.Values);
            }
            foreach (NetworkWeight w in all)
                DeviceResidency.InvalidateHostCopy(Allocator, HostPointer(w));
            return all.Count;
        }

        /// <summary>The address of a weight's host memory (its bytes may still be on their way there).</summary>
        private static IntPtr HostPointer(NetworkWeight w)
            => w.IsQuantized ? w.QuantizedUnread.Data : TensorComputePrimitives.GetStoragePointer(w.DenseUnread);

        private void Release(NetworkWeight w) => Release(w, BoundExecutor());

        /// <summary>The executor that binds this set's dense tensors by their host address (GGML's), told when one goes; null
        /// where none does. Asked once for a whole set: on direct CUDA each <see cref="GraphExecutors.For"/> made an executor that
        /// loaded its kernels to answer (9.6 ms a tensor: 2.3 s for MiniMax-H3's vision tower's 238 norms and biases, each time
        /// its conditioner released it).</summary>
        private IGraphExecutor BoundExecutor()
            => GraphExecutors.For(Allocator) is { Capabilities.BindsHostPointers: true } bound ? bound : null;

        private void Release(NetworkWeight w, IGraphExecutor bound)
        {
            w.Settle();
            if (w.IsQuantized)
            {
                QuantizedWeight q = w.QuantizedUnread;
                // Every backend's resident copy keyed on the weight goes first, then the host bytes it was made from
                // (DeviceResidency knows which backend keeps which copy).
                DeviceResidency.ReleaseWeightCopies(Allocator, q.CacheKey, q.Data);
                q.Dispose();
            }
            if (w.DenseUnread is { } dense)
            {
                if (bound != null) DeviceResidency.ReleaseTensor(dense, bound);
                else dense.Dispose();
            }
        }

        public void Dispose()
        {
            List<NetworkWeight> all;
            lock (_sync)
            {
                if (_disposed) return;
                _disposed = true;
                all = new List<NetworkWeight>(_weights.Values);
                _weights.Clear();
            }
            // Views first: they borrow their owners' bytes.
            IGraphExecutor bound = BoundExecutor();
            foreach (NetworkWeight w in all) if (!w.OwnsQuantized || (w.DenseUnread != null && !w.IsQuantized)) Release(w, bound);
            foreach (NetworkWeight w in all) if (w.OwnsQuantized && w.IsQuantized) Release(w, bound);
        }
    }
}
