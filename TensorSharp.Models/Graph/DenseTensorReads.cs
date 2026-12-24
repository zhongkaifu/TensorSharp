// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Threading;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// A GGUF's tensors read as F32 straight into tensors that were allocated for them, several at a time: the file's bytes
    /// (its mapping, or positional reads where it has none) converted where they land, by a few workers that each take the next
    /// piece. The values are the ones <see cref="NativeDequant.DequantizeToFloat32(int, byte[], int, float[], int, long)"/>
    /// gives for the whole tensor; no managed array is made on the way.
    /// </summary>
    /// <remarks>
    /// The towers a projector file holds (vision, audio, speech) are stored as F16 / BF16 / Q8_0 and run as F32 on most
    /// backends. Read one tensor after another through a byte[] of the file's bytes, a float[] of the values and a copy into the
    /// tensor, a Gemma 4 E4B projector (990 MB of F16: 2 GB of F32) touched 5 GB of fresh pages on one thread; filled in place by
    /// several, it touches the tensors' own 2 GB once.
    /// </remarks>
    /// <summary>What a loader does to a tensor's bytes as its file stores them before they are converted or kept: its rows
    /// put in the order the network reads them (Gemma 4's vision q and k in the rotary's channel order).</summary>
    public delegate void RawBytesTransform(Span<byte> raw);

    internal static unsafe class DenseTensorReads
    {
        /// <summary>One tensor to read: its entry in the file, the F32 tensor that takes its values (as many elements, its
        /// whole storage), whether the values are then rounded to their nearest TF32 ones
        /// (<see cref="RoundToNearestTf32"/>), and what is done to the tensor's bytes before they are converted
        /// (<see cref="RawBytesTransform"/>; such a tensor is read whole by one worker).</summary>
        internal readonly record struct Request(GgufTensorInfo Info, Tensor Destination, bool NearestTf32 = false,
            RawBytesTransform Transform = null);

        /// <summary>Values a piece: a multiple of every block size, 16 MB of F32.</summary>
        private const long PieceElements = 4L << 20;

        /// <summary>Workers for <paramref name="elements"/> values to read: one for every 4 M values, at most the processors
        /// the process may use and at most 8 (the conversion is bound by memory bandwidth well before that).</summary>
        internal static int WorkersFor(long elements)
            => (int)Math.Clamp((elements + PieceElements - 1) / PieceElements, 1, Math.Min(Environment.ProcessorCount, 8));

        /// <summary>A new F32 tensor on <paramref name="allocator"/> in the shape TensorSharp gives a GGUF tensor (its extents
        /// reversed: outermost first).</summary>
        internal static Tensor NewTensorFor(IAllocator allocator, GgufTensorInfo info)
        {
            var sizes = new long[info.Shape.Length];
            for (int i = 0; i < sizes.Length; i++) sizes[i] = (long)info.Shape[sizes.Length - 1 - i];
            return new Tensor(allocator, DType.Float32, sizes);
        }

        /// <summary>
        /// Fill every request's tensor from <paramref name="file"/>. <paramref name="workers"/> 0: <see cref="WorkersFor"/>.
        /// <paramref name="managedConversion"/>: the managed converters whatever the backend (a caller that always used
        /// them); otherwise <see cref="NativeDequant"/>'s choice for the loaded backend. <paramref name="useMapping"/> false:
        /// positional reads even where the file is mapped (tests). Throws what a read or a conversion throws (the tensors
        /// are then partly written: the caller disposes them).
        /// </summary>
        internal static void Fill(GgufFile file, IReadOnlyList<Request> requests, int workers = 0, bool managedConversion = false,
            bool useMapping = true)
            => Prepare(file, requests, managedConversion, useMapping)(workers);

        /// <summary><see cref="Fill"/> in two steps: here what needs the caller's thread (the tensors' host pointers: a checkout
        /// marks the host copy as the current one; the file's mapping, which is made on first use), and in the returned action,
        /// given its workers, the reads, which another thread may run beside the file's other readers.</summary>
        internal static Action<int> Prepare(GgufFile file, IReadOnlyList<Request> requests, bool managedConversion = false, bool useMapping = true)
        {
            ArgumentNullException.ThrowIfNull(file);
            ArgumentNullException.ThrowIfNull(requests);

            var pieces = new List<Piece>();
            long total = 0;
            for (int r = 0; r < requests.Count; r++)
            {
                Request request = requests[r];
                GgufTensorInfo info = request.Info;
                Tensor destination = request.Destination;
                long elements = info.NumElements;
                if (destination == null || destination.ElementType != DType.Float32 || destination.ElementCount() != elements)
                    throw new ArgumentException($"'{info.Name}': the destination is not an F32 tensor of {elements} values.", nameof(requests));
                if (elements == 0) continue;
                long blockSize = GgufFile.GetBlockSize(info.Type), typeSize = GgufFile.GetTypeSize(info.Type);
                if (elements % blockSize != 0)
                    throw new NotSupportedException($"'{info.Name}': {elements} values are not whole {info.Type} blocks of {blockSize}.");
                float* values = TensorComputePrimitives.GetFloatPointerForOverwrite(destination);
                IntPtr mapped = useMapping && file.TryGetTensorDataPointer(info, out IntPtr pointer) ? pointer : IntPtr.Zero;
                // A format whose blocks convert each by itself is read in pieces; any other in one call, as it always was,
                // and so is a tensor whose bytes are transformed first (the transform takes the whole tensor).
                long step = SplitsIntoPieces(info.Type) && request.Transform == null ? PieceElements : elements;
                for (long first = 0; first < elements; first += step)
                {
                    long count = Math.Min(step, elements - first);
                    pieces.Add(new Piece(info, (IntPtr)(values + first), mapped == IntPtr.Zero ? IntPtr.Zero : mapped + (nint)(first / blockSize * typeSize),
                        first / blockSize * typeSize, count, count / blockSize * typeSize, request.NearestTf32, request.Transform));
                }
                total += elements;
            }
            // The largest first: a worker that takes a whole unsplit tensor last would finish alone.
            pieces.Sort(static (a, b) => b.Elements.CompareTo(a.Elements));
            return workers => Run(file, pieces, total, workers, managedConversion);
        }

        private static void Run(GgufFile file, List<Piece> pieces, long total, int workers, bool managedConversion)
        {
            if (pieces.Count == 0) return;
            if (workers <= 0) workers = WorkersFor(total);
            workers = Math.Min(workers, pieces.Count);
            int next = -1;
            GgufFile.RunReaders(workers, worker =>
            {
                IntPtr scratch = IntPtr.Zero;
                long scratchBytes = 0;
                try
                {
                    for (int i; (i = Interlocked.Increment(ref next)) < pieces.Count;)
                    {
                        Piece piece = pieces[i];
                        IntPtr source = piece.Mapped;
                        if (piece.Transform != null)
                        {
                            // The tensor's bytes in memory of this worker's (an F32 tensor's: its own values), transformed
                            // there, then converted like any other.
                            bool inPlace = piece.Type == GgmlTensorType.F32;
                            if (!inPlace && scratchBytes < piece.Bytes)
                            {
                                if (scratch != IntPtr.Zero) HostBuffers.Free(scratch);
                                scratch = IntPtr.Zero;
                                scratch = HostBuffers.Allocate(piece.Bytes);
                                scratchBytes = piece.Bytes;
                            }
                            IntPtr raw = inPlace ? piece.Values : scratch;
                            if (source != IntPtr.Zero) Buffer.MemoryCopy((void*)source, (void*)raw, piece.Bytes, piece.Bytes);
                            else file.ReadTensorBytesAt(piece.Info, piece.ByteOffset, raw, piece.Bytes, worker);
                            if (piece.Bytes > int.MaxValue)
                                throw new NotSupportedException($"'{piece.Info.Name}': a transformed tensor is at most 2 GiB of file bytes.");
                            piece.Transform(new Span<byte>((void*)raw, (int)piece.Bytes));
                            if (!inPlace)
                            {
                                if (managedConversion)
                                    ManagedQuantizedOps.DequantizeToFloat32Native((int)piece.Type, raw, piece.Values, piece.Elements);
                                else
                                    NativeDequant.DequantizeToFloat32Native((int)piece.Type, raw, piece.Values, piece.Elements);
                            }
                            if (piece.NearestTf32) RoundToNearestTf32((float*)piece.Values, piece.Elements);
                            continue;
                        }
                        if (source == IntPtr.Zero)
                        {
                            // No mapping: the piece's bytes by a positional read (safe beside the other workers' reads).
                            if (piece.Type == GgmlTensorType.F32)
                            {
                                file.ReadTensorBytesAt(piece.Info, piece.ByteOffset, piece.Values, piece.Bytes, worker);
                                if (piece.NearestTf32) RoundToNearestTf32((float*)piece.Values, piece.Elements);
                                continue;
                            }
                            if (scratchBytes < piece.Bytes)
                            {
                                if (scratch != IntPtr.Zero) HostBuffers.Free(scratch);
                                scratch = IntPtr.Zero;
                                scratch = HostBuffers.Allocate(piece.Bytes);
                                scratchBytes = piece.Bytes;
                            }
                            file.ReadTensorBytesAt(piece.Info, piece.ByteOffset, scratch, piece.Bytes, worker);
                            source = scratch;
                        }
                        if (piece.Type == GgmlTensorType.F32)
                            Buffer.MemoryCopy((void*)source, (void*)piece.Values, piece.Bytes, piece.Bytes);
                        else if (managedConversion)
                            ManagedQuantizedOps.DequantizeToFloat32Native((int)piece.Type, source, piece.Values, piece.Elements);
                        else
                            NativeDequant.DequantizeToFloat32Native((int)piece.Type, source, piece.Values, piece.Elements);
                        if (piece.NearestTf32) RoundToNearestTf32((float*)piece.Values, piece.Elements);
                    }
                }
                finally
                {
                    if (scratch != IntPtr.Zero) HostBuffers.Free(scratch);
                }
            });
        }

        /// <summary>
        /// <paramref name="count"/> values at their nearest TF32 values (10 mantissa bits), half away from zero on the
        /// magnitude's bits; infinities and NaNs stay.
        /// </summary>
        internal static void RoundToNearestTf32(float* values, long count)
        {
            uint* bits = (uint*)values;
            for (long i = 0; i < count; i++)
                if ((bits[i] & 0x7F800000u) != 0x7F800000u)
                    bits[i] = (bits[i] + 0x1000u) & 0xFFFFE000u;
        }

        /// <summary>The formats whose conversion reads each block by itself (ggml's row converters): a tensor of one may be
        /// converted in pieces of whole blocks, by several workers, to the same values.</summary>
        private static bool SplitsIntoPieces(GgmlTensorType type)
            => type is GgmlTensorType.F32 or GgmlTensorType.F16 or GgmlTensorType.BF16 or GgmlTensorType.Q8_0 or GgmlTensorType.Q4_0
                or GgmlTensorType.Q4_K or GgmlTensorType.Q5_K or GgmlTensorType.Q6_K;

        private readonly record struct Piece(GgufTensorInfo Info, IntPtr Values, IntPtr Mapped, long ByteOffset, long Elements, long Bytes,
            bool NearestTf32, RawBytesTransform Transform)
        {
            public GgmlTensorType Type => Info.Type;
        }
    }
}
