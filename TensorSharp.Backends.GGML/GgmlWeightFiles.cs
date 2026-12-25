// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace TensorSharp.GGML
{
    /// <summary>One weight <see cref="GgmlWeightFiles.Upload"/> makes resident: <paramref name="Key"/>, the key of its device copy
    /// (as a graph's weight leaf binds it: the host bytes, or a quantized weight's opaque cache key), its host bytes
    /// <paramref name="Host"/> and their count, the ggml type and extents (<paramref name="Ne2"/> 1 for a matrix), the device
    /// slot (<paramref name="Rank"/>) that holds it, and where its bytes are in the model files: <paramref name="Path"/> indexes
    /// the upload's paths (-1: written from <paramref name="Host"/> itself), <paramref name="Offset"/> is the byte offset in
    /// that file; <see cref="Pieced"/>: assembled on the device from <see cref="GgmlWeightFilePiece"/>s, <paramref name="Host"/>
    /// then only the bytes the key stands for, never read). <paramref name="Packed"/>: every graph that reads the weight does so in
    /// products of programs marked <see cref="TensorSharp.Graph.GraphProgram.TokenInt8Activations"/>, so where the device has
    /// kernels for them and the matrix is INT4 in groups of 256, its packed copy is made in its place (tsg_int4_groups.h).</summary>
    public readonly record struct GgmlWeightFile(IntPtr Key, IntPtr Host, long Bytes, int Type, long Ne0, long Ne1, long Ne2,
        int Rank, int Path, long Offset, bool Packed = false)
    {
        /// <summary>The <see cref="Path"/> of a weight assembled from pieces of the model files.</summary>
        public const int Pieced = -2;
    }

    /// <summary>One piece of a <see cref="GgmlWeightFile.Pieced"/> weight: <paramref name="Length"/> bytes landing at
    /// <paramref name="TensorOffset"/> of weight <paramref name="Item"/>'s device copy, read from file <paramref name="Path"/> at
    /// <paramref name="FileOffset"/>: contiguous (<paramref name="SourceRow"/> 0), or rows of <paramref name="RowBytes"/> each
    /// <paramref name="SourceRow"/> bytes apart in the file (a column slice of a row-major weight). The pieces of one
    /// <paramref name="Group"/> are served by one read of the file range they span (every tensor-parallel rank's slice of one
    /// expert: its bytes read once and cut for each rank); a group of several pieces spans at most 256 MiB of one file, one of a
    /// single contiguous piece (a part of a fused weight) may be any length.</summary>
    public readonly record struct GgmlWeightFilePiece(int Item, int Path, long FileOffset, long TensorOffset, long Length,
        long SourceRow, long RowBytes, long Group);

    /// <summary>What <see cref="GgmlWeightFiles.Upload"/> did: per weight whether its device holds it now (one its device cache
    /// does not take - a buffer past the device's limit, a device-copy budget - is left to the graphs that bind it), the
    /// weights and bytes written now, and whether their page cache was dropped.</summary>
    public readonly record struct GgmlWeightFilesResult(bool[] Resident, int Uploaded, long Bytes, bool DroppedPageCache);

    /// <summary>
    /// Weights made resident on the discrete GGML devices straight from the model files (ggml_ops_weight_files.cpp): reader
    /// threads take contiguous runs of 64 MiB file ranges, read them into staging buffers and write them to each weight's
    /// device, never touching the mapping; the uploaded ranges' page cache is dropped when the upload and the host-mapped
    /// bytes the model reads afterwards do not fit the host's memory allowance. The copies are the ones a graph's weight leaf
    /// of the same host bytes binds, so the first step uploads nothing.
    /// </summary>
    public static class GgmlWeightFiles
    {
        /// <summary>Diagnostics: the packed copies of INT4 matrices in groups of 256 the process holds (tsg_int4_groups.h) and
        /// their device bytes.</summary>
        public static unsafe (int Copies, long Bytes) PackedInt4Copies()
        {
            long bytes = 0;
            return (GgmlNative.TSGgml_PackedInt4Copies(&bytes), bytes);
        }

        /// <summary>Diagnostics: the few-row products of block-quantized weights that TensorSharp's own kernels encoded on
        /// ggml_metal since the process started (tsg_metal_kq.h); 0 on every other backend.</summary>
        public static long MetalBlockQuantProducts() => GgmlNative.TSGgml_MetalBlockQuantProducts();

        /// <summary>Which products of routed experts TensorSharp's kernels take on ggml_metal (tsg_metal_kq.h): 0 none, 1 the shapes
        /// they were measured faster on, 2 every shape they compute, -1 the default (1 on a Mac with an M5-class GPU, else 0;
        /// TS_METAL_MOE_GROUPED=0 | 1 sets it). For tests and measurements; a graph compiled before a change keeps the nodes it
        /// was built with.</summary>
        public static int MetalGroupedExperts
        {
            get => GgmlNative.TSGgml_GetMetalGroupedExperts();
            set => GgmlNative.TSGgml_SetMetalGroupedExperts(value);
        }

        /// <summary>Upload <paramref name="weights"/> with up to <paramref name="readers"/> reader threads;
        /// <paramref name="mappedBytes"/> is what the model keeps reading through its mappings afterwards (host-only tables,
        /// host experts), which the page-cache rule leaves room for. Throws with the native error when an upload fails (every
        /// copy it made is dropped again).</summary>
        public static GgmlWeightFilesResult Upload(IReadOnlyList<GgmlWeightFile> weights, IReadOnlyList<string> paths,
            int readers, long mappedBytes, string tag)
            => Upload(weights, Array.Empty<GgmlWeightFilePiece>(), paths, readers, mappedBytes, tag);

        /// <summary>As <see cref="Upload(IReadOnlyList{GgmlWeightFile}, IReadOnlyList{string}, int, long, string)"/>, where a
        /// <see cref="GgmlWeightFile.Pieced"/> weight is assembled on its device from <paramref name="pieces"/>, straight from the
        /// files (a tensor-parallel rank's slice of a weight the files hold whole: no host copy of it is made).</summary>
        public static unsafe GgmlWeightFilesResult Upload(IReadOnlyList<GgmlWeightFile> weights, IReadOnlyList<GgmlWeightFilePiece> pieces,
            IReadOnlyList<string> paths, int readers, long mappedBytes, string tag)
        {
            ArgumentNullException.ThrowIfNull(weights);
            ArgumentNullException.ThrowIfNull(pieces);
            ArgumentNullException.ThrowIfNull(paths);
            var items = new GgmlFileWeight[weights.Count];
            for (int i = 0; i < items.Length; i++)
            {
                GgmlWeightFile w = weights[i];
                if (w.Key == IntPtr.Zero || w.Host == IntPtr.Zero || w.Bytes <= 0)
                    throw new ArgumentException($"weight {i} has no host bytes", nameof(weights));
                if (w.Path < GgmlWeightFile.Pieced || w.Path >= paths.Count)
                    throw new ArgumentException($"weight {i} names file {w.Path} of {paths.Count}", nameof(weights));
                items[i].Key = w.Key;
                items[i].Host = w.Host;
                items[i].Bytes = w.Bytes;
                items[i].Type = w.Type;
                items[i].Nd = w.Ne2 > 1 ? 3 : 2;
                items[i].Ne[0] = w.Ne0;
                items[i].Ne[1] = w.Ne1;
                items[i].Ne[2] = Math.Max(1, w.Ne2);
                items[i].Ne[3] = 1;
                items[i].Rank = w.Rank;
                items[i].Path = w.Path;
                items[i].Offset = w.Offset;
                items[i].Packed = w.Packed ? 1 : 0;
            }
            var parts = new GgmlFilePiece[pieces.Count];
            for (int k = 0; k < parts.Length; k++)
            {
                GgmlWeightFilePiece p = pieces[k];
                if (p.Item < 0 || p.Item >= items.Length || weights[p.Item].Path != GgmlWeightFile.Pieced)
                    throw new ArgumentException($"piece {k} names weight {p.Item}, which is not pieced", nameof(pieces));
                if (p.Path < 0 || p.Path >= paths.Count)
                    throw new ArgumentException($"piece {k} names file {p.Path} of {paths.Count}", nameof(pieces));
                parts[k] = new GgmlFilePiece
                {
                    Item = p.Item, Path = p.Path, FileOffset = p.FileOffset, TensorOffset = p.TensorOffset, Length = p.Length,
                    SourceRow = p.SourceRow, RowBytes = p.RowBytes, Group = p.Group,
                };
            }
            var names = new IntPtr[paths.Count];
            try
            {
                for (int i = 0; i < names.Length; i++)
                    names[i] = Marshal.StringToCoTaskMemUTF8(paths[i] ?? throw new ArgumentException($"path {i} is null", nameof(paths)));
                int uploaded = 0, dropped = 0;
                long bytes = 0;
                var resident = new int[items.Length];
                fixed (GgmlFileWeight* p = items)
                fixed (GgmlFilePiece* q = parts)
                fixed (IntPtr* n = names)
                fixed (int* r = resident)
                {
                    int ok = parts.Length == 0
                        ? GgmlNative.TSGgml_PreloadWeightFiles(p, items.Length, n, names.Length, readers, mappedBytes, tag, r,
                            &uploaded, &bytes, &dropped)
                        : GgmlNative.TSGgml_PreloadWeightFilePieces(p, items.Length, q, parts.Length, n, names.Length, readers,
                            mappedBytes, tag, r, &uploaded, &bytes, &dropped);
                    if (ok == 0)
                        throw new InvalidOperationException($"{tag}: the weights could not be made resident from the model files: " +
                            GgmlBasicOps.LastNativeError());
                }
                return new GgmlWeightFilesResult(Array.ConvertAll(resident, x => x != 0), uploaded, bytes, dropped != 0);
            }
            finally
            {
                foreach (IntPtr name in names)
                    if (name != IntPtr.Zero) Marshal.FreeCoTaskMem(name);
            }
        }
    }
}
