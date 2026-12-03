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
    /// that file.</summary>
    public readonly record struct GgmlWeightFile(IntPtr Key, IntPtr Host, long Bytes, int Type, long Ne0, long Ne1, long Ne2,
        int Rank, int Path, long Offset);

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
        /// <summary>Upload <paramref name="weights"/> with up to <paramref name="readers"/> reader threads;
        /// <paramref name="mappedBytes"/> is what the model keeps reading through its mappings afterwards (host-only tables,
        /// host experts), which the page-cache rule leaves room for. Throws with the native error when an upload fails (every
        /// copy it made is dropped again).</summary>
        public static unsafe GgmlWeightFilesResult Upload(IReadOnlyList<GgmlWeightFile> weights, IReadOnlyList<string> paths,
            int readers, long mappedBytes, string tag)
        {
            ArgumentNullException.ThrowIfNull(weights);
            ArgumentNullException.ThrowIfNull(paths);
            var items = new GgmlFileWeight[weights.Count];
            for (int i = 0; i < items.Length; i++)
            {
                GgmlWeightFile w = weights[i];
                if (w.Key == IntPtr.Zero || w.Host == IntPtr.Zero || w.Bytes <= 0)
                    throw new ArgumentException($"weight {i} has no host bytes", nameof(weights));
                if (w.Path < -1 || w.Path >= paths.Count)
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
                fixed (IntPtr* n = names)
                fixed (int* r = resident)
                {
                    if (GgmlNative.TSGgml_PreloadWeightFiles(p, items.Length, n, names.Length, readers, mappedBytes, tag, r,
                            &uploaded, &bytes, &dropped) == 0)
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
