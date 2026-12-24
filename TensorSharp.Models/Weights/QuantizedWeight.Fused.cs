// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    public partial class QuantizedWeight
    {
        /// <summary>A fused weight's sources in its file's mapping, in the order they follow each other in the weight, while its
        /// own buffer holds none of their bytes; null once it does, and for every other weight.</summary>
        private (IntPtr Source, long Bytes)[] _sources;
        private GgufFile _sourceFile;

        /// <summary>Whether the weight's bytes are still only in its file (<see cref="TryConcatDeferred"/>).</summary>
        internal bool IsUnfilled => Volatile.Read(ref _sources) != null;

        /// <summary>The address <see cref="Data"/> gives, without reading the bytes into it.</summary>
        internal IntPtr HostAddress => _data;

        /// <summary>
        /// <see cref="ConcatOrCreateCopy"/> for sources that are all views of a GGUF's mapping and are not adjacent there, without
        /// the copy: the fused weight has a buffer of its own and reads its bytes into it when something first asks for them
        /// (<see cref="Data"/>). A load joins many projections one after another, each a copy of tens of MB out of the page cache
        /// into fresh pages: left unfilled, they are filled together by several workers (<see cref="FillAll"/>), or not at all
        /// where the device takes them from the file (<see cref="TryGetFileRanges"/>). The file must stay mapped until then.
        /// False, nothing made, where a source is not such a view (a buffer of its own goes when the source is disposed).
        /// </summary>
        public static bool TryConcatDeferred(QuantizedWeight[] weights, out QuantizedWeight fused)
        {
            fused = null;
            if (weights == null || weights.Length == 0)
                return false;
            long totalBytes = 0, totalNe1 = 0;
            var sources = new (IntPtr Source, long Bytes)[weights.Length];
            for (int i = 0; i < weights.Length; i++)
            {
                QuantizedWeight weight = weights[i];
                if (weight == null || !weight.HasHostData || weight._ownsBuffer || weight._ownerToken is not GgufFile
                    || weight.GgmlType != weights[0].GgmlType || weight.Ne0 != weights[0].Ne0)
                    return false;
                sources[i] = (weight._data, weight.RawBytes);
                totalBytes += weight.RawBytes;
                totalNe1 += weight.Ne1;
            }
            fused = new QuantizedWeight(AllocateBuffer(totalBytes), totalBytes, weights[0].GgmlType, weights[0].Ne0, totalNe1)
            {
                _sources = sources,
                _sourceFile = (GgufFile)weights[0]._ownerToken,
            };
            return true;
        }

        /// <summary>
        /// Read the bytes of every unfilled weight of <paramref name="weights"/> from its file, all together: pieces of 4 MB that
        /// up to 8 workers take in turn (<paramref name="workers"/> 0; one for every 16 MB, at most the processors the process
        /// may use). Returns the bytes read.
        /// </summary>
        public static long FillAll(IReadOnlyList<QuantizedWeight> weights, int workers = 0)
        {
            ArgumentNullException.ThrowIfNull(weights);
            long total = 0;
            var byFile = new Dictionary<GgufFile, List<(IntPtr Source, long Bytes, IntPtr Destination)>>();
            var filled = new List<QuantizedWeight>();
            foreach (QuantizedWeight weight in weights)
            {
                if (weight == null || Volatile.Read(ref weight._sources) is not { } sources || weight._data == IntPtr.Zero) continue;
                if (!byFile.TryGetValue(weight._sourceFile, out var copies)) byFile[weight._sourceFile] = copies = new();
                weight.ListCopies(sources, copies);
                filled.Add(weight);
            }
            foreach (var (file, copies) in byFile)
                total += CopyOut(file, copies, workers);
            foreach (QuantizedWeight weight in filled)
                weight.ForgetSources();
            return total;
        }

        /// <summary>Where the bytes of an unfilled weight are: ranges of <paramref name="file"/> (or its shards), one after another
        /// in the weight. False for a filled weight, and where a source lies in no mapping of the file.</summary>
        internal bool TryGetFileRanges(GgufFile file, out List<(GgufFile File, long Offset, long Bytes)> ranges)
        {
            ranges = null;
            if (file == null || _data == IntPtr.Zero || Volatile.Read(ref _sources) is not { } sources) return false;
            var found = new List<(GgufFile, long, long)>(sources.Length);
            foreach (var (source, bytes) in sources)
            {
                if (!file.TryResolveMapped(source, bytes, out GgufFile owner, out long offset)) return false;
                found.Add((owner, offset, bytes));
            }
            ranges = found;
            return true;
        }

        private void ListCopies((IntPtr Source, long Bytes)[] sources, List<(IntPtr Source, long Bytes, IntPtr Destination)> copies)
        {
            long at = 0;
            foreach (var (source, bytes) in sources)
            {
                copies.Add((source, bytes, _data + (nint)at));
                at += bytes;
            }
        }

        /// <summary>Two threads that ask at once both read the same bytes to the same place; the weight counts as filled only
        /// once one of them has read all of them.</summary>
        private void Fill()
        {
            if (Volatile.Read(ref _sources) is not { } sources || _data == IntPtr.Zero) return;
            var copies = new List<(IntPtr Source, long Bytes, IntPtr Destination)>(sources.Length);
            ListCopies(sources, copies);
            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            long bytes = CopyOut(_sourceFile, copies, 0);
            ForgetSources();
            StartupTimeline.Add("fused projections: read on their own", started, bytes);
        }

        private void ForgetSources() => Volatile.Write(ref _sources, null);
    }
}
