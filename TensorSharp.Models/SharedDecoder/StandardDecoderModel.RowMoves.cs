// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// Rows of a request's caches moved within them (the kept branch of a verify's tree, <see cref="MoveKeptRows"/>): by the host where the
    /// caches' newest bytes are its memory (<see cref="GgmlBasicOps.MoveCacheRows"/>), by a program of the device where they are the device's
    /// alone, as on a Mac whose GPU has memory of its own. The program gathers the rows of every cache and writes them back at their new
    /// cells; the cells are its inputs, so a slot keeps one program for all its commits.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>The rows such a program moves: those a window has past its first. Fewer are moved with the last one named again.</summary>
        private const int MovedRows = SmallChunkRows - 1;

        /// <summary>Tests: the host's route is refused, as where the caches are not its memory.</summary>
        internal bool HostRowMovesRefusedForTests { get; set; }

        /// <summary>Rows moved by a program (tests check the route).</summary>
        internal int RowMovePrograms { get; private set; }

        /// <summary>The host was refused once, so the next commits do not ask.</summary>
        private bool _hostRowMovesRefused;

        private bool MovesRowsByProgram => _hostRowMovesRefused || _backend is BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.Cuda;

        /// <summary>Whether rows of the caches can be moved within them: caches of whole floats on one device.</summary>
        private bool MovesCacheRows
            => _mesh.IsSingleDevice && !IsMultiNodePipeline && LayerSplitGroup == null
               && _backend is BackendType.GgmlMetal or BackendType.GgmlCpu or BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.Cuda
               && KvGgmlType(_kvCacheDtype.ToDType()) is GraphFormat.F16 or GraphFormat.F32;

        /// <summary>A program that moves rows, and its inputs: per kind of cache (its heads and its ring's cells, 0 without one) the cells
        /// read, once a head, and those written.</summary>
        private sealed record RowMove(IGraphPlan Plan, (int Heads, int Ring)[] Kinds, int[] Nodes);

        /// <summary>By the identities of the first cache and the last, which are the slot's and the draft ring's where that moves too.</summary>
        private readonly Dictionary<(IntPtr First, IntPtr Last, int Count), RowMove> _rowMoves = new();

        private void ClearRowMoves()
        {
            foreach (RowMove move in _rowMoves.Values) move.Plan.Dispose();
            _rowMoves.Clear();
        }

        /// <summary>
        /// Positions <paramref name="from"/> of every cache to positions <paramref name="to"/>, in every head; a ring's positions lie in its
        /// cells. The positions rise and none moves up, so no row is read after it was written over.
        /// </summary>
        private void MoveCacheRows(List<(Tensor Cache, int Ring)> caches, long[] from, long[] to)
        {
            if (!MovesRowsByProgram)
            {
                var moved = new MovedCache[caches.Count];
                for (int i = 0; i < moved.Length; i++)
                {
                    (Tensor cache, int ring) = caches[i];
                    long heads = cache.Sizes[0], bytes = cache.Storage.ByteLength;
                    moved[i] = new MovedCache(TensorComputePrimitives.GetStoragePointer(cache), bytes, heads, bytes / heads / cache.Sizes[1], ring);
                }
                if (!HostRowMovesRefusedForTests && GgmlBasicOps.MoveCacheRows(moved, from, to)) return;
                _hostRowMovesRefused = true;
            }
            if (from.Length > MovedRows) throw new ArgumentOutOfRangeException(nameof(from), from.Length, $"at most {MovedRows} rows move at once");
            var key = (StateLeafIdentity(caches[0].Cache), StateLeafIdentity(caches[^1].Cache), caches.Count);
            if (!_rowMoves.TryGetValue(key, out RowMove move)) _rowMoves[key] = move = BuildRowMove(caches);
            var values = new int[move.Nodes.Length][];
            for (int kind = 0; kind < move.Kinds.Length; kind++)
            {
                (int heads, int ring) = move.Kinds[kind];
                int[] read = new int[MovedRows * heads], write = new int[MovedRows];
                for (int r = 0; r < MovedRows; r++)
                {
                    int row = Math.Min(r, from.Length - 1);
                    write[r] = Cell(to[row], ring);
                    for (int h = 0; h < heads; h++) read[h * MovedRows + r] = Cell(from[row], ring);
                }
                (values[2 * kind], values[2 * kind + 1]) = (read, write);
            }
            GCHandle[] pins = [.. values.Select(v => GCHandle.Alloc(v, GCHandleType.Pinned))];
            try
            {
                if (!move.Plan.Run(move.Nodes, [.. pins.Select(p => p.AddrOfPinnedObject())], [.. values.Select(v => v.LongLength * sizeof(int))]))
                    throw new InvalidOperationException($"{Config.Architecture}: rows of the caches could not be moved: {move.Plan.LastError}");
            }
            finally
            {
                foreach (GCHandle pin in pins) pin.Free();
            }
            Census.SideRuns++;
            RowMovePrograms++;

            static int Cell(long position, int ring) => checked((int)(ring > 0 ? position % ring : position));
        }

        private RowMove BuildRowMove(List<(Tensor Cache, int Ring)> caches)
        {
            var g = new GraphProgramBuilder(record: true);
            (int Heads, int Ring)[] kinds = [.. caches.Select(c => ((int)c.Cache.Sizes[0], c.Ring)).Distinct()];
            var nodes = new int[2 * kinds.Length];
            for (int kind = 0; kind < kinds.Length; kind++)
            {
                nodes[2 * kind] = g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [MovedRows, kinds[kind].Heads], IntPtr.Zero, 0);
                nodes[2 * kind + 1] = g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [MovedRows], IntPtr.Zero, 0);
            }
            foreach ((Tensor cache, int ring) in caches)
            {
                (long heads, long cells, long width) = (cache.Sizes[0], cache.Sizes[1], cache.Sizes[2]);
                int kind = Array.IndexOf(kinds, ((int)heads, ring));
                int state = g.Leaf(GraphLeafRole.State, KvGgmlType(cache.ElementType), [width, cells, heads], StateLeafIdentity(cache), cache.Storage.ByteLength, handle: cache);
                g.Effect(g.EmitSetRows(state, g.EmitGetRows(state, nodes[2 * kind]), nodes[2 * kind + 1]));
            }
            return new RowMove(CompileForDevice(g.ToProgram(replayable: true, reorder: false), 0, 0), kinds, nodes);
        }
    }
}
