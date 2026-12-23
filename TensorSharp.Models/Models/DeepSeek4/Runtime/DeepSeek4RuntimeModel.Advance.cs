// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek's decode steps run as the previous one advanced (<see cref="StandardDecoderModel.DecodeStepsAdvance"/>): the kept
    /// step's graph runs again one position on, its inputs rewritten, instead of every layer being traced again. Every input the
    /// family makes for a step of few rows (the compressors' block rows, ring reads and position embeddings, the raw and
    /// compressed masks, the hash routes, V4.1's cache rows, candidate pins and Engram rows) follows its sequences' positions
    /// (<see cref="Follow(GraphStep, Func{int[]}, long[])"/>); where the graph a trace would make at the new positions differs
    /// (another raw extent or compressed-row bucket, a selection or the candidate filter turning on, a short sequence's ring
    /// read), the input's length or the step's <see cref="StandardDecoderModel.EmissionVariant"/> changes and the step is traced
    /// instead. A one-row step pools one compressor block whatever its position (<see cref="PoolCompressorBlocks"/>), so the
    /// steps between block boundaries share one graph.
    /// </summary>
    internal partial class DeepSeek4RuntimeModel
    {
        protected override bool DecodeStepsAdvance => true;

        /// <summary>Whether <paramref name="step"/> may run again at later positions: every sequence the same few rows (decode
        /// steps, verify windows). Only such a step's inputs follow positions; a prompt chunk's stay as they are.</summary>
        private protected static bool MayAdvance(GraphStep step)
        {
            if (step.Sequences == 0) return false;
            int c = step.Counts[0];
            if (c < 1 || c > SmallChunkRows) return false;
            for (int s = 1; s < step.Sequences; s++)
                if (step.Counts[s] != c) return false;
            return true;
        }

        /// <summary>What decides a step's graph beyond its inputs' lengths, at its sequences' positions: the emission variant (the
        /// selections, V4.1's candidate filter) and, per compress ratio, whether any compressed row is visible yet (the attention
        /// reads the compressed rows only then). A step traced with one key runs again only where the key is the same.</summary>
        private string AdvanceKey(int[] counts, int[] starts)
        {
            var key = new System.Text.StringBuilder(EmissionVariant(counts, starts));
            for (int s = 0; s < counts.Length; s++)
            {
                key.Append('|');
                int end = starts[s] + counts[s];
                foreach (int ratio in _distinctRatios ??= _ratios.Take(Config.NumLayers).Where(r => r != 0).Distinct().ToArray())
                    key.Append(end / ratio > 0 ? '1' : '0');
            }
            return key.ToString();
        }

        private int[] _distinctRatios;

        /// <summary>The <see cref="AdvanceKey"/> a step was traced with, checked once a position (every input's refill asks).</summary>
        private sealed class StepVariant
        {
            private readonly DeepSeek4RuntimeModel _model;
            private readonly string _key;
            private readonly int[] _checked;
            private bool _same = true;

            public StepVariant(DeepSeek4RuntimeModel model, GraphStep step)
            {
                _model = model;
                _key = model.AdvanceKey(step.Counts, step.Starts);
                _checked = (int[])step.Starts.Clone();
            }

            public bool Same(GraphStep step)
            {
                if (!step.Starts.AsSpan().SequenceEqual(_checked))
                {
                    step.Starts.CopyTo(_checked, 0);
                    _same = _model.AdvanceKey(step.Counts, step.Starts) == _key;
                }
                return _same;
            }
        }

        private GraphStep _variantStep;
        private StepVariant _stepVariant;

        private StepVariant VariantOf(GraphStep step)
        {
            if (!ReferenceEquals(_variantStep, step))
            {
                _variantStep = step;
                _stepVariant = new StepVariant(this, step);
            }
            return _stepVariant;
        }

        /// <summary>Have <paramref name="node"/> (an input bound to <paramref name="bound"/>) follow the step's positions: on an
        /// advance <paramref name="compute"/> makes its values at the new positions, refused (the step traced) where their length
        /// or the step's emission variant differs.</summary>
        private void FollowInput<T>(GraphStep step, int node, T[] bound, Func<T[]> compute)
        {
            if (!MayAdvance(step)) return;
            StepVariant variant = VariantOf(step);
            step.RefillOnAdvance(node, () =>
            {
                if (!variant.Same(step)) return false;
                T[] fresh = compute();
                if (fresh.Length != bound.Length) return false;
                fresh.CopyTo(bound, 0);
                return true;
            });
        }

        /// <summary>An I32 input [ne...] (one dimension: its length) of <paramref name="compute"/>'s values at the step's positions,
        /// following them on an advance.</summary>
        private protected int Follow(GraphStep step, Func<int[]> compute, params long[] ne)
        {
            int[] values = compute();
            int node = ne.Length < 2 ? step.InputI32(values, ne.Length == 0 ? values.Length : ne[0]) : step.InputI32(values, ne[0], ne[1]);
            FollowInput(step, node, values, compute);
            return node;
        }

        /// <summary>An F16 input [ne...] (a mask) of <paramref name="compute"/>'s values, following the step's positions.</summary>
        private protected int FollowF16(GraphStep step, Func<ushort[]> compute, params long[] ne)
        {
            ushort[] values = compute();
            int node = step.InputF16(values, ne);
            FollowInput(step, node, values, compute);
            return node;
        }

        /// <summary>An F32 input [ne...] of <paramref name="compute"/>'s values (a copy: the producer may keep its array),
        /// following the step's positions.</summary>
        private protected int FollowF32(GraphStep step, Func<float[]> compute, params long[] ne)
        {
            float[] values = compute();
            if (MayAdvance(step)) values = (float[])values.Clone();
            int node = step.InputF32(values, ne);
            FollowInput(step, node, values, compute);
            return node;
        }

        /// <summary>An F32 input [ne...] that holds <paramref name="values"/> in the traced step and, on an advance, the rows
        /// <paramref name="begin"/> starts reading: the step runs while they are read (<see cref="GraphStep.BindLate"/>).</summary>
        private protected int FollowLate(GraphStep step, float[] values, Func<TensorSharp.GGML.HostTableRead> begin, params long[] ne)
        {
            int node = step.InputF32((float[])values.Clone(), ne);
            StepVariant variant = VariantOf(step);
            step.RefillOnAdvance(node, () =>
            {
                if (!variant.Same(step)) return false;
                step.BindLate(node, begin());
                return true;
            });
            return node;
        }

        /// <summary>Rows [n, 1] (I64) a scattered write goes to, <paramref name="compute"/>'s at the step's positions, following
        /// them on an advance.</summary>
        private protected int FollowRows(GraphStep step, Func<int[]> compute)
        {
            int[] rows = compute();
            int node = step.InputRows(rows);
            if (!MayAdvance(step)) return node;
            StepVariant variant = VariantOf(step);
            int length = rows.Length;
            step.RefillOnAdvance(node, () =>
            {
                if (!variant.Same(step)) return false;
                int[] fresh = compute();
                if (fresh.Length != length) return false;
                step.RewriteInput(node, fresh);
                return true;
            });
            return node;
        }

        /// <summary>An input whose values do not move with the positions (a step of the same graph holds the same ones).</summary>
        private protected static void Stays(GraphStep step, int node)
        {
            if (MayAdvance(step)) step.RefillOnAdvance(node, () => true);
        }
    }
}
