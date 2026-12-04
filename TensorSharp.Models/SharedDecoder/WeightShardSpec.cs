// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Models
{
    /// <summary>What a weight computes in its layer (D06): the role the sharding reads, instead of a name pattern.</summary>
    public enum WeightRole
    {
        AttentionQuery,
        AttentionKey,
        AttentionValue,
        /// <summary>A fused [q | k | v] projection.</summary>
        AttentionQkv,
        AttentionOutput,
        /// <summary>A per-head attention weight in the query's head blocks (a family's <c>HeadParallelLayerWeights</c>).</summary>
        AttentionPerHead,
        /// <summary>Per-head attention sinks (one logit a head).</summary>
        AttentionSinks,
        FeedForwardGate,
        FeedForwardUp,
        /// <summary>A fused [gate | up] projection.</summary>
        FeedForwardGateUp,
        FeedForwardDown,
        ExpertGate,
        ExpertUp,
        /// <summary>A fused [gate | up] routed-expert stack or member.</summary>
        ExpertGateUp,
        ExpertDown,
        /// <summary>Per-expert gate or up biases ([E, ff]).</summary>
        ExpertBias,
        SharedExpertGate,
        SharedExpertUp,
        SharedExpertDown,
        /// <summary>A recurrent mixer's projections, laid out by the family (<c>ShardRecurrentLayer</c>).</summary>
        RecurrentMixer,
        /// <summary>A table whose rows a family gathers by id (DeepSeek V4.1's Engram), split by rows: each rank gathers the rows
        /// it holds (the family's <c>FamilyShardSpecs</c>).</summary>
        GatheredTable,
    }

    /// <summary>Along which axis a weight splits over tensor-parallel ranks (D06).</summary>
    public enum WeightShardAxis
    {
        /// <summary>Column parallel: each rank keeps its slice of the output rows (ggml ne1), per segment.</summary>
        OutputRows,
        /// <summary>Row parallel: each rank keeps its slice of the input columns (ggml ne0); the ranks' products are summed.</summary>
        InputColumns,
        /// <summary>The family lays the ranks out itself (a recurrent mixer's channel groups).</summary>
        FamilyDefined,
    }

    /// <summary>How a weight is stored (D06), which decides how its slice is cut.</summary>
    public enum WeightStorage
    {
        /// <summary>A 2-D projection, quantized or float.</summary>
        Matrix,
        /// <summary>A 1-D F32 vector that follows a column-parallel projection's output rows (a bias, the sinks).</summary>
        Vector,
        /// <summary>A stacked routed-expert tensor [E, out, in] read by one mul_mat_id (GGML executors).</summary>
        ExpertStack,
        /// <summary>One routed expert's member matrix (the other executors take the members one at a time).</summary>
        ExpertMember,
        /// <summary>Per-expert F32 biases [E, ff].</summary>
        ExpertBias,
        /// <summary>Weights the family's own sharding owns.</summary>
        FamilyOwned,
    }

    /// <summary>
    /// The standardized description of one weight's tensor-parallel layout (D06): its role, layer, the axis it splits along,
    /// its storage, the logical segments of a fused output (each split on its own, so a rank keeps [q_r | k_r | v_r] or
    /// [gate_r | up_r]), and whether it is a pattern rather than one tensor's name. A weight no spec names is replicated: every
    /// rank keeps the whole of it (norms, embeddings, routers). The shared decoder builds the specs of a stage once and the
    /// sharding consumes them; the specs are the single place a layer's layout is stated.
    /// </summary>
    /// <param name="Name">The tensor's name (or a substring pattern, see <paramref name="IsPattern"/>).</param>
    /// <param name="Role">What the weight computes.</param>
    /// <param name="Layer">The decoder layer.</param>
    /// <param name="Axis">The axis it splits along.</param>
    /// <param name="Storage">How it is stored.</param>
    /// <param name="Segments">The logical output segments of a fused projection or of a vector (null: one segment, the whole
    /// axis). A fused [gate | up] marks two equal halves with <see cref="Halves"/> instead.</param>
    /// <param name="Halves">The output is two equal halves ([gate | up]) that split each by the ranks.</param>
    /// <param name="IsPattern">A family-supplied name that the sharding also matches as a substring.</param>
    public sealed record WeightShardSpec(string Name, WeightRole Role, int Layer, WeightShardAxis Axis, WeightStorage Storage,
        IReadOnlyList<int> Segments = null, bool Halves = false, bool IsPattern = false)
    {
        /// <summary>Whether each segment (or each half, or the axis) divides by <paramref name="degree"/>; a spec without
        /// segments is checked by the sharding against the tensor's own shape.</summary>
        public bool SegmentsDivideBy(int degree)
        {
            if (Segments == null) return true;
            foreach (int segment in Segments)
                if (segment % degree != 0) return false;
            return true;
        }

        public override string ToString()
            => $"{Name}: {Role} L{Layer} {Axis} {Storage}" + (Segments != null ? " [" + string.Join(" | ", Segments) + "]" : "") +
               (Halves ? " halves" : "");
    }

    /// <summary>The weight layout a tensor-parallel load sharded under (D06): the specs of every stage, in the order they were
    /// applied.</summary>
    public sealed class WeightShardPlan
    {
        private readonly List<WeightShardSpec> _specs = new();

        public IReadOnlyList<WeightShardSpec> Specs => _specs;

        internal void Add(WeightShardSpec spec) => _specs.Add(spec ?? throw new ArgumentNullException(nameof(spec)));

        /// <summary>The spec naming <paramref name="name"/> exactly, or null (a replicated weight, or a pattern's match).</summary>
        public WeightShardSpec Find(string name)
        {
            foreach (WeightShardSpec spec in _specs)
                if (!spec.IsPattern && string.Equals(spec.Name, name, StringComparison.Ordinal)) return spec;
            return null;
        }
    }
}
