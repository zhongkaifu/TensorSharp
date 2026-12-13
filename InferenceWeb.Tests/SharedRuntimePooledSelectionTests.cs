// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The shared runtime's pooled selection (StandardDecoderModel.PooledSelection.cs) in GLM-5.3 Flash's layout
/// (docs/design/glm53flash-unified.md G3, decision D5): cache rows [key | gate | pool key], the pool key kept in a pool's last
/// row once the pool completes, pooled by the softmax over its members' gates (<see cref="GraphPooledKeys.SoftmaxGated"/>). Qwen
/// 3.8's QSA runs the same mechanism in its own layout ([key | pool key], mean pooling; RuntimeFamilyDigestTests' qwen4exp-sparse
/// and its suites). A toy family on the Mistral 3 synthetic fixture adds a pooled indexer to both attention layers (its keys and
/// gates the layer input's first channels, its queries the next ones; pools of 4, top-k 8, so a row sees every cell up to 11
/// cells and selects past them): its prompt and decode steps select, and each decode step advances its graph over the plan
/// and the pool writes. Held to the pool keys computed again from the cached [key | gate] rows at every selection (D5's
/// alternative), which an F32 cache makes the same values; an F16 cache rounds the kept pool keys once more, which is measured.
/// </summary>
public sealed class SharedRuntimePooledSelectionTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-pooled-selection-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private const int D = 16, Heads = 2, Ratio = 4, TopK = 8;
    private const int Budget = TopK + Ratio - 1;

    /// <summary>Mistral 3 with a toy pooled indexer on every attention layer: kept pool keys (the mechanism) or, with
    /// <c>recompute</c>, the pool keys of every complete pool pooled again from the cached rows at each selection.</summary>
    private sealed class PooledToyMistral3 : Mistral3Model
    {
        private readonly bool _recompute, _ownKeys;
        private readonly float[] _ape;

        /// <param name="ownKeys">A broken reader (the negative control): a pool's last member's own key in place of the pool key.</param>
        public PooledToyMistral3(string path, BackendType backend, bool recompute, bool ownKeys = false) : base(path, backend, 1, null, 1)
        {
            _recompute = recompute;
            _ownKeys = ownKeys;
            var rng = new Random(7);
            _ape = Enumerable.Range(0, D * Ratio).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray();
        }

        protected override bool RequiresGraphs => true;

        protected override int ExtraKeyCacheWidth(int layer) => 3 * D;

        internal int Selecting { get; private set; }

        protected override string EmissionVariant(int[] counts, int[] starts)
        {
            var modes = new char[counts.Length];
            for (int s = 0; s < counts.Length; s++) modes[s] = starts[s] + counts[s] > Budget ? 's' : 'd';
            return new string(modes);
        }

        private int Ape(GraphStep step) => step.ConstantInputF32(_ape, D, Ratio);

        /// <summary>Each sequence's rows [key | gate] (the layer input's first 2 D channels) into the cache, and the pools the
        /// step completes pooled into their last rows.</summary>
        protected override void EmitAttentionInput(GraphStep step, int layer, int x)
        {
            const long f = sizeof(float);
            long hidden = Config.HiddenSize;
            for (int s = 0; s < step.Sequences; s++)
            {
                int count = step.Counts[s];
                int rows = step.Cont(step.View2(x, 2 * D, count, hidden * f, step.First[s] * hidden * f));
                int cache = PooledKeyCache(step, layer, s);
                (int members, int lastRows, int pools) = PoolWriteInputs(step, s, Ratio);
                int ape = pools > 0 ? Ape(step) : -1;
                EmitPooledRowsWrite(step, cache, PooledKeyCacheFormat, step.Slots[s].Capacity, rows, 2 * D, D, count,
                    step.WriteRows(step.Starts[s], count, s), members, lastRows, pools, Ratio,
                    gathered => GraphPooledKeys.SoftmaxGated(step, gathered, D, Ratio, pools, ape));
            }
        }

        protected override int EmitAttentionMask(GraphStep step, int layer, int x, int s, int mask, int keys)
        {
            int start = step.Starts[s], count = step.Counts[s];
            if (start + count <= Budget)
            {
                step.LimitAdvance(start, Budget - count, s);
                return mask;
            }
            Selecting++;
            const long f = sizeof(float);
            long hidden = Config.HiddenSize;
            int pools = (keys + Ratio - 1) / Ratio;
            int capacity = step.Slots[s].Capacity;
            int cache = PooledKeyCache(step, layer, s);
            PooledSelectionPlan plan = PooledSelectionPlanFor(step, s, Ratio, keys, count, stridedKeys: false);
            int pooled;
            if (!_recompute)
                pooled = PooledKeysOfPlan(step, cache, PooledKeyCacheFormat, capacity, 3 * D, _ownKeys ? 0 : 2 * D, D, plan, pools);
            else
            {
                // Every complete pool's members (an incomplete pool's read row 0: invisible), pooled again.
                var members = new int[Ratio * pools];
                void Fill(int first)
                {
                    int complete = Math.Min(pools, (first + count) / Ratio);
                    for (int b = 0; b < pools; b++)
                        for (int i = 0; i < Ratio; i++) members[b * Ratio + i] = b < complete ? b * Ratio + i : 0;
                }
                Fill(start);
                int membersInput = step.InputI32(members, members.Length);
                step.RefillOnAdvance(membersInput, () => { Fill(step.Starts[s]); step.RewriteInput(membersInput, members); return true; });
                int own = step.View2(cache, 2 * D, capacity, RowBytesOf(PooledKeyCacheFormat, 3 * D), 0);
                int gathered = step.Op(GraphOp.GetRows, own, membersInput);
                pooled = step.Reshape(GraphPooledKeys.SoftmaxGated(step, gathered, D, Ratio, pools, Ape(step)), D, 1, pools);
            }
            int xs = step.Cont(step.View2(x, Heads * D, count, hidden * f, (step.First[s] * hidden + 2 * D) * f));
            int query = step.Reshape(xs, D, Heads, count);
            var w = new float[Heads * count];
            Array.Fill(w, 1f / MathF.Sqrt(D * Heads));
            int weights = step.ConstantInputF32(w, Heads, count);
            return EmitPooledSelection(step, mask, query, pooled, weights, plan, Ratio, pools, TopK, count, out _, out _);
        }

        private static long RowBytesOf(int format, long width) => format == GraphFormat.F16 ? width * 2 : width * 4;
    }

    private string Fixture()
    {
        Directory.CreateDirectory(_dir);
        return new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(_dir, "mistral3-pooled.gguf"));
    }

    /// <summary>A 23-token prompt (past the 11-cell budget, five complete pools and a tail), then 9 decode steps (two more pools
    /// complete, each decode step advancing the last graph), a reset and a 13-token prompt in two calls (the second pools
    /// across the call boundary).</summary>
    private static List<float[]> Script(ModelBase model)
    {
        var rows = new List<float[]>();
        int[] prompt = Enumerable.Range(0, 23).Select(i => 40 + (i * 11) % 150).ToArray();
        rows.Add((float[])model.ForwardRefill(prompt).Clone());
        foreach (int token in Enumerable.Range(71, 9))
            rows.Add((float[])model.Forward(new[] { token }).Clone());
        model.ResetKVCache();
        rows.Add((float[])model.ForwardRefill(new[] { 33, 34, 35, 36, 37, 38, 39 }).Clone());
        rows.Add((float[])model.ForwardRefill(new[] { 40, 41, 42, 43, 44, 45 }).Clone());
        rows.Add((float[])model.Forward(new[] { 46 }).Clone());
        return rows;
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private (List<float[]> Rows, int Selecting) Run(string path, BackendType backend, bool recompute, KvCacheDtype dtype, bool ownKeys = false)
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(dtype);
        using var model = new PooledToyMistral3(path, backend, recompute, ownKeys);
        List<float[]> rows = Script(model);
        Assert.True(model.GraphRuns > 0);
        return (rows, model.Selecting);
    }

    private void Compare(BackendType backend, KvCacheDtype dtype, double bound)
    {
        string path = Fixture();
        var (kept, selecting) = Run(path, backend, recompute: false, dtype);
        var (again, _) = Run(path, backend, recompute: true, dtype);
        Assert.True(selecting > 0, "no step selected");
        List<float[]> plain;
        using (var __ = KvCacheDtypeConfig.ForCurrentFlowInTests(dtype))
        using (var model = new Mistral3Model(path, backend, 1, null, 1))
            plain = Script(model);
        double worst = 0, departed = 0;
        for (int i = 0; i < kept.Count; i++)
        {
            double rel = RelL2(kept[i], again[i]), dense = RelL2(kept[i], plain[i]);
            worst = Math.Max(worst, rel);
            departed = Math.Max(departed, dense);
            output.WriteLine($"{backend} {dtype} row {i}: kept pool keys vs pooled again {rel:E2}; vs dense attention {dense:E2}");
        }
        Assert.True(worst <= bound, $"{backend} {dtype}: kept pool keys are {worst:E2} from the keys pooled again");
        Assert.True(departed >= 1e-3, $"{backend} {dtype}: the selection never left dense attention ({departed:E2})");
        // The comparison's teeth: scoring the pools by a wrong key (the last member's own) selects other cells.
        var (broken, _) = Run(path, backend, recompute: false, dtype, ownKeys: true);
        double moved = kept.Zip(broken, RelL2).Max();
        output.WriteLine($"{backend} {dtype}: the negative control (pools scored by their last member's own key) moves {moved:E2}");
        Assert.True(moved >= 1e-3, $"{backend} {dtype}: a wrong pool key moved the logits only {moved:E2}");
    }

    [Fact]
    public void KeptPoolKeysAreThePoolKeysOnTheManagedBackend() => Compare(BackendType.Cpu, KvCacheDtype.F32, 1e-6);

    [Fact]
    public void KeptPoolKeysAreThePoolKeysOnThePinnedGgmlBackend() => Compare(TestGates.PinnedGgmlBackend, KvCacheDtype.F32, 1e-6);

    [MlxFact]
    public void KeptPoolKeysAreThePoolKeysOnMlx() => Compare(BackendType.Mlx, KvCacheDtype.F32, 1e-6);

    /// <summary>An F16 cache rounds each kept pool key once more (the recomputed keys pool F16 members in F32): measured, held
    /// only to stay far below the selection's own effect.</summary>
    [Fact]
    public void F16KeptPoolKeysOnTheManagedBackend() => Compare(BackendType.Cpu, KvCacheDtype.F16, 1e-2);

    /// <summary>Each executor's kept-key toy against the managed executor's (the shared-runtime conformance bounds).</summary>
    [Fact]
    public void PinnedGgmlBackendMatchesTheManagedBackend() => CompareWithManaged(TestGates.PinnedGgmlBackend);

    [MlxFact]
    public void MlxMatchesTheManagedBackend() => CompareWithManaged(BackendType.Mlx);

    private void CompareWithManaged(BackendType backend)
    {
        string path = Fixture();
        var (managed, _) = Run(path, BackendType.Cpu, recompute: false, KvCacheDtype.F32);
        var (other, _) = Run(path, backend, recompute: false, KvCacheDtype.F32);
        double bound = backend switch { BackendType.Mlx => 5e-3, BackendType.GgmlMetal => 2.5e-3, _ => 1e-3 };
        for (int i = 0; i < managed.Count; i++)
        {
            double rel = RelL2(other[i], managed[i]);
            output.WriteLine($"{backend} row {i}: {rel:E2} from managed");
            Assert.True(rel <= bound, $"{backend} row {i}: {rel:E2} from the managed executor");
        }
    }
}
