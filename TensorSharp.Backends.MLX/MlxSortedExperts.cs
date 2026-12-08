// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using TensorSharp.Graph;

namespace TensorSharp.MLX;

public sealed partial class MlxGraphExecutor
{
    internal long SortedExpertPrefillRegions { get; private set; }

    /// <summary>Group a prompt's routes for three MLX gather_qmm calls, then restore the route order before
    /// the existing weighted reduction. The router and its weights retain the unfused path's arithmetic.
    /// Like MLX-LM's SwitchGLU, sorted expert IDs let MLX reuse a matrix across the rows routed to it.</summary>
    private bool TrySortedExpertPrefill(Tensor input, int[] ids, float[] weights, IGraphExpertWeights gate,
        IGraphExpertWeights up, IGraphExpertWeights down, int k, int rows, Tensor[] results)
    {
        if (Environment.GetEnvironmentVariable("TS_MLX_SORTED_EXPERT_PREFILL") != "1"
            || DirectProducts || FloatProducts || MlxQuantizedOps.HalfMatmulMinRows != 1
            || rows is <= MaxDeviceRouteRows or > 2048 || !ResidentStack(gate) || !ResidentStack(up) || !ResidentStack(down)
            || ids.Length / gate.Ne2 < 4 // Below MLX's grouped-kernel threshold, keep the per-expert path.
            || (long)rows * k * Math.Max(gate.Ne1, down.Ne1) > 32L * 1024 * 1024)
            return false;

        int routes = ids.Length, experts = (int)gate.Ne2;
        var offsets = new int[experts + 1];
        foreach (int id in ids) offsets[id + 1]++;
        for (int i = 1; i < offsets.Length; i++) offsets[i] += offsets[i - 1];
        var sortedIds = new int[routes];
        var sourceRows = new int[routes];
        var inverse = new int[routes];
        for (int route = 0; route < routes; route++)
        {
            int at = offsets[ids[route]]++;
            sortedIds[at] = ids[route];
            sourceRows[at] = route / k;
            inverse[route] = at;
        }

        var temps = new List<Tensor>();
        try
        {
            Tensor x = Temp(input.View(rows, gate.Ne0));
            Tensor expertIds = Indices(sortedIds);
            // MLX's sorted-right kernel requires implicit sequential LHS indices. An explicit identity
            // still selects its ordinary gather kernel, so materialize the input routes once for gate/up.
            Tensor routed = Temp(Ops.IndexSelect(null, x, Indices(sourceRows)));
            Tensor g = Product(gate, routed, expertIds);
            Tensor u = Product(up, routed, expertIds);
            if (g == null || u == null) return false;
            Ops.SiLUMul(g, g, u);
            Tensor projected = Product(down, g, expertIds);
            if (projected == null) return false;
            Tensor originalOrder = Temp(Ops.IndexSelect(null, projected, Indices(inverse)));
            using Tensor perRow = originalOrder.View(rows, k, down.Ne1);
            Tensor probabilities = Temp(new Tensor(Allocator, DType.Float32, rows, 1, k));
            probabilities.SetElementsAsFloat(weights);
            Tensor output = Temp(new Tensor(Allocator, DType.Float32, rows, 1, down.Ne1));
            Ops.Fill(output, 0f);
            Ops.AddmmBatch(output, 1f, output, 1f, probabilities, perRow);
            results[0] = output.View(rows, down.Ne1);
            SortedExpertPrefillRegions++;
            return true;
        }
        finally
        {
            foreach (Tensor tensor in temps) tensor.Dispose();
        }

        Tensor Temp(Tensor tensor) { temps.Add(tensor); return tensor; }
        Tensor Indices(int[] values)
        {
            Tensor result = Temp(new Tensor(Allocator, DType.Int32, values.Length));
            result.SetElementsAsInt(values);
            return result;
        }
        Tensor Product(IGraphExpertWeights set, Tensor x, Tensor rhs)
        {
            Tensor result = Temp(new Tensor(Allocator, DType.Float32, routes, set.Ne1));
            return MlxQuantizedOps.TryGatherExpertMatmul(result, x, null, rhs, set.CacheKey, set.Data, set.Format,
                set.Ne0, set.Ne1, (int)set.Ne2, set.Bytes, sortedIndices: true) ? result : null;
        }
    }
}
