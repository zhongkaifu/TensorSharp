// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Globalization;

namespace TensorSharp.Models;

public partial class Qwen35RuntimeModel
{
    /// <summary>Model label when its loader opts into the single-device CUDA Q8_0 projection policy.</summary>
    protected virtual string? CudaQ8RecurrentProjectionLabel =>
        (Config.Architecture is "qwen35" or "qwen35moe")
        && Environment.GetEnvironmentVariable("TS_QWEN35_CUDA_Q8_RECURRENT") == "1" ? "Qwen35" : null;

    private void RequantizeCudaRecurrentProjections()
    {
        if (_backend != BackendType.GgmlCuda || !Mesh.IsSingleDevice || RankGraphs || LayerSplitGroup != null
            || BonsaiHadamard != null || CudaQ8RecurrentProjectionLabel is not { } label)
            return;

        int changed = 0;
        long before = 0, after = 0;
        void Convert(ReadOnlySpan<WeightRequant.MatrixLayout> layouts)
        {
            var result = WeightRequant.ConvertBf16GroupToQ8_0(_quantWeights, layouts);
            changed += result.Count;
            before += result.Before;
            after += result.After;
        }

        long hidden = Config.HiddenSize;
        long qkvRows = 2L * QkDim + VDim;
        for (int layer = 0; layer < Config.NumLayers; layer++)
        {
            if (!OwnsLayer(layer) || !IsRecurrentLayer(layer)) continue;
            string packed = InProjName(layer);
            if (_quantWeights.ContainsKey(packed))
                Convert([new(packed, hidden, qkvRows + VDim + 2L * _numVHeads)]);
            else
            {
                string[] sources = InProjSources(layer);
                // The later native pack copies [qkv | z | beta | alpha] rows without re-encoding.
                Convert([new(sources[0], hidden, qkvRows), new(sources[1], hidden, VDim),
                    new(sources[2], hidden, _numVHeads), new(sources[3], hidden, _numVHeads)]);
            }
            Convert([new(LayerName(layer, "ssm_out.weight"), VDim, hidden)]);
        }

        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"  {label} CUDA Q8_0 recurrent projections: {changed} BF16 matrices, {before / 1048576.0:F1} -> {after / 1048576.0:F1} MiB."));
    }
}
