// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Globalization;

namespace TensorSharp.Models;

public sealed partial class Qwen4ExpRuntimeModel
{
    private void RequantizeCudaRecurrentProjections()
    {
        if (_backend != BackendType.GgmlCuda || !Mesh.IsSingleDevice || RankGraphs || LayerSplitGroup != null
            || !_gguf.Metadata.ContainsKey(Qwen4HuggingFaceCheckpoint.PleScaleKey)
            || Environment.GetEnvironmentVariable("TS_Q4E_CUDA_Q8_RECURRENT") != "1")
            return;

        int changed = 0;
        long before = 0, after = 0;
        void Convert(ReadOnlySpan<string> names, long inputWidth = 0)
        {
            var result = RequantizeCudaProjectionGroup(_quantWeights, names, inputWidth);
            changed += result.Count;
            before += result.Before;
            after += result.After;
        }

        for (int layer = 0; layer < Config.NumLayers; layer++)
        {
            if (!OwnsLayer(layer) || !IsRecurrentLayer(layer)) continue;
            string packed = LayerName(layer, "ssm_in_proj.weight");
            if (_quantWeights.ContainsKey(packed))
                Convert([packed], Config.HiddenSize);
            else
                Convert([LayerName(layer, "attn_qkv.weight"), LayerName(layer, "attn_gate.weight"),
                    LayerName(layer, "ssm_beta.weight"), LayerName(layer, "ssm_alpha.weight")], Config.HiddenSize);
            string output = LayerName(layer, "ssm_out.weight");
            if (_quantWeights.TryGetValue(output, out QuantizedWeight projection) && projection.Ne1 == Config.HiddenSize)
                Convert([output]);
        }

        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"  Qwen4 CUDA Q8_0 recurrent projections: {changed} BF16 matrices, {before / 1048576.0:F1} -> {after / 1048576.0:F1} MiB."));
    }

    // The base loader packs recurrent input projections by copying rows when all four share a type.
    // Validate and allocate the entire group before changing any entry so mixed or unsupported layouts keep that policy.
    internal static unsafe (int Count, long Before, long After) RequantizeCudaProjectionGroup(
        Dictionary<string, QuantizedWeight> weights, ReadOnlySpan<string> names, long inputWidth)
    {
        foreach (string name in names)
        {
            if (!weights.TryGetValue(name, out QuantizedWeight w) || !w.HasHostData || w.Scale != 1f
                || w.Ne0 <= 0 || w.Ne1 <= 0 || w.Ne0 % 32 != 0 || (inputWidth != 0 && w.Ne0 != inputWidth))
                return default;
            long rowBytes = w.GgmlType switch
            {
                WeightRequant.GgmlTypeBf16 => w.Ne0 * sizeof(ushort),
                WeightRequant.GgmlTypeQ8_0 => WeightRequant.Q8_0Bytes(1, w.Ne0),
                _ => 0
            };
            if (rowBytes == 0 || w.RawBytes % rowBytes != 0 || w.RawBytes / rowBytes != w.Ne1)
                return default;
        }

        var converted = new QuantizedWeight[names.Length];
        try
        {
            for (int i = 0; i < names.Length; i++)
            {
                QuantizedWeight source = weights[names[i]];
                if (source.GgmlType == WeightRequant.GgmlTypeQ8_0) continue;
                long bytes = WeightRequant.Q8_0Bytes(source.Ne1, source.Ne0);
                IntPtr pointer = QuantizedWeight.AllocateBuffer(bytes);
                try
                {
                    WeightRequant.Bf16ToQ8_0((ushort*)source.Data, (byte*)pointer, source.Ne1, source.Ne0);
                    converted[i] = new QuantizedWeight(pointer, bytes, WeightRequant.GgmlTypeQ8_0, source.Ne0, source.Ne1);
                }
                catch
                {
                    QuantizedWeight.FreeBuffer(pointer);
                    throw;
                }
            }
        }
        catch
        {
            foreach (QuantizedWeight weight in converted) weight?.Dispose();
            throw;
        }

        int count = 0;
        long before = 0, after = 0;
        for (int i = 0; i < names.Length; i++)
        {
            QuantizedWeight replacement = converted[i];
            if (replacement == null) continue;
            QuantizedWeight source = weights[names[i]];
            weights[names[i]] = replacement;
            source.Dispose();
            count++;
            before += source.RawBytes;
            after += replacement.RawBytes;
        }
        return (count, before, after);
    }
}
