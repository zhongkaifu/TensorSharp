// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

[Collection("MoeCpuOffloadConfig")]
public sealed class Qwen4LongPrefillIsolationTests(ITestOutputHelper output)
{
    [Fact]
    public void ChunkedPrefillsAreIndependentOnCpu() => Check(BackendType.Cpu, selectedAttention: false, compactPicks: false);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void ChunkedPrefillsAreIndependentOnMetal(bool selectedAttention, bool compactPicks) =>
        Check(BackendType.GgmlMetal, selectedAttention, compactPicks);

    private void Check(BackendType backend, bool selectedAttention, bool compactPicks)
    {
        bool metal = backend == BackendType.GgmlMetal;
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "1024");
        using var native = new NativeEnvScope();
        if (metal)
        {
            native.Set("TS_METAL_QSA_ATTN", selectedAttention ? "1" : "0");
            native.Set("TS_METAL_QSA_ATTN_MIN_CELLS", "1");
            native.Set("TS_METAL_QSA_COMPACT_PICKS", compactPicks ? "1" : "0");
        }
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(metal ? KvCacheDtype.F16 : KvCacheDtype.F32);
        var folder = Directory.CreateTempSubdirectory("q4-prefill-isolation");
        try
        {
            string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(folder.FullName, "q4e.gguf"),
                indexerTopK: 64, qsa: true, indexerHeads: 4);
            using var model = new Qwen4ExpRuntimeModel(path, backend);
            // Ragged prefills grow separate cache windows past the fixture's QSA budget (67).
            int[][] sizes = { new[] { 70, 75, 83, 88 }, new[] { 65, 71, 68, 81 }, new[] { 67, 66, 65, 75 }, new[] { 1, 1, 1, 1 } };
            float[][][] alone = Run("solo", Enumerable.Range(0, 4).Select(lane => new[] { lane }).ToArray());
            long before = metal ? GgmlBasicOps.TsmQsaAttnCount() : 0;
            float[][][] batched = Run("batch", new[] { new[] { 0, 1, 2, 3 } });
            if (selectedAttention) Assert.True(GgmlBasicOps.TsmQsaAttnCount() > before, "selected QSA attention did not run");
            else if (metal) Assert.Equal(before, GgmlBasicOps.TsmQsaAttnCount());
            float[][][] permuted = Run("permuted", new[] { new[] { 2, 0, 3, 1 } });
            double tolerance = metal ? 1e-3 : 1e-2;
            for (int step = 0; step < sizes.Length; step++)
            {
                output.WriteLine($"step {step}: batched versus solo {Errors(alone[step], batched[step])}; permuted versus batched {Errors(batched[step], permuted[step])}");
                Qwen4ExpRuntimeTests.AssertClose(alone[step], batched[step], tolerance, $"step {step} versus separate chunks");
                Qwen4ExpRuntimeTests.AssertClose(batched[step], permuted[step], tolerance, $"step {step} versus a permuted batch");
            }

            float[][][] Run(string label, int[][] groups)
            {
                var unified = (IUnifiedBatchModel)model;
                string[] ids = Enumerable.Range(0, 4).Select(lane => $"{label}-{lane}").ToArray();
                foreach (string id in ids) unified.EnsureSequenceSlot(id, 512);
                int[] positions = new int[ids.Length];
                var result = new float[sizes.Length][][];
                for (int step = 0; step < sizes.Length; step++)
                {
                    var rows = new float[ids.Length][];
                    result[step] = rows;
                    foreach (int[] group in groups)
                    {
                        int[][] chunks = group.Select(lane => Enumerable.Range(positions[lane], sizes[step][lane])
                            .Select(pos => 3 + (pos * 37 + lane * 53) % 240).ToArray()).ToArray();
                        var logits = new float[group.Length][];
                        Assert.True(unified.TryForwardUnified(group.Select(lane => ids[lane]).ToArray(), chunks,
                            group.Select(lane => positions[lane]).ToArray(), logits));
                        for (int i = 0; i < group.Length; i++)
                        {
                            rows[group[i]] = (float[])logits[i].Clone();
                            positions[group[i]] += chunks[i].Length;
                        }
                    }
                }
                foreach (string id in ids) model.OnSequenceReleased(id);
                return result;
            }
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    private static string Errors(float[][] expected, float[][] actual) =>
        string.Join(", ", Qwen4ExpRuntimeTests.RowErrors(expected, actual).Select(error => error.ToString("E2")));
}
