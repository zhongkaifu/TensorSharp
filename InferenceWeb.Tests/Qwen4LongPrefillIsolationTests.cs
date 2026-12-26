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
    /// <summary>How the prompt's QSA layers attend: over their mask, or over the chosen cells, on the kernels of a GPU with Metal's tensor
    /// API, or on those of one without, which take the cells from the mask or from the picks.</summary>
    public enum Attention { Masked, TensorApi, FromTheMask, FromThePicks }

    [Fact]
    public void ChunkedPrefillsAreIndependentOnCpu() => Check(BackendType.Cpu, Attention.Masked);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(Attention.Masked)]
    [InlineData(Attention.TensorApi)]
    [InlineData(Attention.FromTheMask)]
    [InlineData(Attention.FromThePicks)]
    public void ChunkedPrefillsAreIndependentOnMetal(Attention attention)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        if (attention == Attention.TensorApi && !GgmlMetalStepKernels.PromptAttentionAvailable)
        {
            output.WriteLine("NOT RUN: this GPU has no tensor API with the layout the kernels are written for");
            return;
        }
        const int others = ~GgmlMetalStepKernels.PromptAttention & 0xff;
        using var parts = new MetalStepParts(attention == Attention.TensorApi ? others | GgmlMetalStepKernels.PromptAttention : others);
        Check(BackendType.GgmlMetal, attention);
    }

    private void Check(BackendType backend, Attention attention)
    {
        bool metal = backend == BackendType.GgmlMetal, simd = attention is Attention.FromTheMask or Attention.FromThePicks;
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "1024");
        using var native = new NativeEnvScope();
        if (metal)
        {
            native.Set("TS_METAL_QSA_ATTN", simd ? "1" : "0");
            native.Set("TS_METAL_QSA_ATTN_MIN_CELLS", "1");
            native.Set("TS_METAL_QSA_COMPACT_PICKS", attention == Attention.FromThePicks ? "1" : "0");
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
            (long Simd, long Tensor) Passes() => metal ? (GgmlBasicOps.TsmQsaAttnCount(), GgmlMetalStepKernels.PromptAttentionNodes(chosenCells: true)) : (0, 0);
            (long simdBefore, long tensorBefore) = Passes();
            float[][][] batched = Run("batch", new[] { new[] { 0, 1, 2, 3 } });
            (long simdPasses, long tensorPasses) = Passes();
            Assert.Equal((simd, attention == Attention.TensorApi), (simdPasses > simdBefore, tensorPasses > tensorBefore));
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
