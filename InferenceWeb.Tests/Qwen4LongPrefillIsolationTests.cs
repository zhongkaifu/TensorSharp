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
    /// API (with ggml's scores and top-k, or those of tsg_prompt_picks.metal), or on those of one without, which take the cells from the
    /// mask or from the picks.</summary>
    public enum Attention { Masked, TensorApi, TensorApiPicks, FromTheMask, FromThePicks }

    [Fact]
    public void ChunkedPrefillsAreIndependentOnCpu() => Check(BackendType.Cpu, Attention.Masked);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(Attention.Masked)]
    [MetalKernelsInlineData(MetalKernels.PromptAttention, Attention.TensorApi)]
    [MetalKernelsInlineData(MetalKernels.PromptAttention, Attention.TensorApiPicks)]
    [InlineData(Attention.FromTheMask)]
    [InlineData(Attention.FromThePicks)]
    public void ChunkedPrefillsAreIndependentOnMetal(Attention attention)
    {
        const int prompt = GgmlMetalStepKernels.PromptAttention, picks = GgmlMetalStepKernels.PromptPicks, others = GgmlMetalStepKernels.All & ~(prompt | picks);
        using var parts = new MetalStepParts(attention switch
        {
            Attention.TensorApi => others | prompt,
            Attention.TensorApiPicks => others | prompt | picks,
            _ => others,
        });
        long before = GgmlMetalStepKernels.PromptPicksNodes;
        Check(BackendType.GgmlMetal, attention);
        Assert.Equal(attention == Attention.TensorApiPicks, GgmlMetalStepKernels.PromptPicksNodes > before);
    }

    /// <summary>Prompts of several requests in a step, some with fewer rows than the n-gram layer's convolution reaches back, on every
    /// kernel of a GPU with Metal's tensor API against ggml's operators, and the steps behind them.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptAttention)]
    public void PromptsTogetherAnswerAsOnGgmlsOperators()
    {
        int[][] sizes = { new[] { 70, 1, 83, 2 }, new[] { 1, 71, 5, 81 }, new[] { 67, 3, 1, 75 }, new[] { 20, 100, 90, 30 }, new[] { 1, 1, 1, 1 }, new[] { 2, 1, 1, 3 } };
        int[][] together = { new[] { 0, 1, 2, 3 } };
        using IDisposable halves = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        DirectoryInfo folder = Directory.CreateTempSubdirectory("q4-prompts-together");
        try
        {
            string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(folder.FullName, "q4e.gguf"), indexerTopK: 16, qsa: true, indexerHeads: 4);
            float[][][] Answer(int parts, out long ngramLayers, out long picks)
            {
                using var _ = new MetalStepParts(parts);
                (long layersBefore, long picksBefore) = (GgmlMetalStepKernels.NgramLayerNodes, GgmlMetalStepKernels.PromptPicksNodes);
                using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal);
                float[][][] rows = Run(model, "all", sizes, together);
                (ngramLayers, picks) = (GgmlMetalStepKernels.NgramLayerNodes - layersBefore, GgmlMetalStepKernels.PromptPicksNodes - picksBefore);
                return rows;
            }
            float[][][] theirs = Answer(0, out long none, out long noPicks), ours = Answer(GgmlMetalStepKernels.All, out long ngramLayers, out long picks);
            float[][][] withoutStreams = Answer(GgmlMetalStepKernels.All & ~GgmlMetalStepKernels.HyperConnections, out long without, out _);
            Assert.Equal((0, 0, 0), (none, noPicks, without));
            Assert.Equal(4, ngramLayers);   // the fixture's one, in each step of more than 16 rows
            Assert.True(picks >= 2, $"{picks} selections on the kernels");
            for (int step = 0; step < sizes.Length; step++)
            {
                output.WriteLine($"step {step}: against ggml's operators {Errors(theirs[step], ours[step])}, without the stream nodes {Errors(theirs[step], withoutStreams[step])}");
                Qwen4ExpRuntimeTests.AssertClose(theirs[step], ours[step], 3e-3, $"step {step}");
            }
        }
        finally
        {
            folder.Delete(recursive: true);
        }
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
            float[][][] alone = Run(model, "solo", sizes, Enumerable.Range(0, 4).Select(lane => new[] { lane }).ToArray());
            (long Simd, long Tensor) Passes() => metal ? (GgmlBasicOps.TsmQsaAttnCount(), GgmlMetalStepKernels.PromptAttentionNodes(chosenCells: true)) : (0, 0);
            (long simdBefore, long tensorBefore) = Passes();
            float[][][] batched = Run(model, "batch", sizes, new[] { new[] { 0, 1, 2, 3 } });
            (long simdPasses, long tensorPasses) = Passes();
            Assert.Equal((simd, attention is Attention.TensorApi or Attention.TensorApiPicks), (simdPasses > simdBefore, tensorPasses > tensorBefore));
            float[][][] permuted = Run(model, "permuted", sizes, new[] { new[] { 2, 0, 3, 1 } });
            double tolerance = metal ? 1e-3 : 1e-2;
            for (int step = 0; step < sizes.Length; step++)
            {
                output.WriteLine($"step {step}: batched versus solo {Errors(alone[step], batched[step])}; permuted versus batched {Errors(batched[step], permuted[step])}");
                Qwen4ExpRuntimeTests.AssertClose(alone[step], batched[step], tolerance, $"step {step} versus separate chunks");
                Qwen4ExpRuntimeTests.AssertClose(batched[step], permuted[step], tolerance, $"step {step} versus a permuted batch");
            }
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>Four prompts forwarded in chunks of <paramref name="sizes"/>, those of a group in one step: each step's logits.</summary>
    private static float[][][] Run(Qwen4ExpRuntimeModel model, string label, int[][] sizes, int[][] groups)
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

    private static string Errors(float[][] expected, float[][] actual) =>
        string.Join(", ", Qwen4ExpRuntimeTests.RowErrors(expected, actual).Select(error => error.ToString("E2")));
}
