// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Teacher-forced, full-vocabulary verification parity on mixed KDA/MLA and
/// routed-expert fixtures, through GLM-5.3 Flash's shared-runtime family
/// (Glm5NextRuntimeModel; ported from the legacy native executor at stage S11 of
/// docs/design/glm53flash-unified.md). Adjacent positions straddling 256 cells
/// must not reuse a graph with the wrong per-row key extents; wide windows test
/// the verify step's width and the accepted replay. This is numerical
/// regression coverage, not a model-quality benchmark.
/// </summary>
public sealed class Glm5NextVerificationWidthTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "ts-glm-width-" + Guid.NewGuid().ToString("N"));
    private const double Tolerance = 2e-5;

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, recursive: true);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void Managed_MixedAttention_AllVerifyRowsMatchSequential(bool quantized, bool sparse)
        => Check(BackendType.Cpu, tensorParallel: false, degree: 1, quantized, sparse);

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void PinnedGgml_MixedAttention_AllVerifyRowsMatchSequential(bool quantized, bool sparse)
        => Check(TestGates.PinnedGgmlBackend, tensorParallel: false, degree: 1, quantized, sparse);

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void TwoGgmlCudaDevices_Quantized_AllVerifyRowsMatchSequential(bool tensorParallel, bool sparse)
        => Check(BackendType.GgmlCuda, tensorParallel, degree: 2, quantized: true, sparse);

    private void Check(BackendType backend, bool tensorParallel, int degree, bool quantized, bool sparse)
    {
        Directory.CreateDirectory(_directory);
        string path = GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture(
            Path.Combine(_directory, "mixed.gguf"), numHeads: 4, quantizeAttentionOutput: quantized,
            numLayers: 2, mixedAttention: true, routedExperts: true, quantizeExperts: quantized,
            contextLength: 512, indexerTopK: sparse ? 4 : 1024, kdaHeadDim: Glm5NextTpFixtureLane.KdaHeadDim);
        using var env = new EnvScope();
        foreach (string name in new[]
        {
            "TS_N_CPU_MOE", "TS_CPU_MOE", "TENSORSHARP_TP_DEGREE", "TENSORSHARP_LAYER_SPLIT_DEGREE",
        }) env.Set(name, null);
        env.ClearSpeculationVars();
        env.Set("MAX_CONTEXT", "512");

        using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, backend,
            tpDegree: tensorParallel ? degree : 1, layerSplitDegree: tensorParallel ? 1 : degree);
        var target = Assert.IsAssignableFrom<ISpeculativeTarget>(model);
        Assert.True(target.SpeculationProfitable);
        int vocab = model.Config.VocabSize;
        double worst = 0;
        // Adjacent prefixes on either side of 256 cells, every verify width to 9 and the widest window the runtime keeps
        // per-row KDA inputs for (16 rows, StandardDecoderModel.SmallChunkRows); the same model and its graph caches serve
        // every position and width.
        foreach (int width in new[] { 2, 3, 4, 5, 6, 7, 8, 9, 16 })
        foreach (int prefixLength in new[] { 255, 257 })
        {
            int[] prompt = Enumerable.Range(0, prefixLength).Select(i => 3 + (i * 17 + i / 7) % 120).ToArray();
            int[] window = Enumerable.Range(0, width).Select(i => 2 + (i * 29 + width) % 120).ToArray();
            int keep = width - 1;
            float[][] expected = new float[width][];

            void Refill()
            {
                model.ResetKVCache();
                model.ForwardRefill(prompt);
                Assert.Equal(prefixLength, target.CacheSeqLen);
            }

            Refill();
            for (int row = 0; row < width; row++)
                expected[row] = (float[])model.Forward(new[] { window[row] }).Clone();
            float[] expectedAfterWindow = (float[])model.Forward(new[] { 91 }).Clone();
            Refill();
            for (int row = 0; row < keep; row++) model.Forward(new[] { window[row] });
            float[] expectedAfterReplay = (float[])model.Forward(new[] { 93 }).Clone();

            // The runtime's protocol: the verify keeps every row's KDA inputs until the step says how many rows it keeps
            // (SpecOnVerifyAccepted, decision D3) or rolls the window back (SpecRestoreRecurrentState).
            string label = $"{backend} degree={degree} tp={tensorParallel} quant={quantized} sparse={sparse} prefix={prefixLength} width={width}";
            Refill();
            target.SpecEnsureCapacity(prefixLength + width + 1);
            target.SpecSnapshotRecurrentState();
            var actual = new float[width * vocab];
            Array.Fill(actual, float.NaN);
            target.SpecForward(window, null, actual, allLogitsRows: true);
            Assert.Equal(prefixLength + width, target.CacheSeqLen);
            for (int row = 0; row < width; row++)
                Compare(expected[row], actual.AsSpan(row * vocab, vocab), label + $" row={row}", ref worst);
            // Every row kept: the state is the sequential decode's after the window.
            target.SpecOnVerifyAccepted(width - 1, width);
            Compare(expectedAfterWindow, model.Forward(new[] { 91 }), label + " committed state", ref worst);

            // The window rolled back to its anchor, then its first rows replayed: the state is the sequential decode's there.
            Refill();
            target.SpecSnapshotRecurrentState();
            target.SpecForward(window, null, new float[width * vocab], allLogitsRows: true);
            target.SpecRestoreRecurrentState();
            target.SpecRewindCache(prefixLength);
            var replay = new float[vocab];
            target.SpecForward(window[..keep], null, replay, allLogitsRows: false);
            target.SpecOnVerifyAccepted(keep - 1, keep);
            Assert.Equal(prefixLength + keep, target.CacheSeqLen);
            Compare(expected[keep - 1], replay, label + " replay row", ref worst);
            Compare(expectedAfterReplay, model.Forward(new[] { 93 }), label + " replay state", ref worst);
            output.WriteLine($"{label}: all {width * vocab} verify logits and both continuations passed; worstAbs={worst:G9}");
        }
    }

    private static void Compare(float[] expected, ReadOnlySpan<float> actual, string label, ref double worst)
    {
        Assert.Equal(expected.Length, actual.Length);
        int expectedTop = 0, actualTop = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(expected[i]) && float.IsFinite(actual[i]), $"{label}: non-finite logit {i}");
            double error = Math.Abs((double)expected[i] - actual[i]);
            worst = Math.Max(worst, error);
            Assert.True(error <= Tolerance * (1 + Math.Abs(expected[i])),
                $"{label}: logit {i}, expected={expected[i]:R}, actual={actual[i]:R}, error={error:G9}, tolerance={Tolerance:G}");
            if (expected[i] > expected[expectedTop]) expectedTop = i;
            if (actual[i] > actual[actualTop]) actualTop = i;
        }
        Assert.Equal(expectedTop, actualTop);
    }
}
