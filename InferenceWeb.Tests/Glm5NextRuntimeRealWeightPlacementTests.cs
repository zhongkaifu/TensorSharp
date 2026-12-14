// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash placements on real weights (stage S8 of docs/design/glm53flash-unified.md), in process: the runtime family
// (Glm5NextRuntimeModel, built directly: the descriptor's serving contract is still the legacy's until S10, which refuses the
// hybrid and host experts or --tp on --backend cuda) on the campaign's 4x A40 VM, every placement held to the runtime's own
// --layer-split 4 on one teacher-forced window (no placement of GLM-5.3 Flash fits one A40). Gated on the ggml_cuda pin,
// four devices and TS_TEST_GLM53_GGUF (UD-Q3_K_XL); nothing here sets the process environment.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Text;
using TensorSharp;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeRealWeightPlacementTests(ITestOutputHelper output)
{
    private const string EnvModel = Glm5NextRuntimeRealWeightServingTests.EnvModel;

    private static string ModelPath => Environment.GetEnvironmentVariable(EnvModel);

    /// <summary>A placement: its label, backend, tensor-parallel degree, whole-layer stages and host experts (-1: none set, the
    /// planner decides; 0: every layer, --cpu-moe; n: --n-cpu-moe n).</summary>
    private sealed record Placement(string Label, BackendType Backend, int Tp, int Stages, int HostLayers = -1);

    /// <summary>The window: a deterministic English document past the 2,051-cell dense budget (the decode rows select pools),
    /// then teacher-forced decode steps over its continuation.</summary>
    private const int PromptTokens = 2200, ForcedTokens = 128;

    private sealed record Window(float[][] Rows, double[] Nll, int[] Argmax, double Seconds, string Placement, string Note);

    private static List<int> Text(ModelBase model)
    {
        var sb = new StringBuilder();
        string[] words = { "lantern", "river", "ledger", "orchard", "bridge", "engine", "harbor", "library", "comet", "garden", "mill", "tower" };
        uint state = 0x2545F491u;
        uint Next() { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
        for (int i = 0; sb.Length < 40_000; i++)
            sb.Append(CultureInfo.InvariantCulture, $"Entry {i + 1}: the {words[Next() % words.Length]} by the {words[Next() % words.Length]} was " +
                $"counted {Next() % 1000} times before noon, and the keeper wrote it in the {words[Next() % words.Length]} book. ");
        return model.Tokenizer.Encode(sb.ToString(), addSpecial: false);
    }

    private Window Run(Placement p)
    {
        IDisposable hosted = p.HostLayers < 0 ? null : p.HostLayers == 0 ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests()
            : MoeCpuOffloadConfig.LayersForCurrentFlowInTests(p.HostLayers);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        try
        {
            using var model = (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(ModelPath, p.Backend, p.Tp, null, p.Stages);
            int offloaded = Enumerable.Range(0, model.Config.NumLayers).Count(model.IsExpertLayerOffloadedForTests);
            string note = $"{model.PlacementDescription}; {offloaded} MoE layers' experts on the host";
            List<int> tokens = Text(model);
            Assert.True(tokens.Count > PromptTokens + ForcedTokens, "the document is too short");
            model.ResetKVCache();
            float[] last = (float[])model.Forward(tokens.Take(PromptTokens).ToArray()).Clone();
            var rows = new float[ForcedTokens][];
            var nll = new double[ForcedTokens];
            var argmax = new int[ForcedTokens];
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < ForcedTokens; i++)
            {
                rows[i] = last;
                nll[i] = -LogProb(last, tokens[PromptTokens + i]);
                argmax[i] = Glm5NextGoldens.ArgMax(last);
                last = (float[])model.Forward(new[] { tokens[PromptTokens + i] }).Clone();
            }
            return new Window(rows, nll, argmax, sw.Elapsed.TotalSeconds, p.Label, note);
        }
        finally
        {
            hosted?.Dispose();
        }
    }

    private static double LogProb(float[] logits, int token)
    {
        double max = logits.Max(), sum = 0;
        foreach (float v in logits) sum += Math.Exp(v - max);
        return logits[token] - max - Math.Log(sum);
    }

    /// <summary>
    /// Tensor parallelism (--tp 4), the hybrid (--layer-split 2 --tp 2), host experts by the flag (--layer-split 3 --n-cpu-moe 10,
    /// where they are needed: 137 GiB over three A40s) and by the planner (--layer-split 3, no flag), and the CUDA graph executor
    /// over four stages with and without host experts, each against the runtime's --layer-split 4 on the same window: the
    /// teacher-forced NLL within 2% (the legacy's own --tp 4 against its --layer-split 4: 0.16% over 46,080 tokens, a window of
    /// 128 tokens has about 10x its noise), argmax agreement at least 85% (the legacy's own: 93.3%) and the mean |dNLL| at most
    /// 0.25 nat (the legacy's own: 0.129). A smoke gate for placements the legacy lacks; --tp 4's own gate is the paired NLL
    /// against the legacy's --tp 4 (S3's tools on the VM). Each placement's decode rate over the window is printed.
    /// </summary>
    [ModelFact(EnvModel, GgmlBackend = BackendType.GgmlCuda)]
    public void PlacementsAnswerAsTheLayerSplitOnRealWeights()
    {
        Assert.True(TestGates.GgmlDeviceCount >= 4, "four ggml_cuda devices are needed");
        Window reference = Run(new Placement("ggml_cuda ls4", BackendType.GgmlCuda, 1, 4));
        output.WriteLine($"{reference.Placement}: NLL {reference.Nll.Average():F4} over {ForcedTokens} tokens, {ForcedTokens / reference.Seconds:F2} tok/s ({reference.Note})");
        var placements = new[]
        {
            new Placement("ggml_cuda tp4", BackendType.GgmlCuda, 4, 1),
            new Placement("ggml_cuda ls2 x tp2", BackendType.GgmlCuda, 2, 2),
            new Placement("ggml_cuda ls3 --n-cpu-moe 10", BackendType.GgmlCuda, 1, 3, HostLayers: 10),
            new Placement("ggml_cuda ls3 (planner)", BackendType.GgmlCuda, 1, 3),
            new Placement("cuda ls4", BackendType.Cuda, 1, 4),
            new Placement("cuda ls4 --n-cpu-moe 4", BackendType.Cuda, 1, 4, HostLayers: 4),
        };
        var failures = new List<string>();
        foreach (Placement p in placements)
        {
            Window w;
            try { w = Run(p); }
            catch (Exception ex)
            {
                failures.Add($"{p.Label}: {ex.GetType().Name}: {ex.Message}");
                output.WriteLine($"{p.Label}: FAILED to run: {ex.GetType().Name}: {ex.Message}");
                continue;
            }
            double ratio = Math.Exp(w.Nll.Average() - reference.Nll.Average());
            double agree = Enumerable.Range(0, ForcedTokens).Count(i => w.Argmax[i] == reference.Argmax[i]) / (double)ForcedTokens;
            double absD = Enumerable.Range(0, ForcedTokens).Average(i => Math.Abs(w.Nll[i] - reference.Nll[i]));
            double rel = Enumerable.Range(0, ForcedTokens).Average(i => MuseGlimmerGoldens.Distance(reference.Rows[i], w.Rows[i]).RelL2);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{p.Label}: ppl ratio {ratio:F4}, argmax agreement {agree:P1}, mean |dNLL| {absD:F4} nat, mean relL2 {rel:E2}, " +
                $"{ForcedTokens / w.Seconds:F2} tok/s ({w.Note})"));
            if (Math.Abs(ratio - 1) > 0.02 || agree < 0.85 || absD > 0.25)
                failures.Add($"{p.Label}: ppl ratio {ratio:F4}, agreement {agree:P1}, mean |dNLL| {absD:F4}");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }
}
