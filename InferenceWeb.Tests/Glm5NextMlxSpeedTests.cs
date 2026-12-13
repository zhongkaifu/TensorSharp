// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's runtime family on MLX (stage S4b of docs/design/glm53flash-unified.md), on the synthetic fixtures: the speed of
/// its KDA layers on TensorSharp's Metal kernels against the host loop they replaced (<c>MlxGraphExecutor.KdaOnHostForTests</c>).
/// Each arm is a model of its own, loaded and warmed up once; the arms then alternate ABBA for six rounds, each round a 512-token
/// prompt on an empty cache (prompt tokens a second) and 64 decode steps after a 48-token prompt (positions 48..111, across the
/// 67-cell sparse budget; decode tokens a second). Recorded, not gated: the median of each arm with its spread (min, max).
/// </summary>
[Trait("Category", "Bench")]
public sealed class Glm5NextMlxSpeedTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-mlx-speed-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private const int PromptTokens = 512, DecodePrompt = 48, DecodeSteps = 64, Rounds = 6;

    private Glm5NextRuntimeModel Load(string fixture, Action<Glm5NextRuntimeModel> prepare)
    {
        string path = Glm5NextGoldens.WriteFixture(fixture, Path.Combine(_dir, fixture));
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        var model = Assert.IsType<Glm5NextRuntimeModel>(GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Mlx));
        prepare(model);
        return model;
    }

    /// <summary>One round on <paramref name="model"/>: prompt tokens a second, decode tokens a second.</summary>
    private static (double Prompt, double Decode) Round(ModelBase model)
    {
        int[] prompt = Glm5NextGoldens.Tokens(PromptTokens, 0x9E3779B9u);
        int[] decode = Glm5NextGoldens.Tokens(DecodePrompt + DecodeSteps, 0x85EBCA6Bu);
        model.ResetKVCache();
        var watch = Stopwatch.StartNew();
        model.Forward(prompt);
        double promptSeconds = watch.Elapsed.TotalSeconds;
        model.ResetKVCache();
        model.Forward(decode[..DecodePrompt]);
        watch.Restart();
        for (int i = DecodePrompt; i < decode.Length; i++) model.Forward(new[] { decode[i] });
        double decodeSeconds = watch.Elapsed.TotalSeconds;
        return (PromptTokens / promptSeconds, DecodeSteps / decodeSeconds);
    }

    /// <summary>Arms A and B, ABBA: the medians and spreads of both, and B's medians over A's.</summary>
    private void Compare(string what, string fixture, string nameA, Action<Glm5NextRuntimeModel> prepareA, string nameB,
        Action<Glm5NextRuntimeModel> prepareB)
    {
        using Glm5NextRuntimeModel a = Load(fixture, prepareA), b = Load(fixture, prepareB);
        Round(a);
        Round(b);
        var results = new Dictionary<string, List<(double Prompt, double Decode)>> { [nameA] = new(), [nameB] = new() };
        for (int round = 0; round < Rounds; round++)
        {
            bool aFirst = round % 4 is 0 or 3;
            foreach ((string name, ModelBase model) in aFirst ? new[] { (nameA, (ModelBase)a), (nameB, b) } : new[] { (nameB, (ModelBase)b), (nameA, a) })
                results[name].Add(Round(model));
        }
        static double Median(IEnumerable<double> v)
        {
            double[] s = v.OrderBy(x => x).ToArray();
            return s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2;
        }
        string Line(string name, Func<(double Prompt, double Decode), double> pick)
        {
            List<double> v = results[name].Select(pick).ToList();
            return string.Create(CultureInfo.InvariantCulture, $"{name} {Median(v):F1} (min {v.Min():F1}, max {v.Max():F1})");
        }
        double ratioPrompt = Median(results[nameB].Select(r => r.Prompt)) / Median(results[nameA].Select(r => r.Prompt));
        double ratioDecode = Median(results[nameB].Select(r => r.Decode)) / Median(results[nameA].Select(r => r.Decode));
        output.WriteLine($"{what} on {fixture} (MLX, {Rounds} rounds ABBA):");
        output.WriteLine($"  prompt {PromptTokens} tokens, tok/s: {Line(nameA, r => r.Prompt)}; {Line(nameB, r => r.Prompt)}; " +
                         string.Create(CultureInfo.InvariantCulture, $"{nameB}/{nameA} {ratioPrompt:F3}"));
        output.WriteLine($"  decode {DecodeSteps} steps at positions {DecodePrompt}..{DecodePrompt + DecodeSteps - 1}, tok/s: " +
                         $"{Line(nameA, r => r.Decode)}; {Line(nameB, r => r.Decode)}; " +
                         string.Create(CultureInfo.InvariantCulture, $"{nameB}/{nameA} {ratioDecode:F3}"));
    }

    private static void HostLoop(Glm5NextRuntimeModel model)
        => ((TensorSharp.MLX.MlxGraphExecutor)model.GraphExecutorForTests).KdaOnHostForTests = true;

    /// <summary>The KDA layers on the Metal kernels (A) against the host loop (B).</summary>
    [MlxTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void KdaKernelsAgainstTheHostLoop(string fixture)
        => Compare("KDA kernels vs host loop", fixture, "kernels", _ => { }, "host-loop", HostLoop);
}
