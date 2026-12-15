// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash on real weights, a diagnosis probe (stage S6b of docs/design/glm53flash-unified.md, decision D48): the runtime family
// teacher-forced on one recorded greedy stream (eng/TeacherForcedNll's --cases file: [{"name", "prompt", "continuation"}], the prompt
// rendered as the server renders it), every layer's row (StandardDecoderModel.CaptureLayersForTests: the streams' mean after the
// layer) and the logits' top 10 written at the probed positions, so two lanes' runs on the same stream can be compared layer by layer
// (eng/validation/glm53flash-layer-probe-compare.py): where a lane's row first moves away from another's at a position where its
// forced token's log-probability does. Opt-in: TS_TEST_GLM53_GGUF (the GGUF's first shard) and TS_TEST_GLM53_PROBE_OUT (a directory;
// without it the test returns before loading); TS_TEST_GLM53_PROBE_CASES (the cases file), TS_TEST_GLM53_PROBE_CASE (default
// greedy-0), TS_TEST_GLM53_PROBE_AT (positions FROM-TO, default 76-86) and TS_TEST_GLM53_PROBE_BACKEND (ggml_cuda, ggml_vulkan or
// cuda; default ggml_cuda) choose the run; TS_TEST_GLM53_PROBE_ROUTERS (layers, e.g. 21,23) also writes those layers' routing at
// every probed position (routers.json: each expert's selection score, sigmoid(router logit) + exp_probs_b, and the gap between
// the 8th and the 9th; the router's product tapped, StandardDecoderModel.ProductTapPrefixesForTests). Every visible device is a
// whole-layer stage. Nothing here sets the environment.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeRealWeightLayerProbeTests(ITestOutputHelper output)
{
    private const string EnvModel = Glm5NextRuntimeRealWeightServingTests.EnvModel;

    private static BackendType Backend => Environment.GetEnvironmentVariable("TS_TEST_GLM53_PROBE_BACKEND") switch
    {
        "ggml_vulkan" => BackendType.GgmlVulkan,
        "cuda" => BackendType.Cuda,
        _ => BackendType.GgmlCuda,
    };

    /// <summary>Writes <c>layers.f32</c> (per probed position, layer-major: [layers][hidden] F32, the positions in order) and
    /// <c>probe.json</c> (the run, the positions, each one's forced token, its log-probability and the top 10) to
    /// TS_TEST_GLM53_PROBE_OUT. Asserts only that the run captured every layer at every probed position.</summary>
    [ModelFact(EnvModel)]
    public void WritesEveryLayersRowOnAForcedStream()
    {
        string outDir = Environment.GetEnvironmentVariable("TS_TEST_GLM53_PROBE_OUT");
        if (string.IsNullOrEmpty(outDir))
        {
            output.WriteLine("TS_TEST_GLM53_PROBE_OUT is not set: the probe does not run.");
            return;
        }
        string casesFile = Environment.GetEnvironmentVariable("TS_TEST_GLM53_PROBE_CASES")
            ?? throw new InvalidOperationException("TS_TEST_GLM53_PROBE_CASES names the cases file");
        string caseName = Environment.GetEnvironmentVariable("TS_TEST_GLM53_PROBE_CASE") ?? "greedy-0";
        string[] at = (Environment.GetEnvironmentVariable("TS_TEST_GLM53_PROBE_AT") ?? "76-86").Split('-');
        int from = int.Parse(at[0]), to = int.Parse(at[^1]);
        var cases = JsonSerializer.Deserialize<List<Dictionary<string, string>>>(File.ReadAllText(casesFile))!;
        Dictionary<string, string> c = cases.Single(x => x["name"] == caseName);
        Directory.CreateDirectory(outDir);

        BackendType backend = Backend;
        using var model = (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(
            Environment.GetEnvironmentVariable(EnvModel), backend, layerSplitDegree: Math.Max(1, TestGates.GgmlDeviceCount));
        Assert.IsType<Glm5NextRuntimeModel>(model);
        // As eng/TeacherForcedNll --cases tokenizes a case: the prompt alone, then the continuation's tokens after it.
        int[] p = model.Tokenizer.Encode(c["prompt"], addSpecial: false).ToArray();
        int[] f = model.Tokenizer.Encode(c["prompt"] + c["continuation"], addSpecial: false).ToArray();
        Assert.True(f.Length > p.Length && f.AsSpan(0, p.Length).SequenceEqual(p), "the continuation does not extend the prompt's tokens");
        int[] cont = f[p.Length..];
        to = Math.Min(to, cont.Length - 1);

        int layers = model.Config.NumLayers, hidden = model.Config.HiddenSize, vocab = model.Config.VocabSize;
        int[] routerLayers = (Environment.GetEnvironmentVariable("TS_TEST_GLM53_PROBE_ROUTERS") ?? "")
            .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        if (routerLayers.Length > 0)
        {
            model.ProductTapPrefixesForTests = routerLayers.Select(l => $"blk.{l}.ffn_gate_inp.weight").ToArray();
            // Every probed step emits its graph (a decode step that advances the previous one's emits nothing, so taps nothing).
            model.DecodeAdvanceDisabled = true;
        }
        var routerBias = routerLayers.ToDictionary(l => l, l => model.WeightValuesForTests($"blk.{l}.exp_probs_b.bias"));
        var routers = new List<object>();
        var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
        const string id = "probe";
        unified.EnsureSequenceSlot(id, p.Length + cont.Length + 16);
        var logits = new float[1][];
        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { p }, new[] { 0 }, logits));
        var rows = new List<object>();
        using var bin = new BinaryWriter(File.Create(Path.Combine(outDir, "layers.f32")));
        // logits[0] is the distribution of the continuation's token j; feeding token j gives position j + 1's.
        for (int j = 0; j <= to; j++)
        {
            if (j >= from)
            {
                float[] row = logits[0];
                double max = row.Max(), sum = 0;
                for (int v = 0; v < vocab; v++) sum += Math.Exp(row[v] - max);
                double logZ = max + Math.Log(sum);
                int[] top = Enumerable.Range(0, vocab).OrderByDescending(v => row[v]).Take(10).ToArray();
                rows.Add(new { pos = j, t = cont[j], lp = Math.Round(row[cont[j]] - logZ, 6), top, top_lp = top.Select(v => Math.Round(row[v] - logZ, 5)).ToArray() });
                float[][] captures = model.LayerCapturesForTests;
                Assert.True(captures != null && captures.Length == layers, $"position {j}: {captures?.Length ?? 0} layers captured, not {layers}");
                foreach (float[] layer in captures)
                    for (int i = 0; i < hidden; i++) bin.Write(layer[i]);
                foreach (int l in routerLayers)
                {
                    Assert.True(model.ProductCapturesForTests?.TryGetValue($"blk.{l}.ffn_gate_inp.weight", out float[] logit) == true,
                        $"position {j}: layer {l}'s router was not tapped");
                    logit = model.ProductCapturesForTests[$"blk.{l}.ffn_gate_inp.weight"];
                    float[] bias = routerBias[l];
                    double[] score = logit.Select((x, e) => 1.0 / (1.0 + Math.Exp(-(double)x)) + (bias?[e] ?? 0)).ToArray();
                    int[] order = Enumerable.Range(0, score.Length).OrderByDescending(e => score[e]).ToArray();
                    routers.Add(new { pos = j, layer = l, top9 = order.Take(9).ToArray(), score9 = order.Take(9).Select(e => Math.Round(score[e], 7)).ToArray(),
                        gap89 = score[order[7]] - score[order[8]], logits = logit, bias_known = bias != null });
                }
            }
            if (j == to) break;
            // The forward that gives position j + 1 captures every layer when that position is probed.
            model.CaptureLayersForTests = j + 1 >= from ? Enumerable.Range(0, layers).ToArray() : null;
            Assert.True(unified.TryForwardUnified(new[] { id }, new[] { new[] { cont[j] } }, new[] { p.Length + j }, logits));
        }
        model.CaptureLayersForTests = null;
        model.ProductTapPrefixesForTests = null;
        model.OnSequenceReleased(id);
        if (routerLayers.Length > 0) File.WriteAllText(Path.Combine(outDir, "routers.json"), JsonSerializer.Serialize(routers));
        File.WriteAllText(Path.Combine(outDir, "probe.json"), JsonSerializer.Serialize(new
        {
            backend = backend.ToString(), stages = Math.Max(1, TestGates.GgmlDeviceCount), @case = caseName, prompt_tokens = p.Length,
            layers, hidden, from, to, rows,
        }));
        output.WriteLine($"{caseName} on {backend}: positions {from}..{to}, {layers} layers of {hidden} each written to {outDir}");
    }
}
