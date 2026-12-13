// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash's image path on real weights (the VM part of stage S7 of docs/design/glm53flash-unified.md), in process, on the
// ggml_cuda pin: the GLM-OCR graph tower against the legacy encoder on the published mmproj (TS_TEST_GLM53_MMPROJ), and image
// answers of the runtime family against the legacy model on the real checkpoint (TS_TEST_GLM53_GGUF, whole-layer stages over every
// visible GPU). Images: TS_TEST_GLM53_IMAGES (a directory of PNG / JPEG files) or the repository's DeepSeek41Vision fixtures.
// eng/validation/glm5next-vision-vm.sh runs it. Nothing here runs on the Mac (no checkpoint fits, D2): its skips are not passes.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeRealWeightVisionTests(ITestOutputHelper output)
{
    internal const string EnvMmproj = Glm5NextVisionSpeedTests.EnvMmproj;
    internal const string EnvImages = "TS_TEST_GLM53_IMAGES";

    /// <summary>A greedy parting on real weights is a near-tie at most this far (nats) below the reference's token (§6.1).</summary>
    private const double NearTieNats = 0.05;

    private const int AnswerTokens = 48;

    private static string Mmproj
    {
        get
        {
            string path = Environment.GetEnvironmentVariable(EnvMmproj);
            Assert.True(!string.IsNullOrEmpty(path) && File.Exists(path), $"{EnvMmproj} must name GLM-5.3 Flash's mmproj (mmproj-BF16.gguf)");
            return path;
        }
    }

    private static string[] Images()
    {
        string dir = Environment.GetEnvironmentVariable(EnvImages);
        if (string.IsNullOrEmpty(dir))
        {
            var at = new DirectoryInfo(AppContext.BaseDirectory);
            while (at != null && !Directory.Exists(Path.Combine(at.FullName, "InferenceWeb.Tests", "Fixtures", "DeepSeek41Vision"))) at = at.Parent;
            Assert.True(at != null, "cannot locate the repository's DeepSeek41Vision images; set " + EnvImages);
            dir = Path.Combine(at.FullName, "InferenceWeb.Tests", "Fixtures", "DeepSeek41Vision");
        }
        string[] files = Directory.EnumerateFiles(dir).Where(f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase)
            || f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase))
            .OrderBy(f => f, StringComparer.Ordinal).ToArray();
        Assert.NotEmpty(files);
        return files;
    }

    /// <summary>
    /// The tower's rows on the published mmproj against the legacy encoder's on the same images, per lane: ggml_cuda against the
    /// legacy's ggml_cuda encoder (its one-graph blocks); direct CUDA (where a CUDA device is visible) against the legacy's direct-CUDA
    /// lane, which encoded on the managed CPU path. The gate is the spread rule (summed 1 - cos within 1.25x the legacy lanes' own
    /// distance, ggml_cuda against managed CPU, on the same image), or every row's cosine at least 0.99999. Encode times are
    /// printed (the speed gate is Glm5NextVisionSpeedTests').
    /// </summary>
    [ModelFact(EnvMmproj, GgmlBackend = BackendType.GgmlCuda)]
    public void TowerRowsMatchTheLegacyEncoderOnRealWeights()
    {
        var ggml = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        var cpu = new CpuAllocator(BlasEnum.DotNet);
        using var legacyCuda = new GlmNextVisionEncoder(Mmproj, ggml);
        using var legacyCpu = new GlmNextVisionEncoder(Mmproj, cpu);
        using var tower = QwenVLVisionTower.FromGlmOcr(Mmproj, ggml, BackendType.GgmlCuda);
        QwenVLVisionTower direct = null;
        try
        {
            direct = QwenVLVisionTower.FromGlmOcr(Mmproj, new TensorSharp.Cuda.CudaAllocator(0), BackendType.Cuda);
        }
        catch (Exception e)
        {
            output.WriteLine($"direct CUDA: not run ({e.GetType().Name}: {e.Message})");
        }
        try
        {
            var processor = new GlmNextImageProcessor(tower.PatchSize, tower.SpatialMergeSize);
            var failures = new List<string>();
            foreach (string image in Images())
            {
                var (pixels, h, w) = processor.ProcessImage(image);
                float[] Rows(Func<float[], int, int, Tensor> encode, out double ms)
                {
                    long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    using Tensor t = encode(pixels, h, w);
                    float[] v = t.GetElementsAsFloat(checked((int)t.ElementCount()));
                    ms = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    return v;
                }
                float[] lc = Rows(legacyCuda.Encode, out double lcMs), lp = Rows(legacyCpu.Encode, out double lpMs), rc = Rows(tower.Encode, out double rcMs);
                int width = tower.ProjectionDim;
                var legacySpread = Glm5NextVisionGoldens.TowerDistance(new[] { lp }, new[] { lc }, width);
                void Check(string lane, float[] reference, float[] got, double ms, double refMs)
                {
                    var d = Glm5NextVisionGoldens.TowerDistance(new[] { reference }, new[] { got }, width);
                    bool pass = d.MinCos >= Glm5NextRuntimeVisionTests.F32RowCosine || d.Summed <= Glm5NextRuntimeVisionTests.SpreadMultiple * legacySpread.Summed;
                    string line = string.Create(CultureInfo.InvariantCulture,
                        $"{Path.GetFileName(image)} {w}x{h} ({lc.Length / width} rows) {lane}: min cos {d.MinCos:F9}, summed 1-cos {d.Summed:E3}, relL2 " +
                        $"{d.WorstRelL2:E3}; the legacy lanes' own summed 1-cos {legacySpread.Summed:E3} (min cos {legacySpread.MinCos:F9}); " +
                        $"{ms:F0} ms against the legacy's {refMs:F0} ms (first encodes) -> {(pass ? "PASS" : "FAIL")}");
                    output.WriteLine(line);
                    if (!pass) failures.Add(line);
                }
                Check("ggml_cuda vs legacy ggml_cuda", lc, rc, rcMs, lcMs);
                if (direct != null) Check("cuda vs legacy (managed CPU)", lp, Rows(direct.Encode, out double dMs), dMs, lpMs);
            }
            Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
        }
        finally
        {
            direct?.Dispose();
        }
    }

    private static int Stages => Math.Max(1, TestGates.GgmlDeviceCount);

    /// <summary>The template's user turn with one image (thinking off: the answer starts at once).</summary>
    private static List<int> ImagePrompt(ModelBase model)
        => model.Tokenizer.Encode("[gMASK]<sop><|user|><|begin_of_image|><|image|><|end_of_image|>What is in this image? Answer in one sentence." +
            "<|assistant|><think></think>", addSpecial: false);

    private sealed record Answer(string Image, int PromptTokens, int[] Tokens, float[][] Logits);

    /// <summary>Greedy answers (<see cref="AnswerTokens"/> tokens) to one image each, through the model's multimodal injector;
    /// with <paramref name="forced"/>, teacher-forced on those tokens (their logits kept).</summary>
    private List<Answer> Answers(ModelBase model, IReadOnlyList<Answer> forced)
    {
        ((IVisionCapableModel)model).LoadVisionEncoder(Mmproj);
        var answers = new List<Answer>();
        string[] images = Images();
        for (int i = 0; i < images.Length; i++)
        {
            var history = new List<ChatMessage> { new() { Role = "user", Content = "What is in this image?", ImagePaths = new() { images[i] } } };
            model.ResetKVCache();
            int[] expanded = model.MultimodalInjector.ProcessPromptTokens(history, ImagePrompt(model), "rw").ToArray();
            Assert.True(model.MultimodalInjector.QueuePromptEmbeddings(0, "rw"), "the injector queued no rows");
            float[] last = (float[])model.ForwardRefill(expanded).Clone();
            model.MultimodalInjector.ClearPreparedPromptState("rw");
            var tokens = new int[AnswerTokens];
            var logits = new float[AnswerTokens][];
            for (int s = 0; s < AnswerTokens; s++)
            {
                logits[s] = last;
                tokens[s] = forced?[i].Tokens[s] ?? Glm5NextGoldens.ArgMax(last);
                last = (float[])model.Forward(new[] { tokens[s] }).Clone();
            }
            answers.Add(new Answer(Path.GetFileName(images[i]), expanded.Length, tokens, logits));
        }
        return answers;
    }

    /// <summary>
    /// Image answers on the real checkpoint: the legacy model's greedy answers, then the runtime family's teacher-forced on them;
    /// each of the runtime's own choices equals the legacy's or parts at a near-tie (the runtime's token within
    /// <see cref="NearTieNats"/> of the legacy's in the runtime's log-probabilities there), and the same prompt lengths.
    /// </summary>
    [ModelFact(Glm5NextRuntimeRealWeightServingTests.EnvModel, GgmlBackend = BackendType.GgmlCuda)]
    public void ImageAnswersMatchTheLegacyOnRealWeights()
    {
        string path = Environment.GetEnvironmentVariable(Glm5NextRuntimeRealWeightServingTests.EnvModel);
        List<Answer> legacy;
        using (ModelBase model = ModelBase.Create(path, BackendType.GgmlCuda, layerSplitDegree: Stages))
        {
            Assert.IsType<GlmDsaModel>(model);
            legacy = Answers(model, null);
        }
        List<Answer> runtime;
        using (ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda, layerSplitDegree: Stages))
        {
            Assert.IsType<Glm5NextRuntimeModel>(model);
            runtime = Answers(model, legacy);
            var hard = new List<string>();
            for (int i = 0; i < legacy.Count; i++)
            {
                Assert.Equal(legacy[i].PromptTokens, runtime[i].PromptTokens);
                int parted = -1;
                for (int s = 0; s < AnswerTokens && parted < 0; s++)
                    if (Glm5NextGoldens.ArgMax(runtime[i].Logits[s]) != legacy[i].Tokens[s]) parted = s;
                string text = model.Tokenizer.Decode(legacy[i].Tokens.ToList());
                if (parted < 0)
                {
                    output.WriteLine($"{legacy[i].Image}: {AnswerTokens}/{AnswerTokens} tokens equal ({legacy[i].PromptTokens} prompt tokens): {text}");
                    continue;
                }
                float[] at = runtime[i].Logits[parted];
                int ours = Glm5NextGoldens.ArgMax(at), want = legacy[i].Tokens[parted];
                double gap = at[ours] - at[want];   // log-softmax differences are logit differences
                string line = string.Create(CultureInfo.InvariantCulture,
                    $"{legacy[i].Image}: parts at token {parted} ({ours} for the legacy's {want}, {gap:F4} nat): legacy '{text}'");
                output.WriteLine(line);
                if (!(gap <= NearTieNats)) hard.Add(line);
            }
            Assert.True(hard.Count == 0, $"{hard.Count} partings past the near-tie bound ({NearTieNats} nat): {string.Join("; ", hard)}");
        }
    }
}
