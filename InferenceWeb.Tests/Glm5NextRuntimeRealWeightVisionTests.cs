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
    /// The tower's rows on the published mmproj against the legacy encoder's on the same images, per lane, both held to the exact
    /// reference, the legacy's managed F32 encoder (the legacy's direct-CUDA lane encoded there; its ggml_cuda encoder rounds far from
    /// it on real images). The gate is the spread rule (summed 1 - cos within 1.25x the legacy lanes' own
    /// distance, ggml_cuda against managed CPU, on the same image), or every row's cosine at least 0.99999. Encode times are
    /// printed (the speed gate is Glm5NextVisionSpeedTests').
    /// </summary>
    [ModelFact(EnvMmproj, GgmlBackend = BackendType.GgmlCuda)]
    public void TowerRowsMatchTheLegacyEncoderOnRealWeights()
    {
        // The runtime's towers encode every image first, the legacy encoders after: the legacy frees its tensors without releasing
        // their cached device copies (D32), and a graph tower encoding after it in the same process read a freed device buffer on
        // ggml_cuda (cudaMemcpyAsync: invalid argument, the A40, S3); its stale entries are dropped before anything else runs.
        var ggml = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        var cpu = new CpuAllocator(BlasEnum.DotNet);
        string[] images = Images();
        var prepared = new List<(string Image, float[] Pixels, int H, int W)>();
        var towerRows = new List<(float[] Rows, double Ms)>();
        var directRows = new List<(float[] Rows, double Ms)>();
        int width, patch, merge;
        static float[] Rows(Func<float[], int, int, Tensor> encode, float[] pixels, int h, int w, out double ms)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            using Tensor t = encode(pixels, h, w);
            float[] v = t.GetElementsAsFloat(checked((int)t.ElementCount()));
            ms = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            return v;
        }
        using (var tower = QwenVLVisionTower.FromGlmOcr(Mmproj, ggml, BackendType.GgmlCuda))
        {
            width = tower.ProjectionDim;
            patch = tower.PatchSize;
            merge = tower.SpatialMergeSize;
            var processor = new GlmNextImageProcessor(patch, merge);
            foreach (string image in images)
            {
                var (pixels, h, w) = processor.ProcessImage(image);
                prepared.Add((image, pixels, h, w));
                towerRows.Add((Rows(tower.Encode, pixels, h, w, out double ms), ms));
            }
        }
        try
        {
            using var direct = QwenVLVisionTower.FromGlmOcr(Mmproj, new TensorSharp.Cuda.CudaAllocator(0), BackendType.Cuda);
            foreach (var (_, pixels, h, w) in prepared)
                directRows.Add((Rows(direct.Encode, pixels, h, w, out double ms), ms));
        }
        catch (Exception e) when (directRows.Count == 0)
        {
            output.WriteLine($"direct CUDA: not run ({e.GetType().Name}: {e.Message})");
        }
        var failures = new List<string>();
        using (var legacyCuda = new GlmNextVisionEncoder(Mmproj, ggml))
        using (var legacyCpu = new GlmNextVisionEncoder(Mmproj, cpu))
        {
            for (int i = 0; i < prepared.Count; i++)
            {
                var (image, pixels, h, w) = prepared[i];
                float[] lc = Rows(legacyCuda.Encode, pixels, h, w, out double lcMs), lp = Rows(legacyCpu.Encode, pixels, h, w, out double lpMs);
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
                // Held to the exact reference (the legacy's managed F32 encoder), the unit the legacy's ggml_cuda encoder's own distance
                // from it: on real images that encoder is 4.9e-2..3.7e-1 summed 1 - cos from the exact rows (A40, S3), so holding the
                // tower to it penalized the tower for being closer to exact (D27). Its distance from the legacy's ggml_cuda rows is
                // printed.
                Check("ggml_cuda vs exact (legacy managed F32)", lp, towerRows[i].Rows, towerRows[i].Ms, lcMs);
                var toLegacyGgml = Glm5NextVisionGoldens.TowerDistance(new[] { lc }, new[] { towerRows[i].Rows }, width);
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"   ggml_cuda vs the legacy's ggml_cuda rows: summed 1-cos {toLegacyGgml.Summed:E3}, min cos {toLegacyGgml.MinCos:F9}"));
                if (i < directRows.Count) Check("cuda vs legacy (managed CPU)", lp, directRows[i].Rows, directRows[i].Ms, lpMs);
            }
        }
        GgmlBasicOps.ClearHostBufferCache();
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    /// <summary>
    /// D27's evidence on real images (Bench, printed, never asserted): each ggml_cuda tower candidate
    /// (<see cref="Glm5NextVisionSpeedTests.PolicyOf"/>: the shipped default - the legacy's arithmetic since D27 -, exact F32, the
    /// Qwen-VL towers' tensor cores) against the exact reference (the legacy's managed F32 encoder; the direct-CUDA tower's exact F32 sits 1e-6 from
    /// it) and against the legacy's own ggml_cuda encoder, with its encode time (median of 3 after a warm-up). Every candidate
    /// encodes before any legacy encoder runs (D32).
    /// </summary>
    [Trait("Category", "Bench")]
    [ModelFact(EnvMmproj, GgmlBackend = BackendType.GgmlCuda)]
    public void GgmlCudaTowerCandidatesOnRealImages()
    {
        var ggml = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        string[] images = Images();
        var candidates = new[] { "default", "exact", "tensor-cores" };
        var rows = new Dictionary<string, List<float[]>>();
        var ms = new Dictionary<string, List<double>>();
        var prepared = new List<(float[] Pixels, int H, int W)>();
        int width = 0;
        foreach (string name in candidates)
        {
            using var tower = QwenVLVisionTower.FromGlmOcr(Mmproj, ggml, BackendType.GgmlCuda, executor: null,
                policy: Glm5NextVisionSpeedTests.PolicyOf(name, BackendType.GgmlCuda));
            width = tower.ProjectionDim;
            if (prepared.Count == 0)
            {
                var processor = new GlmNextImageProcessor(tower.PatchSize, tower.SpatialMergeSize);
                foreach (string image in images) prepared.Add(processor.ProcessImage(image));
            }
            rows[name] = new List<float[]>();
            ms[name] = new List<double>();
            foreach (var (pixels, h, w) in prepared)
            {
                using (Tensor warm = tower.Encode(pixels, h, w)) { }
                var times = new List<double>();
                float[] last = null;
                for (int r = 0; r < 3; r++)
                {
                    long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    using Tensor t = tower.Encode(pixels, h, w);
                    last = t.GetElementsAsFloat(checked((int)t.ElementCount()));
                    times.Add(System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                }
                rows[name].Add(last);
                ms[name].Add(times.OrderBy(x => x).ElementAt(1));
            }
        }
        var exact = new List<float[]>();
        var legacyGgml = new List<float[]>();
        using (var legacyCpu = new GlmNextVisionEncoder(Mmproj, new CpuAllocator(BlasEnum.DotNet)))
        using (var legacyCuda = new GlmNextVisionEncoder(Mmproj, ggml))
            foreach (var (pixels, h, w) in prepared)
            {
                using (Tensor t = legacyCpu.Encode(pixels, h, w)) exact.Add(t.GetElementsAsFloat(checked((int)t.ElementCount())));
                using (Tensor t = legacyCuda.Encode(pixels, h, w)) legacyGgml.Add(t.GetElementsAsFloat(checked((int)t.ElementCount())));
            }
        GgmlBasicOps.ClearHostBufferCache();
        for (int i = 0; i < prepared.Count; i++)
        {
            var own = Glm5NextVisionGoldens.TowerDistance(new[] { exact[i] }, new[] { legacyGgml[i] }, width);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{Path.GetFileName(images[i])}: the legacy's ggml_cuda encoder vs exact: summed 1-cos {own.Summed:E3}, min cos {own.MinCos:F6}"));
            foreach (string name in candidates)
            {
                var toExact = Glm5NextVisionGoldens.TowerDistance(new[] { exact[i] }, new[] { rows[name][i] }, width);
                var toLegacy = Glm5NextVisionGoldens.TowerDistance(new[] { legacyGgml[i] }, new[] { rows[name][i] }, width);
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"   {name,-12}: vs exact summed 1-cos {toExact.Summed:E3} (min cos {toExact.MinCos:F6}); vs the legacy's ggml_cuda " +
                    $"{toLegacy.Summed:E3} (min cos {toLegacy.MinCos:F6}); {ms[name][i]:F1} ms"));
            }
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
        using (ModelBase model = GlmDsaArchitecture.CreateLegacyModel(path, BackendType.GgmlCuda, layerSplitDegree: Stages))
        {
            Assert.IsType<GlmDsaModel>(model);
            legacy = Answers(model, null);
        }
        // The legacy encoder frees its tensors without releasing their cached device copies (D32): drop them before the runtime
        // family allocates (see TowerRowsMatchTheLegacyEncoderOnRealWeights).
        GgmlBasicOps.ClearHostBufferCache();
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
