// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Mistral 5's image input on the runtime: the tokens an image takes in the prompt (<see cref="NemoChonkMultimodalPrompt"/>), its rows in the text
/// model and in both kinds of drafter, and the engine with its prefix cache. The forwards are held to the double-precision references of the two
/// networks (<see cref="PixtralVisionSynthetic.Reference"/>, <see cref="NemoChonkReference"/>). The tower by itself is
/// <see cref="PixtralVisionTowerTests"/>'.
/// </summary>
public sealed class NemoChonkVisionTests : IDisposable
{
    private const int Hidden = 64, Vocab = 128;
    private const int Eos = 2, OpenTurn = 3, CloseTurn = 4, Image = 10, Break = 12, End = 13;

    /// <summary>Pixels of a merged token's side in the fixture's tower (patch 4, merge 2).</summary>
    private const int Unit = 8;

    /// <summary>The published vocabulary's control tokens, at their ids; the fixture's other tokens are the bytes.</summary>
    private static readonly (int Id, string Token)[] s_control =
    {
        (1, "<s>"), (Eos, "</s>"), (OpenTurn, "[INST]"), (CloseTurn, "[/INST]"), (7, "[TOOL_RESULTS]"), (8, "[/TOOL_RESULTS]"), (Image, "[IMG]"),
        (Break, "[IMG_BREAK]"), (End, "[IMG_END]"),
    };

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-nemochonk-vision-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public NemoChonkVisionTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static BackendType Backend(string executor) => executor switch
    {
        "managed" => BackendType.Cpu, "ggml" => TestGates.PinnedGgmlBackend, "mlx" => BackendType.Mlx,
        _ => throw new ArgumentOutOfRangeException(nameof(executor)),
    };

    /// <summary>How far the logits of a prompt with a picture may be from the references'. ggml-cpu takes the projector's GELU from a table of F16
    /// values, which puts the tower's rows 5e-4 off; the text model makes about 3e-3 of that.</summary>
    private static double Tolerance(BackendType backend) => backend switch { BackendType.Cpu => 2e-5, BackendType.GgmlCpu => 6e-3, _ => 3e-2 };

    /// <summary>The same where the picture's rows are the reference's own: the text model's part.</summary>
    private static double TextTolerance(BackendType backend) => backend switch { BackendType.Cpu => 2e-5, BackendType.GgmlCpu => 1e-4, _ => 3e-2 };

    // ---------------------------------------------------------------- fixtures

    /// <param name="streams">The backend whose greedy streams the test compares (<see cref="NemoChonkSyntheticModelBuilder.EveryPick"/>).</param>
    private string Text(bool mtp = false, BackendType streams = BackendType.Cpu, uint window = 8192)
    {
        var builder = new NemoChonkSyntheticModelBuilder { Vocab = Vocab, Mtp = mtp, EveryPick = streams == BackendType.GgmlVulkan, ContextLength = window };
        List<SyntheticGguf.Kv> kv = builder.Metadata(mtp);
        var tokens = (SyntheticGguf.StrArr)kv.Single(k => k.Key == "tokenizer.ggml.tokens");
        var types = (SyntheticGguf.I32Arr)kv.Single(k => k.Key == "tokenizer.ggml.token_type");
        (string[] names, int[] kinds) = (tokens.V.ToArray(), types.V.ToArray());
        foreach (var (id, token) in s_control) (names[id], kinds[id]) = (token, 3);
        (tokens.V, types.V) = (names, kinds);
        string path = Path.Combine(_dir, $"text-{mtp}.gguf");
        SyntheticGguf.Write(path, kv, builder.Tensors());
        return path;
    }

    private string Mmproj(PixtralVisionSynthetic shape = null, string name = "mmproj")
        => (shape ?? PixtralVisionSynthetic.Small with { Projection = Hidden }).Write(Path.Combine(_dir, name + ".gguf"));

    private static NemoChonkRuntimeModel Create(string text, string mmproj, BackendType backend = BackendType.Cpu, string draft = null, int stages = 1)
    {
        var model = new NemoChonkRuntimeModel(text, backend, layerSplitDegree: stages, draftModelPath: draft) { GraphLoweringEnabled = true };
        if (mmproj != null) model.LoadVisionEncoder(mmproj);
        return model;
    }

    /// <summary>A PNG of noise, <paramref name="across"/> x <paramref name="down"/> merged tokens large, which the preprocessing does not resize.</summary>
    private static byte[] Noise(int across, int down, int seed)
    {
        var random = new Random(seed);
        return PixtralVisionTowerTests.MinimalPng(across * Unit, down * Unit, (_, _) => (random.Next(256), random.Next(256), random.Next(256), 255));
    }

    private string Picture(int across, int down, int seed)
    {
        string path = Path.Combine(_dir, $"{across}x{down}-{seed}.png");
        if (!File.Exists(path)) File.WriteAllBytes(path, Noise(across, down, seed));
        return path;
    }

    /// <summary>A picture's rows by the tower's reference, in double precision.</summary>
    private static double[][] ReferenceRows(string mmproj, byte[] picture)
    {
        var (pixels, width, height) = new PixtralImageProcessor(4, 2, 96, PixtralVisionSynthetic.Mean, PixtralVisionSynthetic.Std).ProcessImage(picture);
        return PixtralVisionSynthetic.Reference(mmproj, pixels, width, height).Chunk(Hidden).Select(r => Array.ConvertAll(r, v => (double)v)).ToArray();
    }

    private static ChatMessage User(string text, params string[] images)
        => new() { Role = "user", Content = text, ImagePaths = images.Length > 0 ? images.ToList() : null };

    private static List<int> Rendered(ModelBase model, params ChatMessage[] history)
        => model.Tokenizer.Encode(ChatTemplate.RenderMistral5(history.ToList()), addSpecial: true);

    private static (List<int> Tokens, IReadOnlyList<PromptMediaSpan> Spans) Expand(ModelBase model, List<int> prompt, params ChatMessage[] history)
    {
        const string id = "expand";
        try
        {
            List<int> tokens = model.MultimodalInjector.ProcessPromptTokens(history.ToList(), prompt, id);
            return (tokens, model.MultimodalInjector.GetPreparedMediaSpans(id));
        }
        finally { model.MultimodalInjector.ClearPreparedPromptState(id); }
    }

    /// <summary>The text of an image's tokens.</summary>
    private static string Laid(int across, int down)
        => string.Join("[IMG_BREAK]", Enumerable.Repeat(string.Concat(Enumerable.Repeat("[IMG]", across)), down)) + "[IMG_END]";

    // ---------------------------------------------------------------- the prompt

    [Theory]
    [InlineData(1, 1)]
    [InlineData(4, 1)]
    [InlineData(1, 3)]
    [InlineData(5, 4)]
    [InlineData(12, 12)]
    public void AnImageIsRowsOfTokensWithBreaksBetweenThemAndAnEnd(int across, int down)
    {
        using NemoChonkRuntimeModel model = Create(Text(), Mmproj());
        ChatMessage message = User("What is it?", Picture(across, down, 1));
        List<int> prompt = Rendered(model, message);
        int at = Assert.Single(Enumerable.Range(0, prompt.Count), i => prompt[i] == Image);
        (List<int> expanded, IReadOnlyList<PromptMediaSpan> spans) = Expand(model, prompt, message);
        IEnumerable<int> laid = Enumerable.Range(0, down).SelectMany(y => Enumerable.Repeat(Image, across).Append(y + 1 < down ? Break : End));
        Assert.Equal(prompt.Take(at).Concat(laid).Concat(prompt.Skip(at + 1)), expanded);
        PromptMediaSpan span = Assert.Single(spans);
        Assert.Equal((at, at + across * down + down), (span.Start, span.End));
    }

    /// <summary>Images of several turns and of tool results, the results in the order of their calls, and texts that spell the token out: each image
    /// takes the place the template gave it, and what is text stays.</summary>
    [Fact]
    public void ImagesTakeTheirPlacesInTurnsAndToolResults()
    {
        using NemoChonkRuntimeModel model = Create(Text(), Mmproj());
        ChatMessage[] history =
        {
            User("Compare.", Picture(1, 1, 1), Picture(2, 1, 1)),
            new()
            {
                Role = "assistant", Content = "I look.",
                ToolCalls = new() { new() { Name = "one", Id = "1", Arguments = new() }, new() { Name = "two", Id = "2", Arguments = new() } },
            },
            new() { Role = "tool", ToolCallId = "2", Content = "an [IMG] quoted", ImagePaths = new() { Picture(3, 2, 1) } },
            new() { Role = "tool", ToolCallId = "1", Content = "ok", ImagePaths = new() { Picture(1, 4, 1) } },
            new() { Role = "assistant", Content = "I saw [IMG]." },
            User("Is [IMG] here?", Picture(5, 1, 1)),
        };
        string quoted = $"[{BpeTokenizer.QuotedMark}IMG]";
        (List<int> expanded, IReadOnlyList<PromptMediaSpan> spans) = Expand(model, Rendered(model, history), history);
        string expected = ChatTemplate.RenderMistral5(new() { User("x") }).Split("[INST]")[0]
            + $"[INST]{Laid(1, 1)}{Laid(2, 1)}Compare.[/INST]I look.[TOOL_CALLS]one[ARGS]{{}}[TOOL_CALLS]two[ARGS]{{}}</s>"
            + $"[TOOL_RESULTS]{Laid(1, 4)}ok[/TOOL_RESULTS][TOOL_RESULTS]{Laid(3, 2)}an {quoted} quoted[/TOOL_RESULTS]I saw {quoted}.</s>"
            + $"[INST]{Laid(5, 1)}Is {quoted} here?[/INST]";
        Assert.Equal(model.Tokenizer.Encode(expected, addSpecial: true), expanded);
        Assert.Equal(new[] { 2, 3, 8, 8, 6 }, spans.Select(s => s.End - s.Start));
        string[] pictures = { Picture(1, 1, 1), Picture(2, 1, 1), Picture(1, 4, 1), Picture(3, 2, 1), Picture(5, 1, 1) };
        for (int i = 0; i < pictures.Length; i++)
        {
            ChatMessage alone = User("x", pictures[i]);
            Assert.Equal(Assert.Single(Expand(model, Rendered(model, alone), alone).Spans).ContentId, spans[i].ContentId);
        }

        // A reply that goes back as its own tokens may hold the token: it is no picture's place.
        List<int> prompt = Rendered(model, User("a"), new ChatMessage { Role = "assistant", Content = "b" }, User("c", Picture(2, 2, 1)));
        prompt.Insert(prompt.IndexOf(CloseTurn) + 1, Image);
        PromptMediaSpan span = Assert.Single(Expand(model, prompt, User("c", Picture(2, 2, 1))).Spans);
        Assert.Equal((prompt.LastIndexOf(Image), 6), (span.Start, span.End - span.Start));

        // Without an image nothing changes, whatever the texts say.
        ChatMessage spelled = User("an [IMG] quoted");
        prompt = Rendered(model, spelled);
        Assert.DoesNotContain(Image, prompt);
        Assert.Same(prompt, Expand(model, prompt, spelled).Tokens);

        // OpenAI's name of the instructions' role, beside a picture.
        ChatMessage[] instructed = { new() { Role = "developer", Content = "Be brief." }, User("What is it?", Picture(2, 1, 1)) };
        prompt = model.Tokenizer.Encode(ChatTemplate.RenderFromGgufTemplate(null, instructed.ToList(), true, "nemochonk"), addSpecial: true);
        Assert.Single(Expand(model, prompt, instructed).Spans);
    }

    [Fact]
    public void WhatCannotBeLaidOutIsRefused()
    {
        ChatMessage message = User("x", Picture(1, 1, 1));
        using (NemoChonkRuntimeModel blind = Create(Text(), null))
        {
            Assert.False(((IVisionCapableModel)blind).IsVisionEncoderLoaded);
            Assert.Contains("--mmproj", Assert.Throws<InvalidOperationException>(() => Expand(blind, Rendered(blind, message), message)).Message);
        }
        using (NemoChonkRuntimeModel model = Create(Text(), Mmproj()))
            Assert.Contains("0 [IMG] tokens for 1 images",
                Assert.Throws<InvalidOperationException>(() => Expand(model, Rendered(model, User("x")), message)).Message);
        string plain = new NemoChonkSyntheticModelBuilder { Vocab = Vocab }.Write(Path.Combine(_dir, "plain.gguf"));
        using (NemoChonkRuntimeModel model = Create(plain, Mmproj()))
            Assert.Contains("no [IMG] token", Assert.Throws<NotSupportedException>(() => Expand(model, new List<int> { 40, 41 }, message)).Message);
    }

    /// <summary>A projector of another width or kind is refused with what it is, and the tower that was loaded stays.</summary>
    [Fact]
    public void AnotherModelsProjectorIsRefused()
    {
        using NemoChonkRuntimeModel model = Create(Text(), Mmproj());
        PixtralVisionTower tower = model.VisionTower;
        string narrow = Mmproj(PixtralVisionSynthetic.Small with { Projection = 32 }, "narrow");
        Assert.Contains("rows of 32", Assert.Throws<NotSupportedException>(() => model.LoadVisionEncoder(narrow)).Message);
        string other = Mmproj(PixtralVisionSynthetic.Small with
        {
            Projection = Hidden,
            Metadata = kv =>
            {
                kv.RemoveAll(k => k.Key == "clip.projector_type");
                kv.Add(new SyntheticGguf.Str { Key = "clip.projector_type", V = "gemma3" });
            },
        }, "other");
        Assert.Contains("gemma3", Assert.Throws<NotSupportedException>(() => model.LoadVisionEncoder(other)).Message);
        Assert.Same(tower, model.VisionTower);
        Assert.True(((IVisionCapableModel)model).IsVisionEncoderLoaded);
        ChatMessage message = User("x", Picture(2, 1, 1));
        Assert.Single(Expand(model, Rendered(model, message), message).Spans);
    }

    // ---------------------------------------------------------------- the forwards

    /// <summary>A prompt with one picture, over which every choice of the reference (experts, and cells past the indexer's top k) is decided by a
    /// margin, so that a backend can be held to it whatever its rounding, and tokens to decode after it.</summary>
    private sealed record ImagePrompt(string Picture, List<int> Prompt, int[] Decode, double[][] Logits)
    {
        public ChatMessage Message => User("x", Picture);
    }

    /// <summary>Each position's input row to the text model, null for a token's own embedding.</summary>
    private static double[][] InputRows(string mmproj, ImagePrompt p, List<int> expanded)
    {
        double[][] picture = ReferenceRows(mmproj, File.ReadAllBytes(p.Picture));
        var rows = new double[expanded.Count][];
        int at = p.Prompt.IndexOf(Image);
        picture.CopyTo(rows, at);
        return rows;
    }

    private ImagePrompt Decided(string text, string mmproj, int before, int across, int down, int after, int decode, double margin = 0.01)
    {
        var reference = NemoChonkReference.Load(text);
        var state = new NemoChonkReference.State();
        var logits = new List<double[]>();
        int candidate = 20;
        bool Take(Func<NemoChonkReference.State, double[]> step)
        {
            NemoChonkReference.State next = state.Clone();
            reference.Margin = double.PositiveInfinity;
            double[] row = step(next);
            if (reference.Margin < margin) return false;
            state = next;
            logits.Add(row);
            return true;
        }
        int Token()
        {
            for (int i = 0; i < Vocab; i++)
            {
                candidate = 20 + (candidate - 20 + 7) % (Vocab - 20);
                if (Take(s => reference.Step(s, candidate).Logits)) return candidate;
            }
            throw new InvalidOperationException($"no token keeps every choice {margin} apart at position {logits.Count}");
        }
        List<int> prompt = Enumerable.Range(0, before).Select(_ => Token()).ToList();
        prompt.Add(Image);
        string picture = null;
        for (int seed = 1; picture == null; seed++)
        {
            Assert.True(seed < 20_000, "no picture keeps every choice apart");
            NemoChonkReference.State start = state;
            byte[] png = Noise(across, down, seed);
            if (ReferenceRows(mmproj, png).All(r => Take(s => reference.StepRow(s, r).Logits)) && Take(s => reference.Step(s, End).Logits))
                picture = Picture(across, down, seed);
            else
            {
                state = start;
                logits.RemoveRange(before, logits.Count - before);
            }
        }
        prompt.AddRange(Enumerable.Range(0, after).Select(_ => Token()).ToArray());
        return new ImagePrompt(picture, prompt, Enumerable.Range(0, decode).Select(_ => Token()).ToArray(), logits.ToArray());
    }

    private static double RelL2(float[] actual, double[] expected)
    {
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            num += d * d;
            den += expected[i] * expected[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>A prompt with a picture, whole and in chunks that cut the picture, then decode steps, against the two references: no code of the
    /// runtime's stands between the picture's pixels and the expected logits. The picture alone passes the indexer's top k (8).</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void APromptWithAnImageMatchesTheReferences(string executor) => MatchesTheReferences(Backend(executor));

    [MlxFact]
    public void APromptWithAnImageMatchesTheReferencesOnMlx() => MatchesTheReferences(BackendType.Mlx);

    private void MatchesTheReferences(BackendType backend)
    {
        string text = Text(), mmproj = Mmproj();
        ImagePrompt p = Decided(text, mmproj, before: 3, across: 3, down: 2, after: 4, decode: 5);
        using NemoChonkRuntimeModel model = Create(text, mmproj, backend);
        const string id = "image";
        int[] tokens = model.MultimodalInjector.ProcessPromptTokens(new() { p.Message }, new List<int>(p.Prompt), id).ToArray();
        Assert.Equal(3 + 8 + 4, tokens.Length);
        foreach (int[] cuts in new[] { new[] { tokens.Length }, new[] { 6, tokens.Length }, new[] { 1, 4, 5, 9, tokens.Length } })
        {
            model.ResetKVCache();
            var actual = new List<(int Position, float[] Logits)>();
            int start = 0;
            foreach (int cut in cuts)
            {
                model.MultimodalInjector.QueuePromptEmbeddingsForSlice(start, cut - start, id);
                actual.Add((cut - 1, (float[])model.ForwardPrompt(tokens[start..cut], morePromptFollows: cut < tokens.Length).Clone()));
                start = cut;
            }
            for (int t = 0; t < p.Decode.Length; t++) actual.Add((tokens.Length + t, (float[])model.Forward(new[] { p.Decode[t] }).Clone()));
            double[] rel = actual.Select(a => RelL2(a.Logits, p.Logits[a.Position])).ToArray();
            _output.WriteLine($"{backend}, chunks to {string.Join(" ", cuts)}: relL2 {string.Join(" ", rel.Select(r => r.ToString("E1")))}");
            for (int i = 0; i < rel.Length; i++)
                Assert.True(rel[i] <= Tolerance(backend), $"{backend}, chunks to {string.Join(" ", cuts)}, position {actual[i].Position}: relL2 {rel[i]:E2}");
        }
        Assert.True(model.GraphRuns > 0, "no graph runs");
        // With the reference's rows in the place of the tower's, the text model reads a picture as closely as it reads text.
        double[][] rows = ReferenceRows(mmproj, File.ReadAllBytes(p.Picture));
        var (pixels, width, height) = model.VisionTower.ImageProcessor.ProcessImage(p.Picture);
        using (Tensor encoded = model.VisionTower.Encode(pixels, width, height))
            _output.WriteLine($"{backend}: the tower's rows, relL2 {RelL2(encoded.GetElementsAsFloat(rows.Length * Hidden), rows.SelectMany(r => r).ToArray()):E1}");
        var exact = new Tensor(model.VisionTower.Weights.Allocator, DType.Float32, rows.Length, Hidden);
        exact.SetElementsAsFloat(rows.SelectMany(r => r).Select(v => (float)v).ToArray());
        model.ResetKVCache();
        model.SetVisionEmbeddings(exact, p.Prompt.IndexOf(Image));
        double read = RelL2(model.ForwardPrompt(tokens, morePromptFollows: false), p.Logits[tokens.Length - 1]);
        _output.WriteLine($"{backend}: the text model over the reference's rows, relL2 {read:E1}");
        Assert.True(read <= TextTolerance(backend), $"{backend}, the reference's rows: relL2 {read:E2}");
        // The picture is what the answer is about: without its rows the tokens give another one.
        model.ResetKVCache();
        double unseen = RelL2(model.ForwardPrompt(tokens, morePromptFollows: false), p.Logits[tokens.Length - 1]);
        Assert.True(unseen > 0.1, $"the picture's rows move the logits by {unseen:E2}");
        model.MultimodalInjector.ClearPreparedPromptState(id);
    }

    /// <summary>Whole-layer stages give one device's logits bit for bit: the rows enter on the first stage. With the MTP block on the last stage, its
    /// drafts too.</summary>
    [Fact]
    public void StagesReadAnImageAsOneDevice()
    {
        string text = Text(mtp: true), mmproj = Mmproj();
        float[][] one = Drafted(1), two = Drafted(2);
        for (int i = 0; i < one.Length; i++) Assert.Equal(one[i], two[i]);

        float[][] Drafted(int stages)
        {
            using NemoChonkRuntimeModel model = Create(text, mmproj, stages: stages);
            ChatMessage message = User("What?", Picture(3, 3, 5));
            (float[] logits, float[] draft) = FollowedDraft(model, message, Rendered(model, message), cut: 30, token: 65);
            return new[] { logits, draft };
        }
    }

    // ---------------------------------------------------------------- the drafters

    /// <summary>A prompt in two chunks whose rows the trunk hands the MTP block as they run, and the block's first draft after it: the prompt's
    /// last logits, and the draft's for <paramref name="token"/>.</summary>
    private static (float[] Logits, float[] Draft) FollowedDraft(NemoChonkRuntimeModel model, ChatMessage message, List<int> prompt, int cut, int token)
    {
        const string id = "followed";
        int[] tokens = model.MultimodalInjector.ProcessPromptTokens(new() { message }, prompt, id).ToArray();
        var speculative = (ISpeculativeModel)model;
        Assert.True(speculative.DraftSelfCatchUp);
        float[] logits = null;
        foreach ((int start, int end) in new[] { (0, cut), (cut, tokens.Length) })
        {
            speculative.FollowPlainPrompt(null, tokens.Length);
            model.MultimodalInjector.QueuePromptEmbeddingsForSlice(start, end - start, id);
            logits = (float[])model.ForwardPrompt(tokens[start..end], morePromptFollows: end < tokens.Length).Clone();
        }
        model.MultimodalInjector.ClearPreparedPromptState(id);
        var carry = new float[speculative.SpecFeatureSize];
        Assert.True(speculative.TryTakeHeldCarry(tokens.Length, carry), "the block holds no row after the prompt");
        speculative.DraftCatchUp(tokens, null, 0);
        var draft = new float[model.Config.VocabSize];
        speculative.DraftStep(token, carry, tokens.Length, draft, new float[carry.Length]);
        return (logits, draft);
    }

    /// <summary>The MTP block reads an image's rows where the trunk does (Mistral's own model hands it the merged embeddings): its first draft after
    /// a prompt with a picture is the reference's, and not the one that the picture's tokens' own embeddings give.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void TheMtpBlockReadsTheImage(string executor) => MtpReadsTheImage(Backend(executor));

    [MlxFact]
    public void TheMtpBlockReadsTheImageOnMlx() => MtpReadsTheImage(BackendType.Mlx);

    private void MtpReadsTheImage(BackendType backend)
    {
        string text = Text(mtp: true), mmproj = Mmproj();
        ImagePrompt p = Decided(text, mmproj, before: 3, across: 3, down: 2, after: 4, decode: 1);
        float[] logits, draft;
        List<int> expanded;
        using (NemoChonkRuntimeModel model = Create(text, mmproj, backend))
        {
            expanded = Expand(model, new List<int>(p.Prompt), p.Message).Tokens;
            (logits, draft) = FollowedDraft(model, p.Message, new List<int>(p.Prompt), cut: 6, token: p.Decode[0]);
        }
        Assert.True(RelL2(logits, p.Logits[expanded.Count - 1]) <= Tolerance(backend), $"the prompt: relL2 {RelL2(logits, p.Logits[expanded.Count - 1]):E2}");

        var reference = NemoChonkReference.Load(text);
        double[] Draft(double[][] seen)
        {
            double[][] rows = InputRows(mmproj, p, expanded);
            NemoChonkReference.State trunk = new(), block = new();
            double[] before = new double[Hidden];
            for (int i = 0; i < expanded.Count; i++)
            {
                if (seen[i] != null) reference.DraftStepRow(block, seen[i], before);
                else reference.DraftStep(block, expanded[i], before);
                before = (rows[i] != null ? reference.StepRow(trunk, rows[i]) : reference.Step(trunk, expanded[i])).Hidden;
            }
            return reference.DraftStep(block, p.Decode[0], before).Logits;
        }
        double image = RelL2(draft, Draft(InputRows(mmproj, p, expanded))), tokens = RelL2(draft, Draft(new double[expanded.Count][]));
        _output.WriteLine($"{backend}: relL2 {image:E2} from the reference reading the image, {tokens:E2} from the one reading its tokens");
        Assert.True(image <= Tolerance(backend) && tokens > 10 * image, $"relL2 {image:E2} from the draft over the image, {tokens:E2} from the one over its tokens");
    }

    /// <summary>The rows a DFlash drafter reads of an image are the reference's readouts over it.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void TheBlockDraftersFeaturesReadTheImage(string executor)
    {
        BackendType backend = Backend(executor);
        string text = Text(), mmproj = Mmproj();
        ImagePrompt p = Decided(text, mmproj, before: 3, across: 3, down: 2, after: 4, decode: 0);
        using NemoChonkRuntimeModel model = Create(text, mmproj, backend, DFlash());
        const string id = "features";
        List<int> expanded = model.MultimodalInjector.ProcessPromptTokens(new() { p.Message }, new List<int>(p.Prompt), id);
        model.MultimodalInjector.QueuePromptEmbeddings(0, id);
        int[] taps = model.DFlashSettings.TargetLayerIds;
        var features = new float[expanded.Count * taps.Length * Hidden];
        ((ISpeculativeModel)model).SpecForward(expanded.ToArray(), features, new float[Vocab], allLogitsRows: false);
        model.MultimodalInjector.ClearPreparedPromptState(id);
        var reference = NemoChonkReference.Load(text);
        var state = new NemoChonkReference.State();
        double[][] rows = InputRows(mmproj, p, expanded);
        double worst = 0;
        for (int i = 0; i < expanded.Count; i++)
        {
            if (rows[i] != null) reference.StepRow(state, rows[i]);
            else reference.Step(state, expanded[i]);
            for (int t = 0; t < taps.Length; t++)
                worst = Math.Max(worst, RelL2(features.AsSpan((i * taps.Length + t) * Hidden, Hidden).ToArray(), reference.Readouts[taps[t]]));
        }
        _output.WriteLine($"{backend}: worst readout relL2 {worst:E1}");
        Assert.True(worst <= Tolerance(backend), $"relL2 {worst:E2}");
    }

    private string DFlash()
        => Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, hidden: Hidden, layers: 2, slidingWindow: 16, dflash2: true,
            causal: true, targetLayers: new[] { 3, 7, 14 }, vocab: Vocab, edit: (kv, _) =>
            {
                kv.RemoveAll(k => k.Key is "dflash.logit_scale" or "dflash.final_logit_softcapping");
                kv.Add(new SyntheticGguf.U32 { Key = "dflash.target_layer_count", V = 14 });
                kv.Add(new SyntheticGguf.Str { Key = "dflash.target_feature_tap", V = "attn_input" });
            });

    // ---------------------------------------------------------------- the engine

    private sealed record Reply(int[] Tokens, int Reused, SequenceState Sequence, IReadOnlyList<PromptMediaSpan> Spans);

    /// <summary>Requests prepared as the server prepares them, all submitted before the engine's first step.</summary>
    private static async Task<Reply[]> Serve(InferenceEngine engine, NemoChonkRuntimeModel model, int maxNew,
        params (List<int> Prompt, ChatMessage Message)[] requests)
    {
        var gate = new ComputeGate();
        gate.Close();
        engine.ComputeGate = gate;
        var replies = new List<Task<Reply>>();
        for (int i = 0; i < requests.Length; i++)
        {
            string id = Guid.NewGuid().ToString("N");
            List<int> tokens;
            IReadOnlyList<PromptMediaSpan> spans;
            GpuLockWaiters.EnterBetweenSteps(model.GpuComputeLock);
            try
            {
                tokens = model.MultimodalInjector.ProcessPromptTokens(new() { requests[i].Message }, new List<int>(requests[i].Prompt), id);
                spans = model.MultimodalInjector.GetPreparedMediaSpans(id);
            }
            finally { System.Threading.Monitor.Exit(model.GpuComputeLock); }
            var sequence = new SequenceState(id, tokens, maxNew, 16, SamplingConfig.Greedy, mediaSpans: spans, cacheScope: "nemochonk-vision");
            replies.Add(Finish(engine.SubmitRequest(sequence), sequence, spans));
        }
        gate.Open();
        return await Task.WhenAll(replies).WaitAsync(TimeSpan.FromMinutes(3));

        async Task<Reply> Finish(InferenceRequestHandle handle, SequenceState sequence, IReadOnlyList<PromptMediaSpan> spans)
        {
            var produced = new List<int>();
            await foreach (int t in handle.Tokens.ReadAllAsync()) produced.Add(t);
            InferenceCompletion completion = await handle.Completion;
            model.MultimodalInjector.ClearPreparedPromptState(sequence.RequestId);
            return new Reply(produced.ToArray(), completion.PrefixCacheReusedTokens, sequence, spans);
        }
    }

    private static InferenceEngine Engine(NemoChonkRuntimeModel model, bool cache = false, SpeculationOptions speculation = null) => new(model, new SchedulerConfig
    {
        MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 128, BlockSize = 16, EnablePrefixCaching = cache,
        Speculation = speculation is null ? new SpeculationOptions { Enabled = false } : speculation with { GovernorDisabledForTests = true },
    }, NullLogger.Instance);

    /// <summary>A GPU backend rounds the rows of a batch or of a verify window apart from a lone row's: a reply may part from the lone one where the lone
    /// forwards have the two tokens within 2e-2 of each other, relative to the chosen one's logit.</summary>
    private void AssertSameUpToATie(string text, string mmproj, BackendType backend, (List<int> Prompt, ChatMessage Message) request, int[] alone, int[] reply)
    {
        int same = alone.Zip(reply).TakeWhile(p => p.First == p.Second).Count();
        if (same == alone.Length && same == reply.Length) return;
        const string id = "tie";
        int chosen = same < alone.Length ? alone[same] : Eos, other = same < reply.Length ? reply[same] : Eos;
        using NemoChonkRuntimeModel model = Create(text, mmproj, backend);
        List<int> tokens = model.MultimodalInjector.ProcessPromptTokens(new() { request.Message }, new List<int>(request.Prompt), id);
        model.MultimodalInjector.QueuePromptEmbeddings(0, id);
        float[] logits = model.ForwardPrompt(tokens.ToArray(), morePromptFollows: false);
        foreach (int token in alone[..same]) logits = model.Forward(new[] { token });
        model.MultimodalInjector.ClearPreparedPromptState(id);
        double margin = (logits[chosen] - logits[other]) / Math.Max(Math.Abs(logits[chosen]), 1e-6);
        _output.WriteLine($"{backend}: token {same} is {other}, alone {chosen}: relative margin {margin:E1}");
        Assert.True(Math.Abs(margin) <= 2e-2, $"token {same} is {other}, alone {chosen}, their relative margin {margin:E2}");
    }

    /// <summary>Requests with a picture and without, served together: each gets the reply it gets alone, plainly and with every kind of drafter, and the
    /// drafters draft for the picture's request too.</summary>
    [Theory]
    [InlineData("managed", "")]
    [InlineData("managed", SpeculatorRegistry.NGram)]
    [InlineData("managed", SpeculatorRegistry.DraftHead)]
    [InlineData("managed", SpeculatorRegistry.Block)]
    [InlineData("ggml", "")]
    [InlineData("ggml", SpeculatorRegistry.DraftHead)]
    [InlineData("ggml", SpeculatorRegistry.Block)]
    public async Task TheEngineAnswersImagesBesideOtherRequests(string executor, string speculator)
    {
        BackendType backend = Backend(executor);
        string text = Text(mtp: speculator == SpeculatorRegistry.DraftHead, streams: backend), mmproj = Mmproj();
        string draft = speculator == SpeculatorRegistry.Block ? DFlash() : null;
        const int reply = 16;
        int[] words = Enumerable.Range(0, 22).Select(i => 40 + i * 13 % 80).ToArray();
        (List<int>, ChatMessage)[] requests =
        {
            ([.. words[..5], Image, .. words[5..12]], User("x", Picture(4, 3, 7))),
            (words.ToList(), User("x")),
            ([Image, .. words[..9]], User("x", Picture(2, 5, 8))),
        };
        var alone = new List<int[]>();
        using (NemoChonkRuntimeModel model = Create(text, mmproj, backend, draft))
            foreach (var request in requests)
            {
                using InferenceEngine engine = Engine(model);
                alone.Add((await Serve(engine, model, reply, request))[0].Tokens);
            }
        SpeculationOptions options = speculator.Length == 0 ? null
            : new() { Enabled = true, SpeculatorName = speculator, MaxDraftTokens = 3, MinDraftProb = 0 };
        foreach (int together in options == null ? new[] { 3 } : new[] { 1, 3 })
        {
            using NemoChonkRuntimeModel model = Create(text, mmproj, backend, draft);
            using InferenceEngine engine = Engine(model, speculation: options);
            Reply[] replies = await Serve(engine, model, reply, requests[..together]);
            for (int r = 0; r < together; r++)
            {
                _output.WriteLine($"{executor} {(options == null ? "plain" : speculator)} x{together}, request {r}: [{string.Join(",", replies[r].Tokens)}], drafted "
                    + $"{replies[r].Sequence.SpecStats?.TokensDrafted ?? 0}, kept {replies[r].Sequence.SpecStats?.TokensAccepted ?? 0}");
                if (backend is BackendType.Cpu or BackendType.GgmlCpu) Assert.Equal(alone[r], replies[r].Tokens);
                else AssertSameUpToATie(text, mmproj, backend, requests[r], alone[r], replies[r].Tokens);
                if (options != null && speculator != SpeculatorRegistry.NGram)
                    Assert.True(replies[r].Sequence.SpecStats?.TokensDrafted > 0, $"request {r} drafted nothing");
            }
        }
    }

    /// <summary>The prefix cache keeps pictures apart: a follow-up goes on from the cached turn about the same picture, and a prompt of the same
    /// tokens with another picture takes nothing from the picture on. Both answer as an engine without the cache.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public async Task TheCacheReusesAnImageAndNotAnotherOnes(string executor)
    {
        BackendType backend = Backend(executor);
        string text = Text(streams: backend), mmproj = Mmproj();
        int[] words = Enumerable.Range(0, 60).Select(i => 40 + i * 17 % 80).ToArray();
        List<int> first = [.. words[..20], Image, .. words[20..30]];
        ChatMessage one = User("x", Picture(4, 4, 11)), other = User("x", Picture(4, 4, 12));
        using NemoChonkRuntimeModel model = Create(text, mmproj, backend);
        Reply turn, followUp, another;
        List<int> next;
        using (InferenceEngine engine = Engine(model, cache: true))
        {
            turn = (await Serve(engine, model, 8, (first, one)))[0];
            next = [.. first, .. turn.Tokens, .. words[30..45]];
            followUp = (await Serve(engine, model, 8, (next, one)))[0];
            another = (await Serve(engine, model, 8, (first, other)))[0];
        }
        PromptMediaSpan span = Assert.Single(turn.Spans);
        _output.WriteLine($"{executor}: image at [{span.Start}, {span.End}); the follow-up reused {followUp.Reused}, another image's prompt {another.Reused}");
        Assert.True(followUp.Reused >= span.End, $"the follow-up reused {followUp.Reused} tokens; the image ends at {span.End}");
        Assert.True(another.Reused <= span.Start, $"another image's prompt reused {another.Reused} tokens, past the image's start at {span.Start}");
        int[] coldFollowUp, coldAnother;
        using (InferenceEngine cold = Engine(model))
        {
            coldFollowUp = (await Serve(cold, model, 8, (next, one)))[0].Tokens;
            coldAnother = (await Serve(cold, model, 8, (first, other)))[0].Tokens;
        }
        if (backend is BackendType.Cpu or BackendType.GgmlCpu)
        {
            Assert.Equal(coldFollowUp, followUp.Tokens);
            Assert.Equal(coldAnother, another.Tokens);
            return;
        }
        // The rest of a cached prompt runs in steps of other widths than the whole one.
        AssertSameUpToATie(text, mmproj, backend, (next, one), coldFollowUp, followUp.Tokens);
        AssertSameUpToATie(text, mmproj, backend, (first, other), coldAnother, another.Tokens);
    }

    /// <summary>An agent whose tool answers with a picture, round after round, as the server runs it: each round finds the prompt of the one before
    /// in the cache, its pictures included, and replies as without a cache. Past what the window shows, several of the oldest pictures leave the
    /// prompt together; the rounds after that find theirs again.</summary>
    [Fact]
    public async Task TheRoundsOfAnAgentFindThePicturesOfItsToolInTheCache()
    {
        const int window = 32_768, rounds = 9;
        string text = Text(window: window), mmproj = Mmproj();
        using var pictures = new ToolPictures(NullLogger.Instance);
        var cached = await Rounds(cache: true);
        var cold = await Rounds(cache: false);
        for (int round = 0; round < rounds; round++)
        {
            _output.WriteLine($"round {round}: {cached[round].Prompt} tokens, {cached[round].Reused} from the cache");
            Assert.Equal((cold[round].Prompt, 0), (cached[round].Prompt, cold[round].Reused));
            Assert.Equal(cold[round].Reply, cached[round].Reply);
        }
        int most = ToolPictures.MostIn(window);
        Assert.InRange(most, 4, rounds - 3);
        for (int round = 1; round < rounds; round++)
        {
            if (round == most + 1) Assert.InRange(cached[round].Reused, 0, cached[1].Prompt);
            else Assert.InRange(cached[round].Reused, cached[round - 1].Prompt, cached[round].Prompt - 1);
        }

        async Task<List<(int[] Reply, int Prompt, int Reused)>> Rounds(bool cache)
        {
            NemoChonkRuntimeModel model = null;
            using var service = new ModelService(NullLogger<ModelService>.Instance, (_, _, _, _) => model = Create(text, mmproj));
            service.LoadModel(text, null, "cpu");
            service.EngineHost.SchedulerConfigOverride = new SchedulerConfig
            {
                MaxNumBatchedTokens = 256, MaxNumRunningSequences = 1, MaxPrefillChunkSize = 64, NumBlocks = window / 16, BlockSize = 16,
                EnablePrefixCaching = cache, Speculation = new SpeculationOptions { Enabled = false },
            };
            using var session = new ChatSession("agent");
            var history = new List<ChatMessage> { User("Look around.") };
            var replies = new List<(int[], int, int)>();
            for (int round = 0; round < rounds; round++)
            {
                ChatStreamUpdate end = default;
                await foreach (ChatStreamUpdate update in service.ChatStreamWithMetricsAsync(session, history, 6, default, SamplingConfig.Greedy))
                    if (update.Done) end = update;
                replies.Add((end.RawOutputTokens.ToArray(), end.PromptTokens, end.KvCacheReusedTokens));
                history.Add(new ChatMessage
                {
                    Role = "assistant", ToolCalls = new() { new() { Name = "look", Id = "1", Arguments = new() } }, RawOutputTokens = end.RawOutputTokens.ToList(),
                    RawPromptTrailingWhitespace = end.RawPromptTrailingWhitespace, RawGenerationSuffix = end.RawGenerationSuffix,
                });
                string picture = pictures.Keep(Noise(4 + round % 3, 4, seed: 20 + round), model, window);
                history.Add(new ChatMessage { Role = "tool", ToolCallId = "1", Content = "seen", ImagePaths = new() { picture } });
            }
            return replies;
        }
    }
}
