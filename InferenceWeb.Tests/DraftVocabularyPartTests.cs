// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

/// <summary>
/// A DFlash block drafted from a part of the vocabulary (StandardDecoderModel.DraftVocabulary.cs): which part a request's text
/// chooses, that the part's rows stand for the tokens they should, and that the runtime hands each request's own text to the
/// drafter it bound.
///
/// The reference is the same drafter over the whole vocabulary. The target's head holds zeros for every token outside the
/// narrowest part, so those tokens score 0, below the 16 or fewer candidates each slot keeps, and the two drafters must choose
/// the same ones: a row mapped to a wrong token, or a codebook row read for the wrong candidate, gives other drafts.
/// </summary>
public sealed class DraftVocabularyPartTests : IDisposable
{
    private const int Vocab = Qwen35DenseSyntheticModelBuilder.Vocab;
    private static readonly DraftVocabularyPart Narrow = new(100, 230), Wide = new(180, 230);

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-draft-part-" + Guid.NewGuid().ToString("N"));
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public DraftVocabularyPartTests(Xunit.Abstractions.ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
    }

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [Fact]
    public void APartIsItsLeadingRowsAndTheOnesFromItsTail()
    {
        Assert.Equal(126, Narrow.Rows(Vocab));
        int row = 0;
        for (int token = 0; token < Vocab; token++)
        {
            bool held = token < 100 || token >= 230;
            Assert.Equal(held, Narrow.Holds(token));
            if (held) Assert.Equal(token, Narrow.TokenAt(row++));
        }
        Assert.Equal(Narrow.Rows(Vocab), row);
        Assert.False(Narrow.Holds(-1));
        Assert.True(Narrow.Holds([0, 99, 230, 255]));
        Assert.False(Narrow.Holds([0, 100, 230]));
        Assert.True(Narrow.IsPartOf(Vocab));
        Assert.False(new DraftVocabularyPart(230, 230).IsPartOf(Vocab));   // nothing left out
        Assert.False(new DraftVocabularyPart(100, Vocab).IsPartOf(Vocab));   // no tail
        Assert.False(new DraftVocabularyPart(0, 230).IsPartOf(Vocab));
    }

    /// <summary>The Qwen families' parts: each leaves rows out and holds the one before, as several requests' blocks take the
    /// widest of theirs by its index; every control token (from 248,044) is in both.</summary>
    [Fact]
    public void TheQwenPartsNest()
    {
        DraftVocabularyPart[] parts = Qwen35RuntimeModel.DraftVocabulariesOf248320;
        Assert.Equal([96_064, 148_608], parts.Select(p => p.Rows(248_320)));
        foreach (DraftVocabularyPart part in parts)
        {
            Assert.True(part.IsPartOf(248_320));
            for (int token = 248_044; token < 248_320; token++) Assert.True(part.Holds(token));
        }
        for (int token = 0; token < 248_320; token++)
            if (parts[0].Holds(token)) Assert.True(parts[1].Holds(token));
    }

    [Fact]
    public void ATextDraftsFromTheNarrowestPartThatHoldsIt()
    {
        var (target, draft) = Fixtures("dflash2");
        using var model = new Qwen35RuntimeModel(target, BackendType.Cpu, 1, null, 1, draft);
        // The family declares its parts for its own vocabulary's 248,320 ids, not for this one.
        Assert.Equal(0, model.DraftTextTokens);
        Assert.Equal(-1, model.DraftPartFor([5]));

        model.BlockDraftVocabulariesForTests = [Narrow, Wide];
        Assert.Equal(64, model.DraftTextTokens);
        Assert.Equal(0, model.DraftPartFor([5, 99, 230, 255]));
        Assert.Equal(1, model.DraftPartFor([5, 100, 255]));
        Assert.Equal(1, model.DraftPartFor([179]));
        Assert.Equal(-1, model.DraftPartFor([5, 180, 7]));
        // Fewer tokens than the selector keeps candidates of, or none left out: no part at all.
        model.BlockDraftVocabulariesForTests = [new(1, Vocab - 1)];
        Assert.Equal(0, model.DraftTextTokens);
        model.BlockDraftVocabulariesForTests = [Narrow, new(230, 230)];
        Assert.Equal(0, model.DraftTextTokens);
    }

    [Theory]
    [InlineData("dflash")]
    [InlineData("dflash2")]
    [InlineData("dflash2-q8")]
    public void APartDraftsAsTheWholeVocabulary(string variant) => DraftsMatch(BackendType.Cpu, variant);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("dflash")]
    [InlineData("dflash2")]
    [InlineData("dflash2-q8")]
    public void APartDraftsAsTheWholeVocabularyOnGgmlCpu(string variant) => DraftsMatch(BackendType.GgmlCpu, variant);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("dflash")]
    [InlineData("dflash2")]
    [InlineData("dflash2-q8")]
    public void APartDraftsAsTheWholeVocabularyOnMetal(string variant) => DraftsMatch(BackendType.GgmlMetal, variant);

    [Theory]
    [InlineData("dflash")]
    [InlineData("dflash2")]
    public void LanesDraftFromTheWidestPartOfTheirs(string variant) => LanesMatch(BackendType.Cpu, variant);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("dflash2")]
    public void LanesDraftFromTheWidestPartOfTheirsOnGgmlCpu(string variant) => LanesMatch(BackendType.GgmlCpu, variant);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("dflash")]
    [InlineData("dflash2")]
    public void LanesDraftFromTheWidestPartOfTheirsOnMetal(string variant) => LanesMatch(BackendType.GgmlMetal, variant);

    /// <summary>A text for each part: 0, 1, the whole vocabulary.</summary>
    private static readonly int[][] Texts = [[7, 240, 30], [7, 150, 30], [7, 200, 30]];

    private void DraftsMatch(BackendType backend, string variant)
    {
        using Models m = Open(backend, variant);
        var rng = new Random(1224);
        int[] prompt = Enumerable.Range(0, 21).Select(i => 40 + (i * 7) % 23).ToArray();
        float[] rows = m.Features(rng, prompt.Length);
        Array.Clear(rows, 0, m.FeatureSize);   // the token before the prompt has no features
        foreach (IDraftHead head in m.Heads) head.DraftCatchUp(prompt, rows, 0);
        int position = prompt.Length, last = prompt[^1], fromPart = 0, trailing = 0;
        var drafted = new SortedSet<int>();
        float[] pending = m.Features(rng, 1);
        var mismatches = new List<string>();
        for (int cycle = 0; cycle < 6 * (m.Gamma + 1); cycle++)
        {
            int part = cycle % 7 == 6 ? 2 : cycle / 7 % 2;   // each part's kept step advances before the next one's
            m.Part.NoteDraftText(Texts[part]);
            if (part < 2) fromPart++;
            var ids = new int[2][];
            var conf = new float[2][];
            for (int h = 0; h < 2; h++)
            {
                (ids[h], conf[h]) = (new int[m.Gamma], new float[m.Gamma]);
                Assert.Equal(m.Gamma, m.Heads[h].DraftBlock(last, pending, position, ids[h], conf[h]));
            }
            m.Compare($"cycle {cycle} part {part}", ids[0], conf[0], ids[1], conf[1], m.Whole.LastDFlashTraceForTests, mismatches);
            trailing += ids[0].Count(id => id >= Narrow.TrailingFrom);
            drafted.UnionWith(ids[0]);
            int accepted = cycle % (m.Gamma + 1);
            int[] window = [last, .. ids[0][..accepted]];
            float[] catchUp = m.Features(rng, accepted + 1);
            Array.Copy(pending, catchUp, m.FeatureSize);
            foreach (IDraftHead head in m.Heads) head.DraftCatchUp(window, catchUp, position);
            pending = m.Features(rng, 1);
            last = ids[0][Math.Min(accepted, m.Gamma - 1)];
            position += accepted + 1;
        }
        _output.WriteLine($"{m.Label}: {fromPart} blocks from a part, {trailing} drafts of its tail, {drafted.Count} tokens "
            + $"({string.Join(",", drafted)}), {m.Partings} parted at a near-tie");
        Assert.True(mismatches.Count == 0, $"{m.Label}: {string.Join("; ", mismatches.Take(12))}");
        Assert.True(trailing > 0, $"{m.Label}: no draft was of the part's tail");
        Assert.Null(m.Part.GraphBlockDraftDeclineReason);
        Assert.Equal(fromPart, m.Part.DraftPartBlocks);
        Assert.Equal(0, m.Whole.DraftPartBlocks);
        if (m.Part.GraphExecutorForTests.Capabilities.Replays)
            Assert.True(m.Part.DraftAdvances > 0, $"{m.Label}: no draft step advanced");
    }

    private void LanesMatch(BackendType backend, string variant)
    {
        using Models m = Open(backend, variant);
        // Three requests' texts by step: all in the narrow part, one in the wide one, one in none.
        int[][] parts = [[0, 0, 0], [0, 1, 0], [2, 0, 1]];
        const int lanes = 3;
        var rng = new Random(1225);
        string[] requests = Enumerable.Range(0, lanes).Select(r => $"lane{r}").ToArray();
        var position = new int[lanes];
        var last = new int[lanes];
        var pending = new float[lanes][];
        for (int r = 0; r < lanes; r++)
        {
            int[] prompt = Enumerable.Range(0, 14 + 5 * r).Select(i => 40 + (i * 7 + r) % 23).ToArray();
            float[] rows = m.Features(rng, prompt.Length);
            Array.Clear(rows, 0, m.FeatureSize);
            foreach (StandardDecoderModel model in m.Both)
            {
                model.BindDraftState(requests[r]);
                ((IDraftHead)model).DraftCatchUp(prompt, rows, 0);
            }
            (position[r], last[r], pending[r]) = (prompt.Length, prompt[^1], m.Features(rng, 1));
        }
        var mismatches = new List<string>();
        int fromPart = 0;
        const int cycles = 9;
        for (int cycle = 0; cycle < cycles; cycle++)
        {
            int[] texts = parts[cycle / 2 % parts.Length];
            if (texts.All(p => p < 2)) fromPart += lanes;
            var ids = new int[2][][];
            var conf = new float[2][][];
            for (int h = 0; h < 2; h++)
            {
                ids[h] = Enumerable.Range(0, lanes).Select(_ => new int[m.Gamma]).ToArray();
                conf[h] = Enumerable.Range(0, lanes).Select(_ => new float[m.Gamma]).ToArray();
                for (int r = 0; r < lanes; r++)
                {
                    m.Both[h].BindDraftState(requests[r]);
                    m.Both[h].NoteDraftText(Texts[texts[r]]);
                }
                Assert.True(m.Both[h].TryDraftBatch(requests, last, pending, position, ids[h], conf[h]),
                    $"{m.Label}: the lanes program declined: {m.Both[h].BatchedBlockDraftDeclineReason}");
            }
            for (int r = 0; r < lanes; r++)
            {
                m.Compare($"cycle {cycle} lane {r}", ids[0][r], conf[0][r], ids[1][r], conf[1][r], null, mismatches);
                float[] catchUp = m.Features(rng, 2);
                Array.Copy(pending[r], catchUp, m.FeatureSize);
                foreach (StandardDecoderModel model in m.Both)
                {
                    model.BindDraftState(requests[r]);
                    ((IDraftHead)model).DraftCatchUp([last[r], ids[0][r][0]], catchUp, position[r]);
                }
                (position[r], last[r], pending[r]) = (position[r] + 2, ids[0][r][1], m.Features(rng, 1));
            }
        }
        Assert.True(mismatches.Count == 0, $"{m.Label}: {string.Join("; ", mismatches.Take(12))}");
        Assert.Equal(fromPart, m.Part.DraftPartBlocks);
        Assert.Equal(0, m.Whole.DraftPartBlocks);
        Assert.Equal(cycles, m.Part.BatchedBlockDrafts);
        // A request's part goes with it: the ring's next holder starts on the whole vocabulary.
        m.Part.BindDraftState(requests[0]);
        m.Part.NoteDraftText(Texts[0]);
        Assert.Equal(0, m.Part.BoundDraftPartForTests);
        m.Part.ReleaseDraftState(requests[0]);
        m.Part.BindDraftState("later");
        Assert.Equal(-1, m.Part.BoundDraftPartForTests);
    }

    /// <summary>The engine serves requests of several lengths, one longer than the text a drafter reads: every text it notes is
    /// the last 64 tokens (or all) of one request's prompt and reply, and the streams are plain greedy's.</summary>
    [Theory]
    [InlineData("dflash2")]
    public async Task TheEngineNotesEachRequestsOwnText(string variant)
    {
        var (target, draft) = Fixtures(variant);
        int[][] prompts = new[] { 18, 90, 25 }.Select((length, r) =>
            Enumerable.Range(0, length).Select(i => 32 + (r * 13 + i * 7) % 53).ToArray()).ToArray();
        var texts = new List<int[]>();
        int blocks = 0;
        var made = new List<Qwen35RuntimeModel>();
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 3, MinDraftProb = 0 };
        await SpeculativeRuntimeChecks.AssertBatchedBlockDraftsDraftAsEachRequest(() =>
        {
            var model = new Qwen35RuntimeModel(target, BackendType.Cpu, 1, null, 1, draft)
                { BlockDraftVocabulariesForTests = [Narrow, Wide], DraftTextsForTests = texts };
            made.Add(model);
            return model;
        }, options, $"{variant} from a part", prompts: prompts);
        blocks = made.Sum(model => model.DraftPartBlocks);
        Assert.True(blocks > 0, "no block was drafted from a part");
        var seen = new int[prompts.Length];
        foreach (int[] text in texts)
        {
            Assert.InRange(text.Length, 1, 64);
            int request = Enumerable.Range(0, prompts.Length).FirstOrDefault(r => EndsAfter(prompts[r], text), -1);
            Assert.True(request >= 0, $"[{string.Join(",", text)}] is no request's text");
            seen[request]++;
        }
        Assert.All(seen, count => Assert.True(count > 0));
        Assert.Contains(texts, text => text.Length == 64);
        _output.WriteLine($"{texts.Count} texts noted ({string.Join(", ", seen)} a request), {blocks} blocks from a part");

        // The text is the end of the prompt and at least one token of the reply (the anchor).
        static bool EndsAfter(int[] prompt, int[] text)
        {
            if (text.Length < 64) return text.Length > prompt.Length && text.AsSpan(0, prompt.Length).SequenceEqual(prompt);
            for (int from = 1; from < prompt.Length; from++)
                if (prompt.Length - from < 64 && text.AsSpan(0, prompt.Length - from).SequenceEqual(prompt.AsSpan(from))) return true;
            return false;
        }
    }

    // ---------------------------------------------------------------- the two drafters

    private sealed class Models(StandardDecoderModel part, StandardDecoderModel whole, string label, bool cpu, bool selector) : IDisposable
    {
        public StandardDecoderModel Part => part;
        public StandardDecoderModel Whole => whole;
        public StandardDecoderModel[] Both { get; } = [part, whole];
        public IDraftHead[] Heads { get; } = [part, whole];
        public string Label => label;
        public int FeatureSize { get; } = ((ISpeculativeModel)part).SpecFeatureSize;
        public int Gamma { get; } = ((IDraftHead)part).DraftBlockSize;
        public int Partings { get; private set; }

        public float[] Features(Random rng, int count)
        {
            var values = new float[count * FeatureSize];
            for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
            return values;
        }

        /// <summary>The same tokens, and from a selector (whose confidence is a share of its candidates') the same confidences:
        /// a plain head's is a share of the rows scored. On a GPU, whose products round by their sizes, a block may part where
        /// the reference decided the slot at a near-tie.</summary>
        public void Compare(string at, int[] ids, float[] conf, int[] wholeIds, float[] wholeConf, ModelBase.DFlashSlotTrace[] trace,
            List<string> mismatches)
        {
            for (int e = 0; e < ids.Length; e++)
            {
                bool confident = selector ? Math.Abs(conf[e] - wholeConf[e]) <= 1e-3 : conf[e] >= wholeConf[e] - 1e-3;
                if (ids[e] == wholeIds[e] && confident) continue;
                if (!cpu && trace?[e] is { } slot && DFlashNearTies.IsNearTie(DFlashNearTies.Margins(slot))) Partings++;
                else mismatches.Add($"{at} slot {e}: {ids[e]} ({conf[e]:R}) from the part, {wholeIds[e]} ({wholeConf[e]:R}) from the whole");
                return;
            }
        }

        public void Dispose()
        {
            part.Dispose();
            whole.Dispose();
        }
    }

    private Models Open(BackendType backend, string variant)
    {
        var (target, draft) = Fixtures(variant);
        var part = new Qwen35RuntimeModel(target, backend, 1, null, 1, draft)
            { GraphBlockDraftOnMetalForTests = true, BlockDraftVocabulariesForTests = [Narrow, Wide] };
        var whole = new Qwen35RuntimeModel(target, backend, 1, null, 1, draft)
            { GraphBlockDraftOnMetalForTests = true, DFlashTraceForTests = true };
        return new Models(part, whole, $"{backend} {variant}", backend is BackendType.Cpu or BackendType.GgmlCpu, part.DFlashSettings.HasSelector);
    }

    /// <summary>A target whose head holds zeros for every token outside <see cref="Narrow"/>, and its drafter.</summary>
    private (string Target, string Draft) Fixtures(string variant)
    {
        string target = new Qwen35DenseSyntheticModelBuilder
        {
            Layers = 8,
            UntiedOutput = true,
            Transform = (name, values) =>
            {
                if (name != "output.weight") return null;
                var head = (float[])values.Clone();
                int width = head.Length / Vocab;
                for (int token = 0; token < Vocab; token++)
                    if (!Narrow.Holds(token)) Array.Clear(head, token * width, width);
                // The one-layer DFlash drafter proposes tokens 21 and 40 alone: 21's row goes to a token of the tail.
                Array.Copy(values, 21 * width, head, 240 * width, width);
                Array.Copy(values, 240 * width, head, 21 * width, width);
                return head;
            },
        }.Write(Path.Combine(_dir, "target.gguf"));
        int hidden = Qwen35DenseSyntheticModelBuilder.Hidden;
        string path = Path.Combine(_dir, variant + ".gguf");
        string draft = variant switch
        {
            "dflash" => Qwen4ExpSyntheticModelBuilder.WriteDFlash(path, blockSize: 4, hidden: hidden, slidingWindow: 16),
            "dflash2" => Qwen4ExpSyntheticModelBuilder.WriteDFlash(path, blockSize: 5, hidden: hidden, layers: 2, slidingWindow: 16, dflash2: true),
            "dflash2-q8" => Qwen4ExpSyntheticModelBuilder.WriteDFlash(path, blockSize: 5, hidden: hidden, slidingWindow: 16, dflash2: true,
                codebookType: SyntheticGguf.GgmlType.Q8_0),
            _ => throw new ArgumentOutOfRangeException(nameof(variant)),
        };
        return (target, draft);
    }
}
