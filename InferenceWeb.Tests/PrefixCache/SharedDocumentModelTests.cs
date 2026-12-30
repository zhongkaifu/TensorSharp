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
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests.PrefixCache;

/// <summary>Conversations that share their states (<see cref="IsolationMode.Shared"/>) over real decoders: a question about a document that
/// another conversation has read is answered from the state behind the document, as it is where nobody has read it.</summary>
public sealed class SharedDocumentModelTests(ITestOutputHelper output) : IDisposable
{
    private const int DocumentTokens = 2200, BehindTheDocument = 2176;

    private readonly string _dir = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "ts-shared-document-" + Guid.NewGuid().ToString("N"))).FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private StandardDecoderModel Create(string family, BackendType backend)
    {
        string path = Path.Combine(_dir, family + ".gguf");
        if (!File.Exists(path))
            _ = family switch
            {
                "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(path, indexerTopK: 8),
                "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(path),
                // Weights that leave the activations as they are: quantized ones turn the rounding of another cut of the prompt (the
                // scheduler cuts by the time its steps take) into a hundredth of a logit, another word where two are that close.
                "qwen35moe" => new Qwen35MoeSyntheticModelBuilder { Layers = 8, UniformWeightType = SyntheticGguf.GgmlType.BF16 }.Write(path),
                "gemma4" => new Gemma4DenseSyntheticModelBuilder().Write(path),
                "lfm3" => new Lfm3SyntheticModelBuilder().Write(path),
                "nemotron" => new NemotronSyntheticModelBuilder { ContextLength = 4096 }.Write(path),
                "mistral3" => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3" }.Write(path),
                "nemochonk" => new NemoChonkSyntheticModelBuilder().Write(path),
                "muse-glimmer" => new MuseGlimmerSyntheticModelBuilder { BlockCount = 8 }.Write(path),
                _ => throw new ArgumentOutOfRangeException(nameof(family)),
            };
        return (StandardDecoderModel)ModelBase.Create(path, backend);
    }

    private static List<int> Text(int seed, int count, int vocabulary)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => random.Next(3, vocabulary - 6))];
    }

    private static SequenceState About(int who, int vocabulary)
        => new($"about-{who}", [.. Text(1, DocumentTokens, vocabulary), 3 + who, .. Text(500 + who, 11 + 3 * who, vocabulary)], 8, 16, SamplingConfig.Greedy,
            cacheScope: "conversation-" + who) { QuestionTokens = 12 + 3 * who };

    private static InferenceEngine Engine(StandardDecoderModel model, int? states = null) => new(model, new SchedulerConfig
    {
        BlockSize = 16, NumBlocks = 2048, MaxNumRunningSequences = 4, EnablePrefixCaching = true, StopRepetition = false,
        ExecutionOptions = new ExecutionOptions { PrefixCacheIsolation = IsolationMode.Shared, RetainedFusedCacheBudget = states },
    }, NullLogger.Instance);

    private static async Task<int[]> Serve(InferenceEngine engine, params SequenceState[] sequences)
    {
        InferenceRequestHandle[] handles = [.. sequences.Select(sequence => engine.SubmitRequest(sequence))];
        foreach (InferenceRequestHandle handle in handles)
        {
            await foreach (int _ in handle.Tokens.ReadAllAsync()) { }
            await handle.Completion.WaitAsync(TimeSpan.FromMinutes(3));
        }
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromMinutes(1));
        return [.. sequences.Select(sequence => sequence.PrefixCacheReusedTokens)];
    }

    [Theory]
    [InlineData("qwen4exp", "managed")]
    [InlineData("qwen4exp", "ggml")]
    [InlineData("qwen35", "managed")]
    [InlineData("qwen35", "ggml")]
    [InlineData("qwen35moe", "ggml")]
    [InlineData("gemma4", "managed")]
    [InlineData("gemma4", "ggml")]
    [InlineData("lfm3", "ggml")]
    [InlineData("nemotron", "ggml")]
    [InlineData("mistral3", "ggml")]
    [InlineData("muse-glimmer", "ggml")]
    [InlineData("nemochonk", "managed")]
    [InlineData("nemochonk", "ggml")]
    public Task AQuestionAboutADocumentAnotherConversationRead(string family, string executor)
        => AnswersAsAlone(family, executor == "managed" ? BackendType.Cpu : TestGates.PinnedGgmlBackend);

    [CudaTheory]
    [InlineData("qwen4exp")]
    [InlineData("qwen35")]
    [InlineData("gemma4")]
    public Task AQuestionAboutADocumentAnotherConversationRead_DirectCuda(string family) => AnswersAsAlone(family, BackendType.Cuda);

    private async Task AnswersAsAlone(string family, BackendType backend)
    {
        // One after the other, and three at once; behind as many other conversations as the cache keeps states for.
        const int before = 4;
        var asked = new List<SequenceState>();
        var reused = new List<int>();
        using (StandardDecoderModel model = Create(family, backend))
        using (InferenceEngine engine = Engine(model))
        {
            int vocabulary = model.Config.VocabSize;
            await Serve(engine, [.. Enumerable.Range(0, before).Select(i =>
                new SequenceState($"else-{i}", Text(700 + i, 40, vocabulary), 4, 16, SamplingConfig.Greedy, cacheScope: "else-" + i))]);
            foreach (int[] who in new int[][] { [0], [1], [2], [3, 4, 5] })
            {
                SequenceState[] now = [.. who.Select(one => About(one, vocabulary))];
                asked.AddRange(now);
                reused.AddRange(await Serve(engine, now));
            }
        }
        output.WriteLine($"{family} {backend}: reused {string.Join(' ', reused)}; {string.Join(" | ", asked.Select(a => string.Join(' ', a.OutputTokens)))}");
        Assert.Equal(0, reused[0]);
        Assert.All(reused.Skip(1), tokens => Assert.InRange(tokens, BehindTheDocument, DocumentTokens));
        for (int who = 0; who < asked.Count; who++)
        {
            using StandardDecoderModel model = Create(family, backend);
            using InferenceEngine alone = Engine(model);
            SequenceState again = About(who, model.Config.VocabSize);
            Assert.Equal(0, Assert.Single(await Serve(alone, again)));
            Assert.Equal(again.OutputTokens, asked[who].OutputTokens);
        }
    }

    /// <summary>Where a request's checkpoints share its rows (the direct CUDA executor's policies, here over the managed one too), a slot keeps
    /// at most four of its conversation's own, and the cache as many as there is room for. The state behind the document is not one of
    /// the four: it serves the next conversation however many turns the first has gone on.</summary>
    [Theory]
    [InlineData("qwen4exp")]
    [InlineData("qwen35")]
    public Task TheStateBehindADocumentOutlastsItsConversationsTurns(string family) => OutlastsTheTurns(family, BackendType.Cpu);

    [CudaTheory]
    [InlineData("qwen4exp")]
    [InlineData("qwen35")]
    public Task TheStateBehindADocumentOutlastsItsConversationsTurns_DirectCuda(string family) => OutlastsTheTurns(family, BackendType.Cuda);

    private async Task OutlastsTheTurns(string family, BackendType backend)
    {
        using StandardDecoderModel model = Create(family, backend);
        if (backend == BackendType.Cpu) model.SlotBoundPoliciesForTests = true;
        int vocabulary = model.Config.VocabSize;
        SequenceState other = About(1, vocabulary);
        using (InferenceEngine engine = Engine(model, states: backend == BackendType.Cpu ? 16 : null))
        {
            SequenceState talk = About(0, vocabulary);
            Assert.Equal(0, Assert.Single(await Serve(engine, talk)));
            for (int turn = 1; turn <= 6; turn++)
            {
                int before = talk.PromptTokens.Count;
                talk = new SequenceState($"about-0-{turn}", [.. talk.PromptTokens, .. talk.OutputTokens, .. Text(900 + turn, 20, vocabulary)], 8, 16,
                    SamplingConfig.Greedy, cacheScope: "conversation-0") { QuestionTokens = 20 };
                Assert.InRange(Assert.Single(await Serve(engine, talk)), before, talk.PromptTokens.Count);
            }
            int shared = model.SharedCheckpoints, reused = Assert.Single(await Serve(engine, other));
            output.WriteLine($"{family} {backend}: {shared} checkpoints shared their conversation's rows; the other conversation reused {reused}");
            Assert.True(shared >= 6, $"{shared} checkpoints shared their conversation's rows");
            Assert.InRange(reused, BehindTheDocument, DocumentTokens);
        }
        using StandardDecoderModel another = Create(family, backend);
        using InferenceEngine alone = Engine(another);
        SequenceState again = About(1, vocabulary);
        Assert.Equal(0, Assert.Single(await Serve(alone, again)));
        Assert.Equal(again.OutputTokens, other.OutputTokens);
    }
}
