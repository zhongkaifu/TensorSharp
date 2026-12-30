// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Prompts with media in a step's one forward (<see cref="IUnifiedBatchModel.TryTakeMediaRows"/>): each request's answer is the one of a forward of its
/// own, whatever runs beside it and however the step is cut. The clips are sound to a Qwen 3.5 toy, whose rows are text positions like any other.
/// </summary>
public sealed class MediaPromptsTogetherTests : IDisposable
{
    private const string Clip = "clip";

    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ts-media-together-{Guid.NewGuid():N}.gguf");
    private readonly ITestOutputHelper _output;

    public MediaPromptsTogetherTests(ITestOutputHelper output)
    {
        _output = output;
        new Qwen35DenseSyntheticModelBuilder { WeightType = SyntheticGguf.GgmlType.F32 }.Write(_path);
    }

    public void Dispose() => File.Delete(_path);

    /// <summary>A prompt of <paramref name="Length"/> tokens of which some stand for a clip.</summary>
    private sealed record Prompt(int Seed, int Length, int ClipStart = 0, int ClipEnd = 0)
    {
        public int[] Tokens => Enumerable.Range(0, Length).Select(i => i >= ClipStart && i < ClipEnd ? 0 : 3 + (i * 7 + 13 * Seed) % 120).ToArray();
    }

    private static readonly Prompt s_question = new(1, 53, 9, 32), s_reply = new(2, 63, 5, 28), s_text = new(3, 21);

    private static BackendType BackendOf(string executor) => executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Cpu;

    /// <summary>What an answer may differ by where the rows beside it do (<see cref="RowCountRounding"/>).</summary>
    private static double Noise(BackendType backend) => backend is BackendType.Cpu or BackendType.GgmlCpu ? 1e-3 : 2e-2;

    private Qwen35RuntimeModel Create(BackendType backend) => (Qwen35RuntimeModel)ModelBase.Create(_path, backend);

    private static IReadOnlyList<PromptMediaSpan> Prepare(StandardDecoderModel model, string id, Prompt prompt)
    {
        if (prompt.ClipEnd == 0) return [];
        var injector = (ModelMultimodalInjector)model.MultimodalInjector;
        injector.PrepareForTests(id, context =>
        {
            string key = $"{Clip}-{prompt.Seed}";
            int hidden = model.Config.HiddenSize, count = prompt.ClipEnd - prompt.ClipStart;
            IMediaEmbedding clip = context.FindEmbedding(MediaCacheKind.Audio, key);
            if (clip == null)
            {
                var random = new Random(prompt.Seed);
                var rows = new Tensor(model.DirectAllocatorForTelemetry, DType.Float32, count, hidden);
                rows.SetElementsAsFloat(Enumerable.Range(0, count * hidden).Select(_ => (float)(random.NextDouble() - 0.5)).ToArray());
                clip = context.StoreEmbedding(MediaCacheKind.Audio, key, key, rows);
            }
            context.AddAudioSpan(clip, prompt.ClipStart, prompt.ClipStart, prompt.ClipEnd);
        });
        return injector.GetPreparedMediaSpans(id);
    }

    private static float[] Alone(StandardDecoderModel model, string id, Prompt prompt)
    {
        IUnifiedBatchModel batch = model;
        batch.EnsureSequenceSlot(id, prompt.Length + 8);
        Prepare(model, id, prompt);
        if (prompt.ClipEnd > 0) Assert.True(model.MultimodalInjector.QueuePromptEmbeddingsForSlice(0, prompt.Length, id));
        float[] logits = batch.ForwardUnifiedMedia(id, prompt.Tokens, 0);
        return (float[])logits.Clone();
    }

    private static float[][] Together(StandardDecoderModel model, string name, params Prompt[] prompts)
    {
        IUnifiedBatchModel batch = model;
        string[] ids = prompts.Select(prompt => $"{name}-{prompt.Seed}").ToArray();
        for (int s = 0; s < ids.Length; s++)
        {
            batch.EnsureSequenceSlot(ids[s], prompts[s].Length + 8);
            Prepare(model, ids[s], prompts[s]);
            if (prompts[s].ClipEnd == 0) continue;
            Assert.True(model.MultimodalInjector.QueuePromptEmbeddingsForSlice(0, prompts[s].Length, ids[s]));
            Assert.True(batch.TryTakeMediaRows(ids[s], 0));
        }
        var logits = new float[ids.Length][];
        try { Assert.True(batch.TryForwardUnified(ids, prompts.Select(prompt => prompt.Tokens).ToArray(), new int[ids.Length], logits)); }
        finally { batch.DropMediaRows(); }
        return logits.Select(row => (float[])row.Clone()).ToArray();
    }

    private static double Apart(float[] values, float[] reference)
        => Math.Sqrt(values.Zip(reference).Sum(p => Math.Pow((double)p.First - p.Second, 2)) / reference.Sum(v => (double)v * v));

    private void AnswersAlike(string what, BackendType backend, float[] values, float[] alone)
    {
        double apart = Apart(values, alone);
        _output.WriteLine($"{backend}, {what}: {apart:E2} from a forward of its own");
        Assert.True(apart <= Noise(backend), $"{backend}, {what}: {apart:E2} from a forward of its own");
    }

    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void EveryPromptIsAnsweredAsAlone(string executor) => AnsweredAsAlone(BackendOf(executor));

    [CudaFact]
    public void EveryPromptIsAnsweredAsAloneOnDirectCuda() => AnsweredAsAlone(BackendType.Cuda);

    [MlxFact]
    public void EveryPromptIsAnsweredAsAloneOnMlx() => AnsweredAsAlone(BackendType.Mlx);

    private void AnsweredAsAlone(BackendType backend)
    {
        Prompt[] prompts = [s_question, s_text, s_reply];
        using Qwen35RuntimeModel model = Create(backend);
        float[][] alone = prompts.Select(prompt => Alone(model, $"alone-{prompt.Seed}", prompt)).ToArray();
        int forwards = model.MultiSequenceForwardCount;
        float[][] together = Together(model, "together", prompts);
        Assert.Equal(1, model.MultiSequenceForwardCount - forwards);
        for (int s = 0; s < prompts.Length; s++) AnswersAlike($"prompt {prompts[s].Seed} beside the others", backend, together[s], alone[s]);
        // Their clips matter, and which is whose.
        Assert.True(Apart(Alone(model, "other clip", s_question with { Seed = 4 }), alone[0]) > 5 * Noise(backend));

        // A step that finds no memory runs again, and then as two halves: the media are still there.
        model.InjectedForwardAllocationFailures = 2;
        float[][] halves = Together(model, "halves", prompts);
        Assert.Equal(0, model.InjectedForwardAllocationFailures);
        for (int s = 0; s < prompts.Length; s++) AnswersAlike($"prompt {prompts[s].Seed} in half a step", backend, halves[s], alone[s]);

        // A long prompt cut into narrower steps within its clip.
        var wide = new Prompt(5, 600, 200, 330);
        float[] whole = Alone(model, "whole", wide);
        model.ForwardAllocationFailureForTests = (_, counts) => counts[0] > 300;
        try { AnswersAlike("a prompt cut within its clip", backend, Together(model, "cut", wide)[0], whole); }
        finally { model.ForwardAllocationFailureForTests = null; }
    }

    /// <summary>A step in rounds, whose long prompt the device holds only in parts: in the last one a request finds no memory, and the one that ran beside it has its
    /// logits. (They went with the round, and the request that had them coming failed at its next step.)</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void WhoRanInAStepsLastRoundHasItsLogits(string executor)
    {
        BackendType backend = BackendOf(executor);
        using Qwen35RuntimeModel model = Create(backend);
        IUnifiedBatchModel batch = model;
        var prompt = new Prompt(5, 1200);
        float[] alone = Alone(model, "alone", prompt);
        batch.EnsureSequenceSlot("long", prompt.Length + 8);
        batch.EnsureSequenceSlot("short", s_text.Length + 8);
        try
        {
            model.ForwardAllocationFailureForTests = (_, counts) => counts[0] > 300;
            Assert.True(batch.TryForwardUnified(["long"], [prompt.Tokens[..600]], [0], new float[1][]));
            model.ForwardAllocationFailureForTests = (ids, _) => ids.Contains("short");
            var logits = new float[2][];
            var full = Assert.Throws<DeviceMemoryExhaustedException>(() => batch.TryForwardUnified(["long", "short"], [prompt.Tokens[600..], s_text.Tokens], [600, 0], logits));
            Assert.Equal((600, 0), (full.RowsRun.GetValueOrDefault("long"), full.RowsRun.GetValueOrDefault("short")));
            Assert.NotNull(logits[0]);
            AnswersAlike("a prompt whose neighbour found no memory", backend, logits[0], alone);
        }
        finally { model.ForwardAllocationFailureForTests = null; }
    }

    /// <summary>Rows that a position table drives go in a forward of their own, with all that was queued for it.</summary>
    [Fact]
    public void APositionTableNeedsItsOwnForward()
    {
        using Qwen35RuntimeModel model = Create(BackendType.Cpu);
        IUnifiedBatchModel batch = model;
        float[] alone = Alone(model, "alone", s_question);
        batch.EnsureSequenceSlot("table", 64);
        Prepare(model, "table", s_question);
        model.MultimodalInjector.QueuePromptEmbeddingsForSlice(0, s_question.Length, "table");
        ((IMRoPEPositionSink)model).SetMRoPEPositions(Enumerable.Range(0, s_question.Length).SelectMany(i => new[] { i, i, i }).ToArray());
        Assert.False(batch.TryTakeMediaRows("table", 0));
        AnswersAlike("under a table of the same positions", BackendType.Cpu, batch.ForwardUnifiedMedia("table", s_question.Tokens, 0), alone);
    }

    /// <summary>Hands back what its prompt ends with.</summary>
    private sealed class Reads(bool hidden) : ISequenceStepDriver
    {
        public float[] Logits, Hidden;

        public bool NextNeedsLogits => true;

        public bool NextNeedsHidden => hidden;

        public bool EndsWithPrompt => true;

        public DriverSlot Next(float[] logits, float[] last, Func<int> drawToken)
        {
            Logits = (float[])logits.Clone();
            Hidden = (float[])last?.Clone();
            return DriverSlot.Stop();
        }

        public void Dispose() { }
    }

    /// <summary>Draws its tokens as a request without a driver does.</summary>
    private sealed class Writes : ISequenceStepDriver
    {
        public bool NextNeedsLogits => true;

        public bool NextNeedsHidden => false;

        public DriverSlot Next(float[] logits, float[] last, Func<int> drawToken) => DriverSlot.Text(drawToken());

        public void Dispose() { }
    }

    private static InferenceEngine EngineOf(Qwen35RuntimeModel model, bool keeps = false) => new(model, new SchedulerConfig
    {
        MaxNumBatchedTokens = 1024, MaxNumRunningSequences = 8, NumBlocks = 128, BlockSize = 16, EnablePrefixCaching = keeps, StopRepetition = false,
        Speculation = SpeculationOptions.Disabled,
    }, NullLogger.Instance);

    /// <summary>What two replies write beside which another request comes once the first has three tokens, and how that one ended; the step's forwards find
    /// no memory where <paramref name="isFull"/> says so of their requests.</summary>
    private static async Task<(int[][] Streams, Task<InferenceCompletion> Joined)> RepliesBeside(InferenceEngine engine, Qwen35RuntimeModel model, string name,
        SequenceState joins, Func<IReadOnlyList<string>, bool> isFull)
    {
        const int Reply = 12;
        SequenceState[] replies = new[] { s_text, new Prompt(6, 17) }
            .Select(prompt => new SequenceState($"{name}-{prompt.Seed}", prompt.Tokens.ToList(), Reply, 16, SamplingConfig.Greedy)).ToArray();
        var gate = new ComputeGate();
        gate.Close();
        engine.ComputeGate = gate;
        var begun = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        model.ForwardAllocationFailureForTests = (ids, _) =>
        {
            if (joins != null && replies[0].OutputTokens.Count == 3 && !begun.Task.IsCompleted)
            {
                gate.Close();   // before the other thread hears of it, which opens it
                begun.SetResult();
            }
            return isFull(ids);
        };
        async Task<int[]> Stream(InferenceRequestHandle handle)
        {
            var tokens = new List<int>();
            await foreach (int token in handle.Tokens.ReadAllAsync()) tokens.Add(token);
            await handle.Completion;
            return tokens.ToArray();
        }
        try
        {
            Task<int[]>[] streams = replies.Select(reply => Stream(engine.SubmitRequest(reply))).ToArray();
            gate.Open();
            Task<InferenceCompletion> joined = null;
            if (joins != null)
            {
                await begun.Task.WaitAsync(TimeSpan.FromMinutes(1));
                joined = engine.SubmitRequest(joins).Completion;
                gate.Open();
                await Task.WhenAny(joined, Task.Delay(TimeSpan.FromMinutes(1)));
                Assert.True(joined.IsCompleted);
            }
            int[][] written = await Task.WhenAll(streams).WaitAsync(TimeSpan.FromMinutes(1));
            Assert.All(written, tokens => Assert.Equal(Reply, tokens.Length));
            return (written, joined);
        }
        finally { model.ForwardAllocationFailureForTests = null; }
    }

    /// <summary>A question that finds no memory beside running replies waits for them, in its slot or without one, and they go on as if it were not there.
    /// (Where it runs in their step, it had ended them all.)</summary>
    [Theory]
    [InlineData("managed", false)]
    [InlineData("managed", true)]
    [InlineData("ggml", false)]
    [InlineData("ggml", true)]
    public async Task RepliesGoOnBesideAQuestionWithoutRoom(string executor, bool nothingRuns)
    {
        BackendType backend = BackendOf(executor);
        using Qwen35RuntimeModel model = Create(backend);
        float[] alone = Alone(model, "alone", s_question);
        model.OnSequenceReleased("alone");
        using InferenceEngine engine = EngineOf(model);
        (int[][] plain, _) = await RepliesBeside(engine, model, "plain", null, _ => false);

        const string Id = "question";
        var driver = new Reads(hidden: true);
        var question = new SequenceState(Id, s_question.Tokens.ToList(), 1, 16, SamplingConfig.Greedy, mediaSpans: Prepare(model, Id, s_question)) { StepDriver = driver };
        int refused = 0;
        (int[][] beside, Task<InferenceCompletion> end) = await RepliesBeside(engine, model, "beside", question,
            ids => (nothingRuns ? model.RunningSlotCountForTests > 2 : ids.Contains(Id) && model.RunningSlotCountForTests > 1) && ++refused > 0);
        Assert.True(refused > 0, "every step found its memory");
        Assert.Equal(plain, beside);
        Assert.NotEqual(SequenceStatus.FinishedError, (await end).Status);
        AnswersAlike("a question that waited", backend, driver.Logits, alone);
    }

    /// <summary>A reply that a driver writes cannot be computed again: where nobody finds memory it ends, and leaves the others its own.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public async Task ADrivenReplyWithoutRoomEndsForTheOthers(string executor)
    {
        using Qwen35RuntimeModel model = Create(BackendOf(executor));
        using InferenceEngine engine = EngineOf(model);
        (int[][] plain, _) = await RepliesBeside(engine, model, "plain", null, _ => false);
        var driven = new SequenceState("driven", new Prompt(7, 9).Tokens.ToList(), 12, 16, SamplingConfig.Greedy) { StepDriver = new Writes() };
        (int[][] beside, Task<InferenceCompletion> end) = await RepliesBeside(engine, model, "beside", driven,
            _ => driven.OutputTokens.Count >= 3 && model.RunningSlotCountForTests > 2);
        await Assert.ThrowsAsync<DeviceMemoryExhaustedException>(() => end);
        Assert.Equal(plain, beside);
    }

    /// <summary>A turn with a clip that finds no memory, alone on the device, fails, and the conversation it continues stays kept: the next turn reads only what
    /// is new.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public async Task ATurnThatFailsAloneLeavesItsConversationKept(string executor)
    {
        using Qwen35RuntimeModel model = Create(BackendOf(executor));
        using InferenceEngine engine = EngineOf(model, keeps: true);
        List<int> said = [];
        async Task<SequenceState> Turn(string id, Prompt prompt)
        {
            var turn = new SequenceState(id, [.. said, .. prompt.Tokens], 4, 16, SamplingConfig.Greedy, cacheScope: "talk",
                mediaSpans: Prepare(model, id, prompt with { ClipStart = said.Count + prompt.ClipStart, ClipEnd = prompt.ClipEnd == 0 ? 0 : said.Count + prompt.ClipEnd }));
            bool adopted = false;
            int refused = 0;
            if (prompt.ClipEnd > 0)
                model.ForwardAllocationFailureForTests = (_, _) =>
                {
                    adopted |= turn.HoldsDonatedState;
                    return ++refused > 0;
                };
            try
            {
                await engine.SubmitRequest(turn).Completion.WaitAsync(TimeSpan.FromMinutes(1));
                said = [.. turn.PromptTokens, .. turn.OutputTokens];
            }
            catch (DeviceMemoryExhaustedException) { Assert.True(adopted && refused > 0, "the turn did not run on its conversation's own state"); }
            finally { model.ForwardAllocationFailureForTests = null; }
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromMinutes(1));
            return turn;
        }
        await Turn("first", new Prompt(3, 61));
        int before = said.Count;
        Assert.Equal(SequenceStatus.FinishedError, (await Turn("clip", s_question)).Status);
        SequenceState next = await Turn("next", new Prompt(6, 17));
        Assert.True(next.PrefixCacheReusedTokens >= before - 1, $"the conversation resumed at {next.PrefixCacheReusedTokens} of {before}");
    }

    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public async Task TheEngineRunsThemInOneStep(string executor)
    {
        BackendType backend = BackendOf(executor);
        using Qwen35RuntimeModel model = Create(backend);
        using InferenceEngine engine = EngineOf(model);
        async Task<Reads[]> Ask(string name, params Prompt[] prompts)
        {
            Reads[] drivers = prompts.Select((_, i) => new Reads(hidden: i == 0)).ToArray();
            SequenceState[] asked = prompts.Select((prompt, i) => new SequenceState($"{name}-{prompt.Seed}", prompt.Tokens.ToList(), 1, 16, SamplingConfig.Greedy,
                mediaSpans: Prepare(model, $"{name}-{prompt.Seed}", prompt)) { StepDriver = drivers[i] }).ToArray();
            var gate = new ComputeGate();
            gate.Close();
            engine.ComputeGate = gate;
            Task<InferenceCompletion>[] running = asked.Select(sequence => engine.SubmitRequest(sequence).Completion).ToArray();
            gate.Open();
            foreach (InferenceCompletion end in await Task.WhenAll(running)) Assert.NotEqual(SequenceStatus.FinishedError, end.Status);
            foreach (SequenceState sequence in asked) model.MultimodalInjector.ClearPreparedPromptState(sequence.RequestId);
            return drivers;
        }
        Reads question = (await Ask("alone", s_question))[0], reply = (await Ask("alone", s_reply))[0];
        int shared = model.MultiSequenceForwardCount, chunks = model.MediaChunksInSlotSteps;
        long steps = engine.TotalStepsRun;
        Reads[] both = await Ask("both", s_question, s_reply);
        Assert.Equal((1, 2), (model.MultiSequenceForwardCount - shared, model.MediaChunksInSlotSteps - chunks));
        // Requests that only ask end with the step of their prompts.
        Assert.Equal(1, engine.TotalStepsRun - steps);
        AnswersAlike("the question's logits", backend, both[0].Logits, question.Logits);
        AnswersAlike("the question's last row", backend, both[0].Hidden, question.Hidden);
        AnswersAlike("the reply's logits", backend, both[1].Logits, reply.Logits);
        Assert.Null(both[1].Hidden);
    }
}
