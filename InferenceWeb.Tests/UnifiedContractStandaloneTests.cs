// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// D01: the unified execution contract supports a request's whole lifecycle on its own. A model that implements only
// IUnifiedBatchModel (execution) with its ISequenceStateStore (state), and optionally IPrefixCacheModel (reuse), is admitted
// by the host and served by the engine - submission, batched execution, prefix reuse, cancellation, a failed forward and
// release - without implementing IBatchedPagedModel or the KV snapshot contract.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using InferenceWeb.Tests.PrefixCache.Fakes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Runtime.Speculative;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

public sealed class UnifiedContractStandaloneTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-unified-only-" + Guid.NewGuid().ToString("N"));

    public UnifiedContractStandaloneTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static SchedulerConfig Configuration(bool prefixCache = true, bool speculationEnabled = false, int numBlocks = 256) => new()
    {
        BlockSize = 8, NumBlocks = numBlocks, MaxNumBatchedTokens = 64, MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 16, SoloPrefillChunkSize = 64, EnablePrefixCaching = prefixCache, StopRepetition = false,
        Speculation = new SpeculationOptions { Enabled = speculationEnabled },
    };

    private static List<int> Tokens(int count, int start = 1) => Enumerable.Range(start, count).ToList();

    private static SequenceState Request(string id, List<int> tokens, int maxNew = 8, string? scope = "conversation")
        => new(id, tokens, maxNew, 8, SamplingConfig.Greedy, cacheScope: scope);

    private static async Task<InferenceCompletion> Run(InferenceEngine engine, SequenceState sequence)
    {
        InferenceCompletion completion = await engine.SubmitRequest(sequence).Completion.WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        return completion;
    }

    /// <summary>The greedy tokens the oracle's hash chain gives a prompt: what any correct serving of it produces.</summary>
    private static List<int> Expected(IReadOnlyList<int> prompt, int count, int vocab = OracleModel.DefaultVocab)
    {
        var cache = new OracleCache();
        foreach (int t in prompt) cache.Append(t);
        var output = new List<int>();
        for (int i = 0; i < count; i++)
        {
            int next = OracleHash.PeakToken(cache.State, vocab);
            output.Add(next);
            cache.Append(next);
        }
        return output;
    }

    [Theory]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(false, false, false)]
    [InlineData(true, false, true)]
    [InlineData(true, true, true)]
    public async Task UnifiedIntermediateChunksCanOmitLogitsAndMayDecline(
        bool supportsPrefillWithoutLogits, bool decline, bool speculationEnabled)
    {
        var model = new UnifiedOnlyOracle
        {
            RowIO = true, PrefillWithoutLogits = supportsPrefillWithoutLogits, DeclineRowIO = decline,
        };
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false, speculationEnabled: speculationEnabled), NullLogger.Instance);
        List<int> prompt = Tokens(192);
        var request = new SequenceState("prompt", prompt, 4, 8, SamplingConfig.Greedy, sharedPrefixTokens: 128);

        await Run(engine, request);

        Assert.Null(request.Error);
        Assert.Equal(Expected(prompt, request.MaxNewTokens), request.OutputTokens);
        Assert.Equal(supportsPrefillWithoutLogits ? new[] { 64 } : Array.Empty<int>(), model.LogitlessEnds);
        Assert.Equal(!supportsPrefillWithoutLogits || decline, model.ScoredEnds.Contains(64));
        Assert.Contains(128, model.ScoredEnds);
        Assert.Contains(192, model.ScoredEnds);
    }

    [Fact]
    public async Task UnifiedIntermediateChunkKeepsTheHeadBesideAFinalChunk()
    {
        var model = new UnifiedOnlyOracle { RowIO = true, PrefillWithoutLogits = true };
        var gate = new ComputeGate();
        gate.Close();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false), NullLogger.Instance) { ComputeGate = gate };
        SequenceState shortRequest = Request("short", Tokens(16), maxNew: 3);
        SequenceState longRequest = Request("long", Tokens(32), maxNew: 3);
        InferenceRequestHandle first = engine.SubmitRequest(shortRequest);
        InferenceRequestHandle second = engine.SubmitRequest(longRequest);
        gate.Open();

        await Task.WhenAll(first.Completion, second.Completion).WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));

        Assert.Null(shortRequest.Error);
        Assert.Null(longRequest.Error);
        Assert.Equal(Expected(shortRequest.PromptTokens, shortRequest.MaxNewTokens), shortRequest.OutputTokens);
        Assert.Equal(Expected(longRequest.PromptTokens, longRequest.MaxNewTokens), longRequest.OutputTokens);
        Assert.Equal(2, model.MaxRequestsInOneForward);
        Assert.Empty(model.LogitlessEnds);
    }

    [Fact]
    public void TheContractIsTheUnifiedOne()
    {
        var model = new UnifiedOnlyOracle();
        Assert.False(((IModelArchitecture)model).SupportsKVStateSnapshot);
        Assert.IsNotAssignableFrom<IBatchedPagedModel>(model);
        Assert.Equal(EngineContract.Unified, EngineServability.ContractOf(model));
        Assert.True(EngineServability.CanServe(model));
        Assert.Null(EngineServability.RefusalReason(model));
        // A model with no contract is refused with a reason.
        var none = new UnifiedOnlyOracle(unified: false);
        Assert.Equal(EngineContract.None, EngineServability.ContractOf(none));
        Assert.Contains("no serving contract", EngineServability.RefusalReason(none));
    }

    [Fact]
    public async Task ARequestRunsOnItsStateAndIsReleased()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        Assert.True(engine.ExecutorForTests.ServesUnifiedThroughStateStore);
        var request = Request("one", Tokens(40));
        InferenceCompletion completion = await Run(engine, request);
        Assert.Equal(Expected(request.PromptTokens, 8), request.OutputTokens);
        Assert.True(model.UnifiedForwards > 0);
        Assert.Equal(0, model.PrimaryForwards);   // nothing ran on a primary cache
        Assert.Empty(model.LiveSlots);
        Assert.Contains("one", model.Released);
        Assert.Equal(0, completion.PrefixCacheReusedTokens);
    }

    [Fact]
    public async Task ConcurrentRequestsBatchInOneForwardAndEachIsExact()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        var requests = Enumerable.Range(0, 4).Select(i => Request("r" + i, Tokens(20 + 3 * i, 1 + 17 * i))).ToArray();
        var handles = requests.Select(r => engine.SubmitRequest(r)).ToArray();
        await Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        foreach (var r in requests)
            Assert.Equal(Expected(r.PromptTokens, 8), r.OutputTokens);
        Assert.True(model.MaxRequestsInOneForward >= 2, $"the requests never shared a forward ({model.MaxRequestsInOneForward})");
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>A prompt admitted while another request decodes forwards apart from that request's decode token, the prompt
    /// first: the decode row is computed in a forward of decode rows only, as in a step without prompts (a GPU kernel chosen
    /// by the forward's row count then rounds it as it rounds every other decode step). With the option off
    /// (TS_UNIFIED_MIXED_FORWARD=1) they share one forward, as before. Both serve every request exactly.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task APromptAdmittedBesideADecodeForwardsApartFromIt(bool split)
    {
        var model = new UnifiedOnlyOracle();
        SchedulerConfig baseline = Configuration(prefixCache: false);
        var cfg = new SchedulerConfig
        {
            BlockSize = baseline.BlockSize, NumBlocks = baseline.NumBlocks, MaxNumBatchedTokens = baseline.MaxNumBatchedTokens,
            MaxNumRunningSequences = baseline.MaxNumRunningSequences, MaxPrefillChunkSize = baseline.MaxPrefillChunkSize,
            SoloPrefillChunkSize = baseline.SoloPrefillChunkSize, EnablePrefixCaching = false, StopRepetition = false,
            ExecutionOptions = ExecutionOptions.Default with { UnifiedSplitsMixedSteps = split },
        };
        using var engine = new InferenceEngine(model, cfg);
        var decoding = Request("decoding", Tokens(20), maxNew: 24);
        var newcomer = Request("newcomer", Tokens(30, 101), maxNew: 4);
        var forwards = new List<string[]>();
        InferenceRequestHandle? late = null;
        // The newcomer is submitted from the decoding request's third forward (on the engine's thread): it is admitted at the
        // next step, beside that request's decode token, and its 30-token prompt takes two 16-token chunks.
        model.BeforeForward = ids =>
        {
            forwards.Add(ids.ToArray());
            if (late == null && forwards.Count(f => f.Contains("decoding")) == 3)
                late = engine.SubmitRequest(newcomer);
        };
        await Run(engine, decoding);
        Assert.NotNull(late);
        await late!.Completion.WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        Assert.Equal(Expected(decoding.PromptTokens, 24), decoding.OutputTokens);
        Assert.Equal(Expected(newcomer.PromptTokens, 4), newcomer.OutputTokens);
        // The newcomer's prompt forwards: its first two (two chunks); the decoding request was still decoding then.
        int[] prompt = forwards.Select((f, i) => (f, i)).Where(x => x.f.Contains("newcomer")).Take(2).Select(x => x.i).ToArray();
        Assert.Equal(2, prompt.Length);
        bool shared = prompt.Any(i => forwards[i].Contains("decoding"));
        if (split)
        {
            Assert.False(shared, "a prompt chunk shared a forward with a decode token: " + string.Join(" | ", forwards.Select(f => string.Join(",", f))));
            // The decode token of each of those steps ran in the forward right after the chunk's.
            Assert.All(prompt, i => Assert.Equal(new[] { "decoding" }, forwards[i + 1]));
            Assert.True(engine.ExecutorForTests.MixedStepsSplitForTests >= 2);
        }
        else
        {
            Assert.True(shared, "the steps never mixed: the test did not exercise a mixed step");
            Assert.Equal(0, engine.ExecutorForTests.MixedStepsSplitForTests);
        }
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>Prompts admitted in one step: with <see cref="ExecutionOptions.UnifiedPromptsApart"/> each runs in a forward of
    /// its own (a prompt prefilled as it is alone: a forward's kernels follow its rows), the requests then decoding together;
    /// off, the prompts share one forward. Both serve every request exactly.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task PromptsAdmittedTogetherForwardApartWhenAsked(bool apart)
    {
        var model = new UnifiedOnlyOracle();
        SchedulerConfig baseline = Configuration(prefixCache: false);
        var cfg = new SchedulerConfig
        {
            BlockSize = baseline.BlockSize, NumBlocks = baseline.NumBlocks, MaxNumBatchedTokens = baseline.MaxNumBatchedTokens,
            MaxNumRunningSequences = baseline.MaxNumRunningSequences, MaxPrefillChunkSize = baseline.MaxPrefillChunkSize,
            SoloPrefillChunkSize = baseline.SoloPrefillChunkSize, EnablePrefixCaching = false, StopRepetition = false,
            ExecutionOptions = ExecutionOptions.Default with { UnifiedPromptsApart = apart },
        };
        using var engine = new InferenceEngine(model, cfg);
        // Held until all three are submitted, so one step admits them (each prompt one chunk: at most 16 tokens).
        var gate = new ComputeGate();
        gate.Close();
        engine.ComputeGate = gate;
        var forwards = new List<string[]>();
        model.BeforeForward = ids => forwards.Add(ids.ToArray());
        var requests = Enumerable.Range(0, 3).Select(i => Request("p" + i, Tokens(8 + 2 * i, 1 + 17 * i), maxNew: 5)).ToArray();
        var handles = requests.Select(r => engine.SubmitRequest(r)).ToArray();
        gate.Open();
        await Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        foreach (var r in requests)
            Assert.Equal(Expected(r.PromptTokens, 5), r.OutputTokens);
        string trace = string.Join(" | ", forwards.Select(f => string.Join(",", f)));
        if (apart)
        {
            Assert.True(forwards.Count >= 4, trace);
            Assert.All(forwards.Take(3), f => Assert.Single(f));
            Assert.Equal(new[] { "p0", "p1", "p2" }, forwards.Take(3).Select(f => f[0]).OrderBy(id => id, StringComparer.Ordinal));
            Assert.Contains(forwards.Skip(3), f => f.Length == 3);   // then they decode in one forward
            Assert.True(engine.ExecutorForTests.PromptsRunApartForTests >= 1, trace);
        }
        else
        {
            Assert.Equal(3, forwards[0].Length);
            Assert.Equal(0, engine.ExecutorForTests.PromptsRunApartForTests);
        }
        Assert.Empty(model.LiveSlots);
    }

    [Fact]
    public async Task AFinishedRequestsStateIsReusedExactly()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration());
        Assert.True(engine.PrefixCacheActive);
        var first = Request("turn-1", Tokens(40));
        await Run(engine, first);
        // The next turn continues the conversation: its prompt is the first turn's tokens and three more.
        var prompt = first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens).Concat(new[] { 101, 102, 103 }).ToList();
        var second = Request("turn-2", prompt);
        InferenceCompletion completion = await Run(engine, second);
        Assert.True(completion.PrefixCacheReusedTokens > 0, "the second turn reused nothing");
        Assert.Equal(Expected(prompt, 8), second.OutputTokens);
        Assert.True(model.Donations > 0);
        Assert.True(model.Materializations > 0);
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>
    /// A request that adopted a cached prefix at admission and finds no room to grow that slot to its reservation beside a
    /// running request waits for it and is then served exactly; it had failed instead (only a request that had computed nothing
    /// waited): five concurrent Qwen4-35B-A3B thinking requests on a 24 GB A5000 with every expert resident each cloned the
    /// server's cached 3,357-token shared prompt, found no memory to grow it, and all failed with HTTP 500. A conversation's own
    /// state, donated to its next turn, is reused after the wait: it had gone with the slot the waiting request gave back.
    /// </summary>
    [Fact]
    public async Task ARequestThatAdoptedAPrefixWaitsForRoomInsteadOfFailing()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration());
        var seed = Request("seed", Tokens(40));
        await Run(engine, seed);
        var prefix = seed.PromptTokens.Concat(seed.OutputTokens).Take(seed.NumComputedTokens).ToList();

        // A request runs; while it decodes, a request whose prompt extends the cached one arrives and adopts it, and its
        // adopted slot has no room to grow while the running request holds a slot.
        model.AdoptedSlotWaits = id => model.LiveSlots.Any(other => !string.Equals(other, id, StringComparison.Ordinal));
        using var running = new ManualResetEventSlim(false);
        using var submitted = new ManualResetEventSlim(false);
        var runner = Request("runner", Tokens(24, 300), maxNew: 48, scope: "other");
        model.BeforeForward = ids =>
        {
            if (ids.Contains("runner") && runner.OutputTokens.Count >= 2 && !submitted.IsSet)
            {
                running.Set();
                submitted.Wait(TimeSpan.FromSeconds(10));
            }
        };
        var runnerHandle = engine.SubmitRequest(runner);
        Assert.True(running.Wait(TimeSpan.FromSeconds(10)), "the runner never decoded");
        var adopter = Request("adopter", prefix.Concat(new[] { 101, 102, 103 }).ToList());
        var adopterHandle = engine.SubmitRequest(adopter);
        submitted.Set();

        await Task.WhenAll(runnerHandle.Completion, adopterHandle.Completion).WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        Assert.True(model.AdoptedWaits > 0, "the adopter never adopted the cached prefix beside the running request");
        // Its conversation's state waited in the prefix cache, not in the slot it gave back: nothing was prefilled twice.
        Assert.Equal(prefix.Count, (await adopterHandle.Completion).PrefixCacheReusedTokens);
        Assert.Null(runner.Error);
        Assert.Null(adopter.Error);
        Assert.Equal(Expected(runner.PromptTokens, 48), runner.OutputTokens);
        Assert.Equal(Expected(adopter.PromptTokens, 8), adopter.OutputTokens);
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>A request without an output limit (open-ended: no max_tokens from it or its host, so its limit is the window)
    /// reserves its prompt and a share of generation, and the share grows as it generates; a request with a limit reserves its
    /// whole budget up front, as before. Reserved whole, every open-ended request would hold a whole context, and requests
    /// could not run side by side (five 20,000-token reservations on a 24 GB A5000 ran one at a time).</summary>
    [Fact]
    public async Task AnOpenEndedRequestReservesAShareAndGrowsItAsItGenerates()
    {
        var model = new UnifiedOnlyOracle { ContextLength = 65_536 };
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false, numBlocks: 65_536 / 8));
        var open = new SequenceState("open", Tokens(24), 12_000, 8, SamplingConfig.Greedy) { OpenEndedGeneration = true };
        var bounded = new SequenceState("bounded", Tokens(24, 500), 12_000, 8, SamplingConfig.Greedy);
        await Run(engine, open);
        await Run(engine, bounded);

        Assert.Null(open.Error);
        Assert.Equal(Expected(open.PromptTokens, 12_000), open.OutputTokens);
        int[] openReserves = model.Reservations.Where(r => r.Id == "open").Select(r => r.Reserve).Distinct().ToArray();
        int[] boundedReserves = model.Reservations.Where(r => r.Id == "bounded").Select(r => r.Reserve).Distinct().ToArray();
        // The prompt and a share (snapped to the 2,048-token step), then larger shares as the generation nears each.
        Assert.Equal(6_144, openReserves[0]);
        Assert.True(openReserves.Length >= 3, $"reservations {string.Join(",", openReserves)}");
        Assert.True(openReserves.Zip(openReserves.Skip(1)).All(p => p.First < p.Second), string.Join(",", openReserves));
        Assert.True(openReserves[^1] >= 24 + 12_000, string.Join(",", openReserves));
        Assert.True(openReserves.Length < 12, $"the slot grew {openReserves.Length} times: {string.Join(",", openReserves)}");
        Assert.Equal(new[] { 24 + 12_000 }, boundedReserves);
        Assert.Equal(Expected(bounded.PromptTokens, 12_000), bounded.OutputTokens);
    }

    private static SequenceState OpenEnded(string id, int start, int maxNew, SamplingConfig? sampling = null)
        => new(id, Tokens(24, start), maxNew, 8, sampling ?? SamplingConfig.Greedy) { OpenEndedGeneration = true };

    private static SamplingConfig Sampled(int seed) => new()
    {
        Temperature = 1.0f, TopK = 20, TopP = 0.95f, MinP = 0f, RepetitionPenalty = 1.1f, PenaltyLastN = 64, Seed = seed,
    };

    /// <summary>Runs requests together on an oracle whose device holds <paramref name="room"/> tokens of slots; returns each
    /// request's streamed tokens.</summary>
    private static async Task<List<int>[]> RunTogether(UnifiedOnlyOracle model, params SequenceState[] requests)
    {
        var gate = new ComputeGate();
        gate.Close();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false, numBlocks: 65_536 / 8)) { ComputeGate = gate };
        InferenceRequestHandle[] handles = requests.Select(r => engine.SubmitRequest(r)).ToArray();
        Task<List<int>>[] streams = handles.Select(async h =>
        {
            var tokens = new List<int>();
            try
            {
                await foreach (int token in h.Tokens.ReadAllAsync()) tokens.Add(token);
            }
            catch (Exception) { }   // a failed request's stream ends with its error: what it streamed before stands
            return tokens;
        }).ToArray();
        gate.Open();
        await Task.WhenAll(handles.Select(h => h.Completion.ContinueWith(_ => { }))).WaitAsync(TimeSpan.FromSeconds(120));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        return await Task.WhenAll(streams);
    }

    /// <summary>What a request serves alone on an unlimited device.</summary>
    private static async Task<List<int>> Alone(SequenceState request)
    {
        var model = new UnifiedOnlyOracle { ContextLength = 65_536 };
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false, numBlocks: 65_536 / 8));
        await Run(engine, request);
        Assert.Null(request.Error);
        Assert.Equal(0, request.PreemptionCount);
        return request.OutputTokens.ToList();
    }

    /// <summary>A running open-ended request whose slot finds no room to grow beside another (here: no room for its next share,
    /// nor for what its step needs) waits in place while the other runs: it keeps its slot and rows, skips its steps, grows
    /// once the other finishes, and serves exactly what it serves alone. It had failed with the growth's allocation error (HTTP
    /// 500 mid-reply).</summary>
    [Fact]
    public async Task ARunningRequestThatCannotGrowWaitsInPlace()
    {
        // 16,384 tokens of slots: both start on 6,144; at ~6,120 tokens the older grows to 10,240 and the younger finds no room.
        var model = new UnifiedOnlyOracle { ContextLength = 65_536, DeviceRoomTokens = 16_384 };
        var older = OpenEnded("older", 1, 9_000);
        var younger = OpenEnded("younger", 700, 12_000);
        List<int>[] streamed = await RunTogether(model, older, younger);

        Assert.True(model.RunningWaits >= 1, "the younger request never had to wait to grow");
        Assert.Null(older.Error);
        Assert.Null(younger.Error);
        Assert.Equal(0, older.PreemptionCount);
        Assert.Equal(0, younger.PreemptionCount);
        Assert.Equal(Expected(older.PromptTokens, 9_000), older.OutputTokens);
        Assert.Equal(Expected(younger.PromptTokens, 12_000), younger.OutputTokens);
        Assert.Equal(older.OutputTokens, streamed[0]);
        Assert.Equal(younger.OutputTokens, streamed[1]);
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>Every running request waiting to grow (none can run, so none will finish and give room back): the youngest is
    /// preempted - not failed - and the older one grows into the room it gave back and finishes; the preempted one is
    /// re-admitted, computes its prompt and the tokens it had generated again, and serves and streams exactly what it serves
    /// alone, each token once. With the wait alone it was failed ("the youngest, ends here").</summary>
    [Fact]
    public async Task WhenEveryRunningRequestWaitsToGrowTheYoungestIsPreemptedAndRecomputed()
    {
        var model = new UnifiedOnlyOracle { ContextLength = 65_536, DeviceRoomTokens = 16_384 };
        var older = OpenEnded("older", 1, 12_000);
        var younger = OpenEnded("younger", 700, 12_000);
        List<int>[] streamed = await RunTogether(model, older, younger);

        Assert.Null(older.Error);
        Assert.Null(younger.Error);
        Assert.Equal(0, older.PreemptionCount);
        Assert.True(younger.PreemptionCount >= 1, "the younger request was never preempted (the test does not exercise the path)");
        Assert.Equal(Expected(older.PromptTokens, 12_000), older.OutputTokens);
        Assert.Equal(Expected(younger.PromptTokens, 12_000), younger.OutputTokens);
        // Streamed once: the pieces concatenate to the served text exactly.
        Assert.Equal(older.OutputTokens, streamed[0]);
        Assert.Equal(younger.OutputTokens, streamed[1]);
        Assert.Equal(model.Tokenizer.Decode(younger.OutputTokens.ToList()), model.Tokenizer.Decode(streamed[1]));
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>Sampled requests (a seed, temperature 1.0, a repetition penalty over their output) preempted while they wait to
    /// grow serve and stream exactly what each serves alone: the recompute draws nothing, so the sampler's random stream and
    /// its penalty history go on as they would have.</summary>
    [Fact]
    public async Task ASampledRequestPreemptedToGrowServesWhatItServesAlone()
    {
        List<int> olderAlone = await Alone(OpenEnded("older", 1, 12_000, Sampled(11)));
        List<int> youngerAlone = await Alone(OpenEnded("younger", 700, 12_000, Sampled(22)));

        var model = new UnifiedOnlyOracle { ContextLength = 65_536, DeviceRoomTokens = 16_384 };
        var older = OpenEnded("older", 1, 12_000, Sampled(11));
        var younger = OpenEnded("younger", 700, 12_000, Sampled(22));
        List<int>[] streamed = await RunTogether(model, older, younger);

        Assert.Null(older.Error);
        Assert.Null(younger.Error);
        Assert.True(younger.PreemptionCount >= 1, "the younger request was never preempted (the test does not exercise the path)");
        Assert.Equal(olderAlone, older.OutputTokens);
        Assert.Equal(youngerAlone, younger.OutputTokens);
        Assert.Equal(olderAlone, streamed[0]);
        Assert.Equal(youngerAlone, streamed[1]);
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>The same request preempted again and again (the youngest of three each time every running request waits to
    /// grow) serves and streams exactly what it serves alone, greedy and sampled.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ARequestPreemptedRepeatedlyToGrowServesWhatItServesAlone(bool sampled)
    {
        SamplingConfig? Config(int seed) => sampled ? Sampled(seed) : null;
        var alone = new[]
        {
            await Alone(OpenEnded("a", 1, 16_000, Config(11))),
            await Alone(OpenEnded("b", 400, 16_000, Config(22))),
            await Alone(OpenEnded("c", 700, 16_000, Config(33))),
        };
        var model = new UnifiedOnlyOracle { ContextLength = 65_536, DeviceRoomTokens = 20_480 };
        SequenceState[] requests = { OpenEnded("a", 1, 16_000, Config(11)), OpenEnded("b", 400, 16_000, Config(22)), OpenEnded("c", 700, 16_000, Config(33)) };
        List<int>[] streamed = await RunTogether(model, requests);

        var last = new Dictionary<string, int>();
        var events = new List<string>();
        for (int i = 0; i < model.Reservations.Count; i++)
        {
            var (id, reserve) = model.Reservations[i];
            if (!last.TryGetValue(id, out int prev) || prev != reserve) events.Add($"{i}:{id}={reserve}");
            last[id] = reserve;
        }
        string trace = string.Join(" ", events) + " released: " + string.Join(",", model.Released);
        Assert.True(requests[2].PreemptionCount >= 2,
            $"the youngest was preempted {requests[2].PreemptionCount} time(s) (a {requests[0].PreemptionCount}, b {requests[1].PreemptionCount}): {trace}");
        Assert.Equal(0, requests[0].PreemptionCount);
        for (int i = 0; i < requests.Length; i++)
        {
            Assert.Null(requests[i].Error);
            Assert.Equal(alone[i], requests[i].OutputTokens);
            Assert.Equal(alone[i], streamed[i]);
        }
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>A request that can never fit - its prompt and the tokens it generated need a slot larger than the device holds
    /// with no other request beside it - ends with an error that names the limit it hit and the numbers. Before that it
    /// grows only as far as its steps need when the device has no room for its next share.</summary>
    [Fact]
    public async Task ARequestThatCanNeverFitFailsWithTheLimitNamed()
    {
        var model = new UnifiedOnlyOracle { ContextLength = 65_536, DeviceRoomTokens = 9_000 };
        var request = OpenEnded("never", 1, 12_000);
        List<int>[] streamed = await RunTogether(model, request);

        Assert.NotNull(request.Error);
        Assert.IsAssignableFrom<SequenceRoomExhaustedException>(request.Error);
        string message = request.Error!.Message;
        // 8,192 tokens of slot: the prompt and 8,168 output tokens; the next step needs 10,240, more than the 9,000 the device holds.
        Assert.Equal(8_192 - 24, request.OutputTokens.Count);
        Assert.Contains("its prompt (24 tokens) and the 8,168 tokens it generated need 8,193 rows: a slot of 10,240 tokens", message);
        Assert.Contains("the device holds 9,000 tokens of slots", message);
        Assert.Equal(Expected(request.PromptTokens, 8_168), request.OutputTokens);
        Assert.Equal(request.OutputTokens, streamed[0]);
        Assert.Empty(model.LiveSlots);
    }

    [Fact]
    public async Task ACancelledRequestReleasesItsState()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        var gate = new ManualResetEventSlim(false);
        model.BeforeForward = ids => { if (ids.Contains("long") && model.UnifiedForwards >= 3) gate.Wait(TimeSpan.FromSeconds(10)); };
        var request = Request("long", Tokens(24), maxNew: 64);
        var handle = engine.SubmitRequest(request);
        // Abort while the request decodes.
        await Task.Run(() => SpinWait.SpinUntil(() => model.UnifiedForwards >= 3, TimeSpan.FromSeconds(10)));
        engine.Abort("long");
        gate.Set();
        InferenceCompletion completion = await handle.Completion.WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        Assert.True(request.OutputTokens.Count < 64);
        Assert.Empty(model.LiveSlots);
        Assert.Contains("long", model.Released);
        Assert.NotNull(completion);
    }

    [Fact]
    public async Task AFailedForwardFailsItsRequestAndReleasesItsState()
    {
        // A failed forward fails the requests it carried and frees their state; the engine serves the next request.
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        model.FailFor = "bad";
        var bad = Request("bad", Tokens(12));
        await Assert.ThrowsAnyAsync<Exception>(() => engine.SubmitRequest(bad).Completion.WaitAsync(TimeSpan.FromSeconds(20)));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
        Assert.NotNull(bad.Error);
        Assert.Contains("bad", model.Released);
        Assert.Empty(model.LiveSlots);

        var good = Request("good", Tokens(18, 50));
        await Run(engine, good);
        Assert.Equal(Expected(good.PromptTokens, 8), good.OutputTokens);
        Assert.Empty(model.LiveSlots);
    }

    [Fact]
    public async Task AStateLostBeforeItsFirstStepIsForwardedAgainOnItsSlot()
    {
        // A store that hands back fewer tokens than the request computed (its reused state was reclaimed between
        // admission and the first step) has the lost tail forwarded again on the request's own slot, never on a primary.
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration());
        var first = Request("turn-1", Tokens(40));
        await Run(engine, first);
        var prompt = first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens).Concat(new[] { 7, 8, 9 }).ToList();
        model.LoseNextMaterializedState = true;
        var second = Request("turn-2", prompt);
        await Run(engine, second);
        Assert.Equal(Expected(prompt, 8), second.OutputTokens);
        Assert.Equal(0, model.PrimaryForwards);
        Assert.Empty(model.LiveSlots);
    }

    [Fact]
    public async Task TheHostServesAModelWithOnlyTheUnifiedContract()
    {
        UnifiedOnlyHostModel loaded = null;
        using var lifecycle = new ModelLifecycleService(NullLogger.Instance,
            (path, backend, tp, draft) => loaded = new UnifiedOnlyHostModel(path));
        using var host = new InferenceEngineHost(lifecycle, NullLogger.Instance) { SchedulerConfigOverride = Configuration(false) };
        lifecycle.LoadModel(WriteMinimalGguf("unified.gguf"), null, "cpu");
        Assert.False(loaded.SupportsKVStateSnapshot);
        Assert.IsNotAssignableFrom<IBatchedPagedModel>(loaded);

        InferenceEngine engine = host.TryGetEngine();
        Assert.NotNull(engine);   // before D01 the host refused it (no snapshot, no IBatchedPagedModel)
        Assert.Same(loaded, engine.Model);
        var request = Request("hosted", Tokens(30));
        await Run(engine, request);
        Assert.Equal(Expected(request.PromptTokens, 8), request.OutputTokens);
        Assert.Empty(loaded.Store.LiveSlots);
    }

    private string WriteMinimalGguf(string name)
    {
        string path = Path.Combine(_dir, name);
        using var bw = new BinaryWriter(File.Create(path));
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write(0UL);
        bw.Write(0UL);
        bw.Write(new byte[8]);
        return path;
    }

    /// <summary>A <see cref="ModelBase"/> that serves only through the unified contract (an <see cref="UnifiedOnlyOracle"/>'s
    /// slots): what a new family would implement to be served by the host.</summary>
    private sealed class UnifiedOnlyHostModel : ModelBase, IUnifiedBatchModel
    {
        internal readonly UnifiedOnlyOracle Store = new();

        public UnifiedOnlyHostModel(string ggufPath) : base(ggufPath, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = "unified-only", NumLayers = 1, VocabSize = OracleModel.DefaultVocab };
            _maxContextLength = Store.MaxContextLength;
            Tokenizer = new OracleTokenizer(OracleModel.DefaultVocab);
        }
        protected override float[] ForwardCore(int[] tokens) => throw new NotSupportedException("no primary cache");
        protected override void ResetKVCacheCore() { }

        public bool SupportsUnifiedBatching => true;
        public int EnsureSequenceSlot(string requestId, int reserveTokens) => Store.EnsureSequenceSlot(requestId, reserveTokens);
        public bool TryForwardUnified(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, float[][] lastRowLogits,
            float[][]? features = null) => Store.TryForwardUnified(requestIds, tokens, starts, lastRowLogits, features);
        public float[] ForwardUnifiedMedia(string requestId, int[] tokens, int start) => Store.ForwardUnifiedMedia(requestId, tokens, start);
        public bool HasSequenceState(string requestId) => Store.HasSequenceState(requestId);
        public bool TryRewindSequenceState(string requestId, int tokens) => Store.TryRewindSequenceState(requestId, tokens);
        public void ReleaseSequenceState(string requestId) => Store.ReleaseSequenceState(requestId);
    }
}

/// <summary>
/// A model that implements only the unified execution contract: <see cref="IUnifiedBatchModel"/> over per-request slots (each
/// an <see cref="OracleCache"/>: a hash chain whose greedy tokens any wrong reuse changes), its <see cref="ISequenceStateStore"/>,
/// and the reuse capability (<see cref="IPrefixCacheModel"/>: a finished slot donated, a donated or copied slot cloned or
/// re-keyed into a new request's slot). No primary cache, no <see cref="IBatchedPagedModel"/>, no KV snapshots.
/// </summary>
internal sealed class UnifiedOnlyOracle : IModelArchitecture, IUnifiedBatchModel, IPrefixCacheModel
{
    private readonly bool _unified;
    private readonly Dictionary<string, OracleCache> _slots = new(StringComparer.Ordinal);
    private readonly Dictionary<string, OracleCache> _retained = new(StringComparer.Ordinal);

    internal UnifiedOnlyOracle(bool unified = true)
    {
        _unified = unified;
        Config = new ModelConfig { VocabSize = OracleModel.DefaultVocab, Architecture = "unified-only-oracle" };
        Tokenizer = new OracleTokenizer(OracleModel.DefaultVocab);
    }

    internal IReadOnlyCollection<string> LiveSlots => _slots.Keys.ToArray();
    internal List<string> Released { get; } = new();
    internal int UnifiedForwards;
    internal int PrimaryForwards;
    internal int MaxRequestsInOneForward;
    internal int Donations;
    internal int Materializations;
    internal string? FailFor;
    internal bool LoseNextMaterializedState;
    internal Action<IReadOnlyList<string>>? BeforeForward;
    internal bool RowIO;
    internal bool PrefillWithoutLogits;
    internal bool DeclineRowIO;
    internal List<int> LogitlessEnds { get; } = new();
    internal List<int> ScoredEnds { get; } = new();
    /// <summary>Runs on the engine thread after a request's state was released (a finished request's last step).</summary>
    internal Action<string>? AfterRelease;

    // ------------------------------------------------------------------ IModelArchitecture (no primary cache)

    public ModelConfig Config { get; }
    public ITokenizer Tokenizer { get; }
    public IMultimodalInjector MultimodalInjector => null!;
    public IBackendExecutionPlan ExecutionPlan => null!;
    /// <summary>The model context (<see cref="MaxContextLength"/>); the engine sizes its default KV block pool to one of them,
    /// and tests of open-ended requests need more than the default.</summary>
    internal int ContextLength = 4096;
    public int MaxContextLength => ContextLength;
    public string KVStateFingerprint => "unified-only-oracle|v1";
    public bool SupportsKVCacheTruncation => true;

    public float[] Forward(int[] tokens)
    {
        PrimaryForwards++;
        throw new NotSupportedException("A unified-only model has no primary cache.");
    }

    public void ResetKVCache() { }
    public void TruncateKVCache(int tokenCount) => throw new NotSupportedException("A unified-only model has no primary cache.");
    public bool TryTruncateKVCache(int tokenCount) => false;
    public void Dispose() { }

    // ------------------------------------------------------------------ IUnifiedBatchModel + ISequenceStateStore

    public bool SupportsUnifiedBatching => _unified;

    public int EnsureSequenceSlot(string requestId, int reserveTokens)
    {
        Reservations.Add((requestId, reserveTokens));
        if (DeviceRoomTokens is int room && reserveTokens > _granted.GetValueOrDefault(requestId))
        {
            // A device that holds `room` tokens of slots in all: a slot made or grown past it waits beside other slots
            // (they will give room back), and alone fails: no request can give it room.
            long others = _granted.Where(g => g.Key != requestId && _slots.ContainsKey(g.Key)).Sum(g => (long)g.Value);
            if (others + reserveTokens > room)
            {
                if (others > 0)
                {
                    RunningWaits++;
                    throw new SequenceSlotUnavailableException(
                        $"no room for {requestId}'s {reserveTokens:N0}-token slot beside {others:N0} tokens of others (fixture)");
                }
                RoomRefusals++;
                throw new SequenceRoomExhaustedException(
                    $"the device holds {room:N0} tokens of slots, and {requestId}'s needs {reserveTokens:N0} (fixture).");
            }
        }
        if (!_slots.TryGetValue(requestId, out OracleCache? slot))
            _slots[requestId] = slot = new OracleCache();
        else if (!_prepared.Contains(requestId) && AdoptedSlotWaits?.Invoke(requestId) == true)
        {
            // A slot adopted at admission whose growth to the request's reservation finds no room: the request waits, as
            // StandardDecoderModel.EnsureRoomForGrowth makes it.
            AdoptedWaits++;
            throw new SequenceSlotUnavailableException($"no room to grow {requestId}'s adopted slot (fixture)");
        }
        else if (_prepared.Contains(requestId) && _granted.TryGetValue(requestId, out int held) && reserveTokens > held
                 && RunningGrowthWaits?.Invoke(requestId) == true)
        {
            // A running request's slot growing to a larger reservation finds no room beside the others: it waits (or takes a
            // younger request's room), as StandardDecoderModel.EnsureRoomForGrowth makes it.
            RunningWaits++;
            throw new SequenceSlotUnavailableException($"no room to grow {requestId}'s slot to {reserveTokens} (fixture)");
        }
        _granted[requestId] = Math.Max(reserveTokens, _granted.GetValueOrDefault(requestId));
        _prepared.Add(requestId);
        return slot.Length;
    }

    /// <summary>Every reservation a step asked for, in order (request, reserve tokens).</summary>
    internal List<(string Id, int Reserve)> Reservations { get; } = new();

    /// <summary>The largest reservation each request's slot holds.</summary>
    private readonly Dictionary<string, int> _granted = new(StringComparer.Ordinal);

    /// <summary>Whether a running request's slot has no room to grow past what it holds (asked when it would grow).</summary>
    internal Func<string, bool>? RunningGrowthWaits;

    /// <summary>Running requests' growths that found no room (<see cref="RunningGrowthWaits"/>, <see cref="DeviceRoomTokens"/>).</summary>
    internal int RunningWaits;

    /// <summary>Tokens of requests' slots the device holds in all (null: unlimited): a slot made or grown past it waits beside other
    /// requests' slots (<see cref="SequenceSlotUnavailableException"/>) and alone is refused
    /// (<see cref="SequenceRoomExhaustedException"/>).</summary>
    internal int? DeviceRoomTokens;

    /// <summary>Slots refused with no other slot beside them (<see cref="DeviceRoomTokens"/>).</summary>
    internal int RoomRefusals;

    private readonly HashSet<string> _prepared = new(StringComparer.Ordinal);

    /// <summary>Whether a request's slot adopted at admission (a materialized prefix) has no room to grow before its first step.</summary>
    internal Func<string, bool>? AdoptedSlotWaits;

    /// <summary>Adopted slots that waited (<see cref="AdoptedSlotWaits"/>).</summary>
    internal int AdoptedWaits;

    public bool HasSequenceState(string requestId) => requestId != null && _slots.ContainsKey(requestId);

    public bool TryRewindSequenceState(string requestId, int tokens)
    {
        if (!_slots.TryGetValue(requestId, out OracleCache? slot) || tokens < 0 || tokens > slot.Length) return false;
        slot.TruncateTo(tokens, corrupt: false);
        return true;
    }

    public void ReleaseSequenceState(string requestId)
    {
        Released.Add(requestId);
        _prepared.Remove(requestId);
        _granted.Remove(requestId);
        _slots.Remove(requestId);
        AfterRelease?.Invoke(requestId);
    }

    public bool TryForwardUnified(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, float[][] lastRowLogits,
        float[][]? features = null)
        => Forward(requestIds, tokens, starts, lastRowLogits, features, wantLogits: null);

    public bool SupportsUnifiedRowIO => RowIO;

    public bool SupportsUnifiedPrefillWithoutLogits => RowIO && PrefillWithoutLogits;

    public bool TryForwardUnifiedRows(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts,
        float[]?[] inputRows, bool[] wantLogits, float[][] lastRowLogits, float[]?[] lastHidden)
    {
        if (!RowIO || inputRows.Any(row => row != null) || lastHidden.Any(row => row != null)) return false;
        for (int s = 0; s < starts.Length; s++)
            if (!wantLogits[s]) LogitlessEnds.Add(starts[s] + tokens[s].Length);
        return !DeclineRowIO && Forward(requestIds, tokens, starts, lastRowLogits, features: null, wantLogits);
    }

    private bool Forward(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, float[][] lastRowLogits,
        float[][]? features, bool[]? wantLogits)
    {
        BeforeForward?.Invoke(requestIds);
        for (int s = 0; s < requestIds.Count; s++)
            if (!_slots.TryGetValue(requestIds[s], out OracleCache? slot) || slot.Length != starts[s]) return false;
        if (FailFor != null && requestIds.Contains(FailFor))
            throw new InvalidOperationException($"the fixture fails every forward of {FailFor}");
        UnifiedForwards++;
        MaxRequestsInOneForward = Math.Max(MaxRequestsInOneForward, requestIds.Count);
        if (tokens.Any(t => t.Length > 1) && tokens.Any(t => t.Length == 1)) ChunkBesideDecodeForwards++;
        for (int s = 0; s < requestIds.Count; s++)
        {
            OracleCache slot = _slots[requestIds[s]];
            foreach (int t in tokens[s]) slot.Append(t);
            slot.Flush();
            if (wantLogits == null || wantLogits[s])
            {
                lastRowLogits[s] = OracleHash.Logits(slot.State, Config.VocabSize);
                if (RowIO) ScoredEnds.Add(slot.Length);
            }
            if (features != null) features[s] = null!;
        }
        return true;
    }

    // ------------------------------------------------------------------ device greedy picks (off unless GreedyIds)

    /// <summary>Offers the device's greedy picks (all-greedy steps and greedy-rows steps), made here as the host's argmax over
    /// the suppressed tokens' -inf, so a step's tokens are those its requests draw from the logits.</summary>
    internal bool GreedyIds;
    internal bool GreedyPrefill;

    /// <summary>Each greedy forward: "all" for an all-greedy step, else the requests that took an id (in step order), then
    /// "|" and the suppressed tokens.</summary>
    internal List<string> GreedyForwards { get; } = new();

    /// <summary>Greedy forwards that carried a prompt chunk (more than one token of a request).</summary>
    internal int GreedyForwardsWithChunks;

    /// <summary>Forwards of a prompt chunk beside decode tokens.</summary>
    internal int ChunkBesideDecodeForwards;

    public bool SupportsUnifiedGreedyIds => GreedyIds;
    public bool SupportsUnifiedGreedyPrefill => GreedyIds && GreedyPrefill;
    public bool SupportsUnifiedGreedySuppression => GreedyIds;
    public bool SupportsUnifiedGreedyRows => GreedyIds;

    public bool TryForwardUnifiedGreedy(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, int[] nextTokens)
        => TryForwardUnifiedGreedy(requestIds, tokens, starts, nextTokens, Array.Empty<int>());

    public bool TryForwardUnifiedGreedy(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, int[] nextTokens,
        IReadOnlyList<int> suppressed)
    {
        var greedy = new bool[requestIds.Count];
        Array.Fill(greedy, true);
        if (!Greedy(requestIds, tokens, starts, greedy, nextTokens, new float[requestIds.Count][], suppressed)) return false;
        GreedyForwards.Add("all|" + string.Join(",", suppressed));
        return true;
    }

    public bool TryForwardUnifiedGreedyRows(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, bool[] greedy,
        int[] nextTokens, float[][] lastRowLogits, IReadOnlyList<int>? suppressed = null)
    {
        if (!Greedy(requestIds, tokens, starts, greedy, nextTokens, lastRowLogits, suppressed ?? Array.Empty<int>())) return false;
        GreedyForwards.Add(string.Join(",", requestIds.Where((_, s) => greedy[s])) + "|" + string.Join(",", suppressed ?? Array.Empty<int>()));
        return true;
    }

    private bool Greedy(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, bool[] greedy, int[] nextTokens,
        float[][] lastRowLogits, IReadOnlyList<int> suppressed)
    {
        if (!GreedyIds) return false;
        if (tokens.Any(t => t.Length != 1)) GreedyForwardsWithChunks++;
        var logits = new float[requestIds.Count][];
        if (!TryForwardUnified(requestIds, tokens, starts, logits)) return false;
        for (int s = 0; s < requestIds.Count; s++)
        {
            if (!greedy[s])
            {
                lastRowLogits[s] = logits[s];
                continue;
            }
            float[] row = logits[s];
            foreach (int id in suppressed) row[id] = float.NegativeInfinity;
            int best = 0;
            for (int v = 1; v < row.Length; v++)
                if (row[v] > row[best]) best = v;
            nextTokens[s] = best;
        }
        return true;
    }

    public float[] ForwardUnifiedMedia(string requestId, int[] tokens, int start)
    {
        var logits = new float[1][];
        if (!TryForwardUnified(new[] { requestId }, new[] { tokens }, new[] { start }, logits))
            throw new InvalidOperationException($"{requestId}: its slot does not continue at {start}");
        return logits[0];
    }

    // ------------------------------------------------------------------ IPrefixCacheModel (state reuse)

    public PrefixCacheCapabilities GetPrefixCacheCapabilities() => new()
    {
        Class = FamilyClass.S,
        NamespaceFingerprint = KVStateFingerprint,
        EndState = EndStateSupport.CopyAndDonate,
        CanCaptureCopy = true,
        PrimaryResident = false,
        MinRetainTokens = 8,
        Truncation = TruncationKind.Any,
        RewindCapTokens = int.MaxValue,
        Pages = PageSupport.None,
    };

    public void AttachPrefixCache(IPrefixPayloadSink sink) { }

    public bool CapturesUnboundRequests => true;

    public bool TryCaptureCopy(string requestId, string payloadKey, out PayloadFootprint footprint)
    {
        footprint = default;
        if (!_slots.TryGetValue(requestId, out OracleCache? slot) || _retained.ContainsKey(payloadKey)) return false;
        _retained[payloadKey] = slot.CopyHost();
        footprint = Measure(_retained[payloadKey]);
        return true;
    }

    public bool TryCaptureDonate(string requestId, string payloadKey, int length, out PayloadFootprint footprint)
    {
        footprint = default;
        if (!_slots.TryGetValue(requestId, out OracleCache? slot) || _retained.ContainsKey(payloadKey) || length <= 0 || length > slot.Length)
            return false;
        if (length < slot.Length) slot.TruncateTo(length, corrupt: false);
        _slots.Remove(requestId);
        _retained[payloadKey] = slot;
        Donations++;
        footprint = Measure(slot);
        return true;
    }

    public bool TryConvertPrimary(string payloadKey, int length, out PayloadFootprint footprint)
    {
        footprint = default;
        return false;
    }

    public bool TryMaterialize(in MaterializeRequest request)
    {
        if (!CanMaterialize(request.PayloadKey, request.PayloadTokens, request.TargetTokens)) return false;
        if (string.IsNullOrEmpty(request.TargetRequestId) || _slots.ContainsKey(request.TargetRequestId)) return false;
        OracleCache source = _retained[request.PayloadKey];
        OracleCache target;
        switch (request.Op)
        {
            case MaterializeOp.Clone:
                target = source.CopyHost();
                break;
            case MaterializeOp.Donate:
                _retained.Remove(request.PayloadKey);
                target = source;
                break;
            default:
                return false;
        }
        if (LoseNextMaterializedState)
        {
            // The state was reclaimed after admission: the request's slot comes back empty.
            LoseNextMaterializedState = false;
            target = new OracleCache();
        }
        _slots[request.TargetRequestId] = target;
        if (DeviceRoomTokens != null) _granted[request.TargetRequestId] = target.Length;   // (made at its request's admission)
        Materializations++;
        return true;
    }

    public bool TryReturnDonation(string requestId, string payloadKey)
    {
        if (!_slots.Remove(requestId, out OracleCache? slot) || _retained.ContainsKey(payloadKey)) return false;
        _retained[payloadKey] = slot;
        return true;
    }

    public bool CanMaterialize(string payloadKey, int payloadTokens, int targetTokens)
        => payloadKey != null && _retained.TryGetValue(payloadKey, out OracleCache? cache) && cache.Length == payloadTokens
           && targetTokens >= 0 && targetTokens <= payloadTokens;

    public void ReleasePayloads(ReadOnlySpan<string> payloadKeys, ReleaseReason reason)
    {
        foreach (string key in payloadKeys)
            if (key != null) _retained.Remove(key);
    }

    public PayloadFootprint MeasureEndState(string payloadKey)
        => payloadKey != null && _retained.TryGetValue(payloadKey, out OracleCache? cache) ? Measure(cache) : default;

    private static PayloadFootprint Measure(OracleCache cache)
        => new(cache.Length, cache.CapacityTokens, new ResourceVector { HostKv = 16L * cache.CapacityTokens }, cache.RopeDelta);

    public ResourceVector EstimateCloneBytes(string payloadKey, int targetTokens)
        => payloadKey != null && _retained.TryGetValue(payloadKey, out OracleCache? cache)
            ? new ResourceVector { HostKv = 16L * cache.CapacityTokens } : default;

    public bool TryCopyPagedToHolder(ReadOnlySpan<int> blockIds, int tokens, string requestId) => false;
    public bool TryExport(string payloadKey, Stream destination) => false;

    public bool TryImport(string payloadKey, int tokens, Stream source, out PayloadFootprint footprint)
    {
        footprint = default;
        return false;
    }

    public bool TryBeginImport(int tokens, out object? importTicket)
    {
        importTicket = null;
        return false;
    }

    public bool RunImportRead(object importTicket, Stream source) => false;

    public bool TryCommitImport(object importTicket, string payloadKey, out PayloadFootprint footprint)
    {
        footprint = default;
        return false;
    }

    public void AbortImport(object importTicket) { }
    public long QuerySpareBytes(ResourceClass cls) => -1;
}
