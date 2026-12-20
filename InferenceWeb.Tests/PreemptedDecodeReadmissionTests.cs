// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using InferenceWeb.Tests.PrefixCache.Fakes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

/// <summary>
/// A request preempted while it DECODES (the KV block pool ran out and an older request needed a block) is re-admitted and
/// serves exactly what it would have served without the preemption, and streams every token once. The engine frees its
/// blocks and its model state; on re-admission it must compute its prompt AND the tokens it had generated before drawing
/// the next one. The scheduler prefilled only the prompt: the next draw came from the prompt's last logits, so the request
/// started its answer over after the tokens it had already streamed (each of them streamed again), with a model state that
/// no longer held them.
/// </summary>
public sealed class PreemptedDecodeReadmissionTests
{
    private const int BlockSize = 8;

    /// <summary>Eight blocks of eight tokens: two 20-token prompts fit with room for both to start decoding; at their 33rd
    /// token the older one needs a fifth block that only the newer one's blocks can give.</summary>
    private static SchedulerConfig PoolOf(int blocks) => new()
    {
        BlockSize = BlockSize, NumBlocks = blocks, MaxNumBatchedTokens = 64, MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 16, SoloPrefillChunkSize = 64, EnablePrefixCaching = false, StopRepetition = false,
        DecodeQuantumTokens = 1,
    };

    private static SequenceState Request(string id, int prompt, int start, int maxNew)
        => new(id, Enumerable.Range(start, prompt).ToList(), maxNew, BlockSize, SamplingConfig.Greedy);

    /// <summary>The oracle's greedy tokens for a prompt: what any correct serving of it produces.</summary>
    private static List<int> Expected(IReadOnlyList<int> prompt, int count)
    {
        var cache = new OracleCache();
        foreach (int t in prompt) cache.Append(t);
        var output = new List<int>();
        for (int i = 0; i < count; i++)
        {
            int next = OracleHash.PeakToken(cache.State, OracleModel.DefaultVocab);
            output.Add(next);
            cache.Append(next);
        }
        return output;
    }

    private static async Task<List<int>> Streamed(InferenceRequestHandle handle)
    {
        var tokens = new List<int>();
        await foreach (int token in handle.Tokens.ReadAllAsync())
            tokens.Add(token);
        return tokens;
    }

    [Fact]
    public async Task ADecodingRequestPreemptedForBlocksServesAndStreamsExactlyWhatItWouldHave()
    {
        // The engine sizes its default pool to one model context: 64 tokens, eight blocks.
        var model = new UnifiedOnlyOracle { ContextLength = 64 };
        var forwards = new List<string>();
        model.BeforeForward = ids => forwards.Add(string.Join(",", ids));
        var gate = new ComputeGate();
        gate.Close();
        using var engine = new InferenceEngine(model, PoolOf(8), NullLogger.Instance) { ComputeGate = gate };
        var older = Request("older", 20, 1, 20);
        var newer = Request("newer", 20, 101, 20);
        InferenceRequestHandle a = engine.SubmitRequest(older), b = engine.SubmitRequest(newer);
        Task<List<int>> streamA = Streamed(a), streamB = Streamed(b);
        gate.Open();
        await Task.WhenAll(a.Completion, b.Completion).WaitAsync(TimeSpan.FromSeconds(20));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));

        Assert.True(newer.PreemptionCount > 0, "the pool never preempted the newer request (the test does not exercise the path): "
            + string.Join(" | ", forwards));
        Assert.True(older.PreemptionCount == 0, "the older request was preempted");
        Assert.Equal(Expected(older.PromptTokens, 20), older.OutputTokens);
        List<int> expected = Expected(newer.PromptTokens, 20), streamed = await streamB;
        Assert.True(expected.SequenceEqual(newer.OutputTokens) && expected.SequenceEqual(streamed),
            $"preempted after its decode began: expected [{string.Join(",", expected)}], served [{string.Join(",", newer.OutputTokens)}], "
            + $"streamed [{string.Join(",", streamed)}]");
        Assert.Equal(Expected(older.PromptTokens, 20), await streamA);
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>Sampled requests (a seed, temperature 1.0, a repetition penalty over their output) preempted, some more than
    /// once, serve and stream exactly what each serves alone: the recompute draws nothing, so the sampler's random stream
    /// and its penalty history continue as they would have.</summary>
    [Fact]
    public async Task SampledRequestsPreemptedRepeatedlyServeWhatTheyServeAlone()
    {
        static SamplingConfig Sampled(int seed) => new()
        {
            Temperature = 1.0f, TopK = 20, TopP = 0.95f, MinP = 0f, RepetitionPenalty = 1.1f, PenaltyLastN = 64, Seed = seed,
        };
        static SequenceState Sampling(string id, int start, int seed)
            => new(id, Enumerable.Range(start, 12).ToList(), 28, BlockSize, Sampled(seed));

        // Alone: a pool as large as the default for a 4,096-token model, nothing preempted.
        var solo = new Dictionary<string, List<int>>();
        foreach ((string id, int start, int seed) in new[] { ("a", 1, 11), ("b", 201, 22), ("c", 401, 33) })
        {
            var model = new UnifiedOnlyOracle();
            using var engine = new InferenceEngine(model, PoolOf(8), NullLogger.Instance);
            SequenceState alone = Sampling(id, start, seed);
            await engine.SubmitRequest(alone).Completion.WaitAsync(TimeSpan.FromSeconds(20));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));
            Assert.Equal(0, alone.PreemptionCount);
            solo[id] = alone.OutputTokens.ToList();
        }

        // Together in eight blocks: three 40-token requests need fifteen.
        var shared = new UnifiedOnlyOracle { ContextLength = 64 };
        var gate = new ComputeGate();
        gate.Close();
        using var together = new InferenceEngine(shared, PoolOf(8), NullLogger.Instance) { ComputeGate = gate };
        SequenceState[] requests = { Sampling("a", 1, 11), Sampling("b", 201, 22), Sampling("c", 401, 33) };
        InferenceRequestHandle[] handles = requests.Select(r => together.SubmitRequest(r)).ToArray();
        Task<List<int>>[] streams = handles.Select(Streamed).ToArray();
        gate.Open();
        await Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(TimeSpan.FromSeconds(20));
        await together.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(20));

        Assert.True(requests.Sum(r => r.PreemptionCount) >= 2, "the pool preempted fewer than two decoding requests");
        for (int i = 0; i < requests.Length; i++)
        {
            Assert.Null(requests[i].Error);
            Assert.Equal(solo[requests[i].RequestId], requests[i].OutputTokens);
            Assert.Equal(solo[requests[i].RequestId], await streams[i]);
        }
        Assert.Empty(shared.LiveSlots);
    }
}
