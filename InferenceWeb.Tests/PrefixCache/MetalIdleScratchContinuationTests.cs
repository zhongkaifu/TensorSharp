// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests.PrefixCache;

public sealed class MetalIdleScratchContinuationTests
{
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("qwen4exp")]
    [InlineData("gemma4")]
    public async Task IdleUnownedSlotGoesBeforeTheConversationOnEveryTurn(string family)
    {
        string dir = Directory.CreateTempSubdirectory("ts-prefix-metal-").FullName;
        try
        {
            string file = Path.Combine(dir, family + ".gguf");
            if (family == "qwen4exp") Qwen4ExpSyntheticModelBuilder.Write(file, indexerTopK: 64, qsa: true);
            else new Gemma4DenseSyntheticModelBuilder().Write(file);
            using var model = (StandardDecoderModel)ModelBase.Create(file, BackendType.GgmlMetal);
            using var cold = (StandardDecoderModel)ModelBase.Create(file, BackendType.GgmlMetal);
            using var warmEngine = Engine(model, true);
            using var coldEngine = Engine(cold, false);
            using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(2));
            cold.HostMemorySpareForTests = () => long.MaxValue;
            // Raise only the scheduler's memory-pressure signal. The native Metal forwards,
            // allocation of the unrelated idle slot and actual reuse all run unmocked.
            bool pressure = false;
            model.HostMemorySpareForTests =
                () => pressure && model.PooledCapacitiesForTests.Length > 0 ? -(1L << 30) : long.MaxValue;
            int[] prompt = Enumerable.Range(1, 72).ToArray();
            int previousPrompt = 0;
            for (int turn = 0; turn < 8; turn++)
            {
                if (turn != 0)
                {
                    lock (model.GpuComputeLock)
                    {
                        var state = (IUnifiedBatchModel)model;
                        Assert.Equal(0, state.EnsureSequenceSlot("unrelated", 64, 64));
                        state.ReleaseSequenceState("unrelated");
                        Assert.NotEmpty(model.PooledCapacitiesForTests);
                        pressure = true;
                    }
                }

                var warm = Turn($"warm-{turn}", prompt);
                var fresh = Turn($"cold-{turn}", prompt);
                InferenceCompletion result = await Run(warmEngine, warm, timeout.Token);
                await Run(coldEngine, fresh, timeout.Token);
                Assert.Equal(fresh.OutputTokens, warm.OutputTokens);
                if (turn != 0)
                    Assert.True(result.PrefixCacheReusedTokens >= previousPrompt,
                        $"{family} turn {turn + 1}: reused {result.PrefixCacheReusedTokens}/{prompt.Length} tokens, " +
                        $"less than the prior prompt of {previousPrompt}");
                pressure = false;
                previousPrompt = prompt.Length;
                prompt = prompt.Concat(warm.OutputTokens).Concat(Enumerable.Repeat(81 + turn, 17)).ToArray();
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static InferenceEngine Engine(StandardDecoderModel model, bool cache) =>
        new(model, new SchedulerConfig
        {
            BlockSize = 16, NumBlocks = 128, MaxNumRunningSequences = 1,
            MaxNumBatchedTokens = 512, SoloPrefillChunkSize = 512,
            EnablePrefixCaching = cache, StopRepetition = false,
        }, NullLogger.Instance);

    private static SequenceState Turn(string id, int[] prompt) =>
        new(id, prompt, 2, 16, SamplingConfig.Greedy, cacheScope: "one-conversation")
        { PromptTailCheckpointOptional = true };

    private static async Task<InferenceCompletion> Run(InferenceEngine engine, SequenceState seq, CancellationToken token)
    {
        InferenceCompletion result = await engine.SubmitRequest(seq, token).Completion.WaitAsync(token);
        await engine.WhenStepSettledAsync().WaitAsync(token);
        return result;
    }
}
