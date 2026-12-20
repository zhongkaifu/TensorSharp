// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

/// <summary>
/// How much K/V a request reserves (BatchExecutor.StepReservation): a request with an output limit reserves its prompt and
/// its whole budget before its first step, as before; a request without one (open-ended: no max_tokens from it or its host,
/// so its limit is only the window) reserves its prompt and a share of generation that grows as it generates, so requests
/// without a limit run side by side instead of each holding a whole context.
/// </summary>
public sealed class OpenEndedReservationTests
{
    private static SequenceState Request(int prompt, int maxNew, bool openEnded)
        => new("r", Enumerable.Range(1, prompt).ToList(), maxNew, 16, SamplingConfig.Greedy) { OpenEndedGeneration = openEnded };

    [Fact]
    public void ABoundedRequestReservesItsWholeBudgetUpFront()
    {
        SequenceState bounded = Request(3_400, 20_000, openEnded: false);
        Assert.Equal(23_400, BatchExecutor.StepReservation(bounded, 3_401, 1_048_576, 0));
        Assert.Equal(23_400, BatchExecutor.StepReservation(bounded, 20_000, 1_048_576, 0));
    }

    [Fact]
    public void AnOpenEndedRequestReservesAShareThatDoublesAsItGenerates()
    {
        const int prompt = 3_400, window = 1_048_576;
        SequenceState open = Request(prompt, window - prompt, openEnded: true);
        // The prompt and 4,096 tokens of generation, snapped to the 2,048-token step.
        Assert.Equal(8_192, BatchExecutor.StepReservation(open, prompt + 1, window, 0));
        Assert.Equal(8_192, BatchExecutor.StepReservation(open, prompt + 3_000, window, 0));
        // Past what it holds, the share doubles from where the generation is (within 512 tokens of a share takes the next:
        // 4,096 -> 8,192 -> 16,384), then grows by at most 32,768.
        Assert.Equal(8_192, BatchExecutor.StepReservation(open, prompt + 3_700, window, 0));
        Assert.Equal(12_288, BatchExecutor.StepReservation(open, prompt + 4_800, window, 0));
        Assert.Equal(20_480, BatchExecutor.StepReservation(open, prompt + 8_000, window, 0));
        Assert.Equal(RoundUp(prompt + 131_072), BatchExecutor.StepReservation(open, prompt + 100_000, window, 0));   // 64K + 32K + 32K
        // Never past the window.
        Assert.Equal(window, BatchExecutor.StepReservation(open, window, window, 0));
        // The operator's smaller generation cap (TS_KV_GENERATION_RESERVE_MAX) is the first share.
        Assert.Equal(6_144, BatchExecutor.StepReservation(open, prompt + 1, window, 1_024));
    }

    [Fact]
    public void TheShareGrowsALogarithmicNumberOfTimes()
    {
        var shares = new HashSet<long>();
        for (long generated = 0; generated < 200_000; generated += 97)
            shares.Add(BatchExecutor.OpenEndedGenerationReserve(generated, BatchExecutor.OpenEndedGenerationReserveTokens));
        // 4K, 8K, 16K, 32K, 64K, then +32K steps to 224K: 11 sizes for 200K tokens.
        Assert.True(shares.Count <= 11, $"{shares.Count} sizes: {string.Join(",", shares.OrderBy(x => x))}");
    }

    private static int RoundUp(long tokens) => (int)((tokens + BatchExecutor.CappedReservationStep - 1) / BatchExecutor.CappedReservationStep * BatchExecutor.CappedReservationStep);
}
