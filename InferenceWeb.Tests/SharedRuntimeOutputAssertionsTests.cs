// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

/// <summary>Full-output parity for a greedy reference that retains its terminal EOS.
/// The engine counts that EOS but deliberately omits it from the consumer channel.</summary>
internal static class SharedRuntimeOutputAssertions
{
    internal static void AssertComplete(int[] expectedIncludingEos, bool stoppedAtEos,
        int[] actualStream, InferenceCompletion completion, string scenario)
    {
        int visibleLength = expectedIncludingEos.Length - (stoppedAtEos ? 1 : 0);
        int[] expectedStream = expectedIncludingEos.Take(visibleLength).ToArray();
        int firstDifference = Enumerable.Range(0, Math.Min(expectedStream.Length, actualStream.Length))
            .FirstOrDefault(i => expectedStream[i] != actualStream[i], -1);
        if (firstDifference < 0 && expectedStream.Length != actualStream.Length)
            firstDifference = Math.Min(expectedStream.Length, actualStream.Length);
        Assert.True(expectedStream.SequenceEqual(actualStream),
            $"{scenario}: full streamed output differs at token {firstDifference}; " +
            $"expected length={expectedStream.Length} [{string.Join(",", expectedStream)}], " +
            $"actual length={actualStream.Length} [{string.Join(",", actualStream)}]; " +
            $"completion={completion.Status}/{completion.FinishReason}, sampled={completion.OutputTokenCount}");

        SequenceStatus expectedStatus = stoppedAtEos ? SequenceStatus.FinishedStopped : SequenceStatus.FinishedLengthCapped;
        string expectedReason = stoppedAtEos ? "eos" : "max_tokens";
        Assert.True(completion.Status == expectedStatus && completion.FinishReason == expectedReason,
            $"{scenario}: expected {expectedStatus}/{expectedReason}, got {completion.Status}/{completion.FinishReason}");
        Assert.True(completion.OutputTokenCount == expectedIncludingEos.Length,
            $"{scenario}: expected {expectedIncludingEos.Length} sampled tokens (including terminal EOS), " +
            $"got {completion.OutputTokenCount}");
    }
}

public sealed class SharedRuntimeOutputAssertionsTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void ACommonPrefixCannotHideMissingOrExtraTokens(int actualLength)
    {
        int[] expected = { 41, 42, 43 };
        int[] actual = Enumerable.Range(41, actualLength).ToArray();
        var completion = Finished(SequenceStatus.FinishedLengthCapped, "max_tokens", expected.Length);
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() =>
            SharedRuntimeOutputAssertions.AssertComplete(expected, false, actual, completion, "length regression"));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TerminalEosIsCountedButNotStreamed(bool eosIsFirstToken)
    {
        int[] expected = eosIsFirstToken ? new[] { 2 } : new[] { 41, 2 };
        int[] actual = eosIsFirstToken ? Array.Empty<int>() : new[] { 41 };
        var completion = Finished(SequenceStatus.FinishedStopped, "eos", expected.Length);
        SharedRuntimeOutputAssertions.AssertComplete(expected, true, actual, completion, "EOS regression");
    }

    [Theory]
    [InlineData(SequenceStatus.FinishedAborted, "aborted", 3)]
    [InlineData(SequenceStatus.FinishedStopped, "repetition", 3)]
    [InlineData(SequenceStatus.FinishedLengthCapped, "max_tokens", 2)]
    public void CompletionMustExplainTheEntireOutput(SequenceStatus status, string reason, int count)
    {
        int[] expected = { 41, 42, 43 };
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() =>
            SharedRuntimeOutputAssertions.AssertComplete(expected, false, expected,
                Finished(status, reason, count), "completion regression"));
    }

    private static InferenceCompletion Finished(SequenceStatus status, string reason, int count)
        => new() { Status = status, FinishReason = reason, OutputTokenCount = count };
}
