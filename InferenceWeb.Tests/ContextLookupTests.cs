// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Prompt lookup over a request's own tokens: what it proposes and how long a match it reports.
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public class ContextLookupTests
{
    private static ContextLookup Of(params int[] tokens)
    {
        var lookup = new ContextLookup();
        foreach (int t in tokens) lookup.Append(t);
        return lookup;
    }

    [Fact]
    public void ProposesWhatFollowedTheLongestEarlierOccurrenceOfTheLastTokens()
    {
        // ... 1 2 3 4 [9 9] ... 7 2 3 4 [8 8] ... then the request ends with 1 2 3 and the anchor is 4.
        var lookup = Of(5, 1, 2, 3, 4, 9, 9, 6, 7, 2, 3, 4, 8, 8, 6, 1, 2, 3);
        var proposal = new List<int>();
        // "1 2 3 4" matched four tokens at the first occurrence, "2 3 4" three at the later one: the longer match wins.
        Assert.Equal(4, lookup.Propose(anchor: 4, maxTokens: 2, proposal));
        Assert.Equal(new[] { 9, 9 }, proposal);
    }

    [Fact]
    public void AmongEqualMatchesTheMostRecentOneIsProposed()
    {
        // "1 2 3" occurred twice, each time after another token than the one before it now: two matches of three.
        var lookup = Of(9, 1, 2, 3, 50, 8, 1, 2, 3, 60, 7, 1, 2);
        var proposal = new List<int>();
        Assert.Equal(3, lookup.Propose(3, 4, proposal));
        Assert.Equal(new[] { 60, 7, 1, 2 }, proposal);
    }

    [Fact]
    public void FewerThanThreeMatchingTokensProposeNothing()
    {
        var lookup = Of(1, 2, 9, 9, 9, 7, 2);
        var proposal = new List<int>();
        // "2 9" occurred, but only two tokens match ("7 2 9" against "1 2 9").
        Assert.Equal(0, lookup.Propose(9, 4, proposal));
        Assert.Empty(proposal);
        Assert.Equal(0, new ContextLookup().Propose(1, 4, proposal));
    }

    [Fact]
    public void ARepeatedPhraseIsFollowedToTheEndOfTheIndexedTokens_AndTheMatchLengthSaturates()
    {
        int[] phrase = Enumerable.Range(100, 80).ToArray();
        var lookup = new ContextLookup();
        foreach (int t in phrase.Concat(phrase.Take(70))) lookup.Append(t);
        var proposal = new List<int>();
        // The request has copied 70 tokens of the phrase and is about to append the 71st.
        Assert.Equal(ContextLookup.MaxMatch, lookup.Propose(phrase[70], 15, proposal));
        Assert.Equal(phrase.Skip(71).Take(9), proposal.Take(9));
        // Only nine tokens of the phrase are left; what follows them in the context comes next.
        Assert.Equal(15, proposal.Count);
        Assert.Equal(phrase.Take(6), proposal.Skip(9));
    }

    [Fact]
    public void ACopyThatReachesTheEndOfTheTextGoesOnWithItself()
    {
        // A line of three tokens, repeated: the last occurrence lies one line back, and only two tokens follow it.
        var lookup = Of(9, 1, 2, 3, 1, 2, 3, 1, 2);
        var proposal = new List<int>();
        Assert.Equal(6, lookup.Propose(3, 10, proposal));
        Assert.Equal(new[] { 1, 2, 3, 1, 2, 3, 1, 2, 3, 1 }, proposal);
        // One token over and over: the occurrence before the last holds nothing but the anchor's.
        lookup = Of(8, 5, 5, 5, 5);
        proposal.Clear();
        Assert.Equal(4, lookup.Propose(5, 6, proposal));
        Assert.Equal(Enumerable.Repeat(5, 6), proposal);
        // What the list held before the proposal is not part of it.
        proposal.Clear();
        proposal.Add(77);
        Assert.Equal(4, lookup.Propose(5, 3, proposal));
        Assert.Equal(new[] { 77, 5, 5, 5 }, proposal);
    }

    [Fact]
    public void SyncAppendsWhatIsNewAndStartsOverWhenTheRequestWasRewound()
    {
        int[] tokens = { 1, 2, 3, 4, 5, 1, 2 };
        var lookup = new ContextLookup();
        lookup.Sync(5, i => tokens[i]);
        Assert.Equal(5, lookup.Count);
        lookup.Sync(7, i => tokens[i]);
        var proposal = new List<int>();
        Assert.Equal(3, lookup.Propose(3, 2, proposal));
        Assert.Equal(new[] { 4, 5 }, proposal);
        // Computed again from position 4 with other tokens: the index follows.
        int[] again = { 1, 2, 3, 4, 8, 8 };
        lookup.Sync(4, i => again[i]);
        Assert.Equal(4, lookup.Count);
        lookup.Sync(6, i => again[i]);
        Assert.Equal(6, lookup.Count);
    }

    [Theory]
    [InlineData(3, 0)]
    [InlineData(4, 1)]
    [InlineData(7, 1)]
    [InlineData(8, 2)]
    [InlineData(15, 2)]
    [InlineData(16, 3)]
    [InlineData(31, 3)]
    [InlineData(32, 4)]
    [InlineData(64, 4)]
    public void MatchClass_DoublesWithTheMatchLength(int length, int expected)
        => Assert.Equal(expected, ContextLookup.MatchClass(length));
}
