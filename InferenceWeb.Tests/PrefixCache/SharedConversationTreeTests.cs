// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests.PrefixCache;

/// <summary>Where conversations share their states (<see cref="IsolationMode.Shared"/>): what a request finds of the others' in the
/// tree, and what of it stays there.</summary>
public sealed class SharedConversationTreeTests
{
    private static readonly int[] s_document = Tk.Seq(1, 300);

    // Qwen4: a state serves where it was saved and nowhere else.
    private static PrefixTree Recurrent(EndStateSupport support = EndStateSupport.CopyAndDonate, bool branches = false) =>
        Tk.Tree(Tk.Caps(endState: support, truncation: TruncationKind.None, pages: PageSupport.None), branchSnapshots: branches);

    private static MatchPlan Ask(PrefixTree t, int scope, int[] tokens, bool share = true) =>
        Tk.Plan(t, Tk.Req(Tk.Key(t, tokens), scope, anyScope: share));

    private static int[] With(int question, int count = 20) => Tk.Cat(s_document, Tk.Seq(1000 * question, count));

    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 300)]
    public void WhatAnotherConversationRead_ServesOnlyWhereTheyShare(bool share, int reused)
    {
        PrefixTree t = Recurrent();
        RadixNode text = Tk.Put(t, Tk.Key(t, With(1)), 300, Tk.Scope(t));
        MatchPlan plan = Ask(t, Tk.Scope(t), With(2), share);
        Assert.Equal(reused, plan.Length);
        Assert.Equal(share ? text : null, plan.PayloadNode);
        Tk.Valid(t);
    }

    /// <summary>The next turn of the conversation a state belongs to takes it. Another's request copies it, or goes without where the
    /// model keeps no copies: the conversation would have lost it.</summary>
    [Theory]
    [InlineData(EndStateSupport.CopyAndDonate, 300)]
    [InlineData(EndStateSupport.DonateOnly, 0)]
    public void AState_IsTakenByItsConversation_AndCopiedForAnother(EndStateSupport support, int copied)
    {
        PrefixTree t = Recurrent(support);
        int own = Tk.Scope(t), other = Tk.Scope(t);
        Tk.Put(t, Tk.Key(t, s_document), 300, own);
        MatchPlan next = Ask(t, own, With(1));
        Assert.Equal((300, MaterializeMode.DonateEndState), (next.Length, next.Mode));
        MatchPlan plan = Ask(t, other, With(2));
        Assert.Equal((copied, copied > 0 ? MaterializeMode.CloneEndState : MaterializeMode.None), (plan.Length, plan.Mode));
        Assert.Equal(copied > 0 ? SourceDecline.None : SourceDecline.DonateOnlyShared, plan.EndStateDecline);
    }

    [Fact]
    public void OfSeveralConversationsStates_TheLongestServes_AndOfOneLengthItsOwn()
    {
        PrefixTree t = Recurrent();
        int own = Tk.Scope(t);
        Tk.Put(t, Tk.Key(t, Tk.Cat(Tk.Seq(1, 200), Tk.Seq(5000, 9))), 200, Tk.Scope(t));
        RadixNode longest = Tk.Put(t, Tk.Key(t, With(1)), 300, Tk.Scope(t));
        Tk.Put(t, Tk.Key(t, Tk.Cat(Tk.Seq(1, 250), Tk.Seq(6000, 9))), 150, own);
        MatchPlan plan = Ask(t, own, With(2));
        Assert.Equal((300, longest), (plan.Length, plan.PayloadNode));
        Assert.Equal(150, Ask(t, own, With(2), share: false).Length);

        RadixNode mine = Tk.Put(t, Tk.Key(t, With(3)), 300, own);
        plan = Ask(t, own, With(2));
        Assert.Equal((mine, MaterializeMode.DonateEndState), (plan.PayloadNode, plan.Mode));
        Tk.Valid(t);
    }

    /// <summary>A model that rewinds needs no state at the text's end: it copies one from further on and goes back.</summary>
    [Fact]
    public void AStateThatRewinds_ServesAnotherConversationFromItsMiddle()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), branchSnapshots: true);
        RadixNode x = Tk.Put(t, Tk.Key(t, With(1, 10)), 310, Tk.Scope(t));
        MatchPlan plan = Ask(t, Tk.Scope(t), With(2));
        Assert.Equal((300, x), (plan.Length, plan.PayloadNode));
        // (Ten tokens back are few enough to take it, for its own conversation.)
        Assert.Equal((CandidateKind.TruncatedEndState, MaterializeMode.CloneEndState), (plan.Kind, plan.Mode));
        Assert.Equal(0, plan.BranchPosition);
        Assert.Equal(MaterializeMode.DonateEndState, Ask(t, x.ScopeIx, With(2)).Mode);
    }

    /// <summary>Every chat's turn begins with the same few tokens behind the system prompt. For those no other chat's state is copied, all
    /// of it, where the one at the system prompt's end serves; for a text it is. The chat's own state is taken, not copied, for one
    /// token already.</summary>
    [Theory]
    [InlineData(1, 200)]
    [InlineData(31, 200)]
    [InlineData(32, 232)]
    public void AFewTokensMore_AreNotWorthACopyOfAnothersState(int more, int reused)
    {
        CandidateKind kind = reused == 200 ? CandidateKind.EndState : CandidateKind.TruncatedEndState;
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None, rewindCap: int.MaxValue), minClone: 32);
        int[] turn = Tk.Cat(Tk.Seq(1, 200), Tk.Seq(700, more));
        KeyRope chat = Tk.Key(t, Tk.Cat(turn, Tk.Seq(1000, 10)));
        Tk.Put(t, chat, 200, 0, p: 200);
        RadixNode last = Tk.Put(t, chat, 210 + more, Tk.Scope(t), p: 200);
        KeyRope next = Tk.Key(t, Tk.Cat(turn, Tk.Seq(2000, 50)));
        MatchPlan plan = Tk.Plan(t, Tk.Req(next, Tk.Scope(t), p: 200, anyScope: true));
        Assert.Equal((reused, kind, MaterializeMode.CloneEndState), (plan.Length, plan.Kind, plan.Mode));
        Assert.Equal(kind == CandidateKind.EndState ? SourceDecline.CloneCost : SourceDecline.None, plan.TruncationDecline);
        plan = Tk.Plan(t, Tk.Req(next, last.ScopeIx, p: 200, anyScope: true));
        Assert.Equal((200 + more, MaterializeMode.DonateEndState), (plan.Length, plan.Mode));
        Tk.Valid(t);
    }

    /// <summary>What a longer copy is weighed against is what the request would start with, not a state too short to be copied: a repeated
    /// prompt of 42 tokens takes its conversation's state, cut back, though the one behind its system prompt of 16 tokens is there.</summary>
    [Fact]
    public void AStateTooShortToCopy_DoesNotStandAgainstALongerOne()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None, rewindCap: int.MaxValue), minClone: 32);
        KeyRope chat = Tk.Key(t, Tk.Seq(1, 60));
        Tk.Put(t, chat, 16, 0, p: 16);
        RadixNode last = Tk.Put(t, chat, 60, Tk.Scope(t), p: 16);
        MatchPlan plan = Tk.Plan(t, Tk.Req(Tk.Key(t, Tk.Cat(Tk.Seq(1, 42), Tk.Seq(2000, 5))), last.ScopeIx, p: 16));
        Assert.Equal((42, CandidateKind.TruncatedEndState, MaterializeMode.CloneEndState), (plan.Length, plan.Kind, plan.Mode));
        Assert.Equal(0, Tk.Plan(t, Tk.Req(Tk.Key(t, Tk.Cat(Tk.Seq(1, 31), Tk.Seq(2000, 5))), last.ScopeIx, p: 16)).Length);
        Tk.Valid(t);
    }

    /// <summary>Where a prompt leaves what another conversation computed is a place for a state only if the next one may read it.</summary>
    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 480)]
    public void WhereAPromptLeavesAnothers_CountsWhereTheyShare(bool share, int position)
    {
        PrefixTree t = Recurrent(branches: true);
        Tk.Put(t, Tk.Key(t, Tk.Seq(1, 600)), 600, Tk.Scope(t));
        MatchPlan plan = Ask(t, Tk.Scope(t), Tk.Cat(Tk.Seq(1, 500), Tk.Seq(9000, 50)), share);
        Assert.Equal((0, position), (plan.Length, plan.BranchPosition));
    }

    /// <summary>Each conversation about a text holds it on a path of its own, and the search follows so many. The one with the text's
    /// state is the shortest of them where every question begins with the same word, and it is followed all the same.</summary>
    [Fact]
    public void AmongManyConversationsAboutOneText_ItsStateIsFound()
    {
        PrefixTree t = Recurrent();
        int first = Tk.Scope(t);
        int[] What(int rest) => Tk.Cat(s_document, [999], Tk.Seq(2000 + 10 * rest, 9));
        KeyRope key = Tk.Key(t, What(0));
        RadixNode text = Tk.Put(t, key, 300, first, flags: NodeFlags.ForOthers);
        Tk.Put(t, key, 310, first);
        for (int i = 1; i <= MatchPlan.MaxSharedTrailEnds + 6; i++) Tk.Put(t, Tk.Key(t, What(i)), 310, Tk.Scope(t));
        MatchPlan plan = Ask(t, Tk.Scope(t), What(500));
        Assert.True(plan.SearchCapped);
        Assert.Equal((300, text), (plan.Length, plan.PayloadNode));
        Tk.Valid(t);
    }

    /// <summary>A model that rewinds goes on from the conversation that has most of the request, however long ago that was, though more of
    /// them hold the text than the search follows.</summary>
    [Fact]
    public void AmongManyConversationsAboutOneText_TheOneWithMostOfTheRequestServes()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None, rewindCap: int.MaxValue));
        int[] question = Tk.Seq(500, 40);
        RadixNode most = Tk.Put(t, Tk.Key(t, Tk.Cat(s_document, question, Tk.Seq(600, 20))), 360, Tk.Scope(t));
        for (int i = 1; i <= MatchPlan.MaxSharedTrailEnds + 6; i++) Tk.Put(t, Tk.Key(t, With(i, 10)), 310, Tk.Scope(t));
        MatchPlan plan = Ask(t, Tk.Scope(t), Tk.Cat(s_document, question, Tk.Seq(700, 30)));
        Assert.True(plan.SearchCapped);
        Assert.Equal((340, most), (plan.Length, plan.PayloadNode));
        Tk.Valid(t);
    }

    /// <summary>What goes first when the cache is full: the prompts the conversation has gone on from, then the state saved for other
    /// questions about its text, then what conversations go on from. Once another started from the text's state it counts among
    /// these, by its last use.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ATextsState_StaysLongerThanWhatItsConversationWentOnFrom(bool read)
    {
        PrefixTree t = Recurrent();
        int own = Tk.Scope(t), other = Tk.Scope(t);
        KeyRope talk = Tk.Key(t, With(1, 200));
        RadixNode text = Tk.Put(t, talk, 288, own, flags: NodeFlags.ForOthers, host: 1);
        RadixNode first = Tk.Put(t, talk, 320, own, host: 1), second = Tk.Put(t, talk, 360, own, host: 1), last = Tk.Put(t, talk, 400, own, host: 1);
        RadixNode others = Tk.Put(t, Tk.Key(t, With(2)), 320, other, host: 1);
        Assert.Equal(new[] { EvictionTier.Breakpoint, EvictionTier.Ordinary, EvictionTier.Ordinary, EvictionTier.ScopeNewest, EvictionTier.ScopeNewest },
            new[] { text, first, second, last, others }.Select(t.TierOf));
        if (read)
        {
            MatchPlan plan = Ask(t, Tk.Scope(t), With(3));
            Assert.Same(text, plan.PayloadNode);
            LockReceipt receipt = t.Acquire(plan);
            t.NoteServesOthers(text);
            t.Release(ref receipt);
            Assert.Equal(EvictionTier.ScopeNewest, t.TierOf(text));
        }
        var evicted = new List<RadixNode>();
        for (int i = 0; i < 5; i++)
        {
            Assert.True(t.Evict(ResourceClass.HostKv, 1, ReleaseReason.Evicted, EvictionTier.PublicTop));
            evicted.Add(new[] { text, first, second, last, others }.Single(n => n.EndState is null && !evicted.Contains(n)));
            Tk.Valid(t);
        }
        Assert.Equal(read ? new[] { first, second, last, others, text } : new[] { first, second, text, last, others }, evicted);
    }

    /// <summary>What is kept over a shortage of memory for the prompts others are about to send: the states last read of those that serve
    /// them, not a retired conversation's, and each once.</summary>
    [Fact]
    public void TheStatesOthersStartFrom_AreCollectedByTheirLastUse()
    {
        PrefixTree t = Recurrent();
        RadixNode Text(int seed, NodeFlags flags, int scope) => Tk.Put(t, Tk.Key(t, Tk.Seq(1000 * seed, 40)), 30, scope, flags: flags);
        int gone = Tk.Scope(t);
        RadixNode a = Text(1, NodeFlags.ForOthers, Tk.Scope(t)), b = Text(2, NodeFlags.ForOthers, Tk.Scope(t)), c = Text(3, NodeFlags.None, Tk.Scope(t));
        Text(4, NodeFlags.None, Tk.Scope(t));
        LockReceipt held = t.AcquirePath(Text(5, NodeFlags.ForOthers, gone));
        Assert.True(t.RetireScope(t.Scopes[gone].Id));
        t.NoteServesOthers(c);
        List<RadixNode> Collect(int count, params RadixNode[] already)
        {
            var into = new List<RadixNode>(already);
            t.CollectForOthers(count, into);
            return into;
        }
        Assert.Equal(new[] { c, b }, Collect(2));
        Assert.Equal(new[] { c, b, a }, Collect(9));
        Assert.Equal(new[] { b, c, a }, Collect(2, b));
        Assert.Empty(Collect(0));
        LockReceipt read = t.Acquire(Ask(t, a.ScopeIx, Tk.Seq(1000, 40)));
        t.Release(ref read);
        Assert.Equal(new[] { a }, Collect(1));
        t.Release(ref held);
        Tk.Valid(t);
    }
}
