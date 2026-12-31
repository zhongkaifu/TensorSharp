// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests.PrefixCache;

public class PrefixTreeEvictionTests
{
    private const int B = Tk.B;

    [Fact]
    public void LeafFirst_TombstoneCascade_InternalEndStateDetach()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None));
        int s = Tk.Scope(t), other = Tk.Scope(t);
        KeyRope key = Tk.Key(t, Tk.Seq(1, 80));
        RadixNode mid = Tk.Put(t, key, 30, s, host: 100);
        RadixNode leaf = Tk.Put(t, key, 60, s, host: 200);
        Tk.Put(t, Tk.Key(t, Tk.Seq(500, 20)), 10, other, host: 1);   // newest leaf of `s` moves? no: other scope
        Tk.Put(t, Tk.Key(t, Tk.Seq(300, 80)), 5, s, host: 1);        // make `leaf` not the newest of s
        // Ordinary tier, oldest first: `mid`'s end state (internal → StateLru) is older than `leaf`.
        Assert.Equal(EvictionLists.ListId(LruKind.State, EvictionTier.Ordinary), mid.LruList);
        Assert.Equal(EvictionLists.ListId(LruKind.Leaf, EvictionTier.Ordinary), leaf.LruList);
        Assert.True(t.Evict(ResourceClass.HostKv, 50, ReleaseReason.Evicted, EvictionTier.Ordinary));
        Assert.Null(mid.EndState);                    // internal end state detached first (older)
        Assert.True(mid.InTree);                      // tombstone kept: it has a child
        Tk.Valid(t);
        // Evicting the leaf cascades through the payload-less tombstone.
        Assert.True(t.Evict(ResourceClass.HostKv, 150, ReleaseReason.Evicted, EvictionTier.Ordinary));
        Assert.False(leaf.InTree);
        Assert.False(mid.InTree);
        Assert.Equal(2, t.Reclaim.Count);
        Tk.Valid(t);
        // Nothing evictable left below ScopeNewest.
        Assert.False(t.Evict(ResourceClass.HostKv, 1000, ReleaseReason.Evicted, EvictionTier.Ordinary));
        Assert.True(t.Evict(ResourceClass.HostKv, 0, ReleaseReason.Evicted, EvictionTier.Ordinary));
    }

    [Fact]
    public void RetiredTier_IsEvictedFirst()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None));
        int s = Tk.Scope(t), gone = Tk.Scope(t);
        RadixNode ord = Tk.Put(t, Tk.Key(t, Tk.Seq(1, 20)), 10, s, host: 1);
        Tk.Put(t, Tk.Key(t, Tk.Seq(50, 20)), 10, s, host: 1);
        RadixNode retired = Tk.Put(t, Tk.Key(t, Tk.Seq(100, 20)), 10, gone, host: 1);
        LockReceipt path = t.AcquirePath(retired);       // a running request of the retired scope
        Assert.True(t.RetireScope(t.Scopes[gone].Id));
        Assert.True(retired.InTree);
        Assert.True((retired.Flags & NodeFlags.Retired) != 0);
        Assert.Equal(EvictionTier.Retired, t.TierOf(retired));
        Assert.Equal(EvictionLists.ListId(LruKind.State, EvictionTier.Retired), retired.LruList);
        Tk.Valid(t);
        Assert.True(t.Evict(ResourceClass.HostKv, 1, ReleaseReason.Evicted, EvictionTier.Ordinary));
        Assert.Null(retired.EndState);                   // the retired end state went first
        Assert.NotNull(ord.EndState);
        t.Release(ref path);
        Assert.False(retired.InTree);
        Tk.Valid(t);
    }

    [Fact]
    public void EvictionOrder_FollowsTiers()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), publicMax: 1);
        int s = Tk.Scope(t);
        RadixNode pubTop = Tk.Put(t, Tk.Key(t, Tk.Seq(1, 20)), 10, 0, p: 10, host: 1);
        RadixNode bp = Tk.Put(t, Tk.Key(t, Tk.Seq(100, 20)), 12, s, flags: NodeFlags.EndsAtBreakpoint, host: 1);
        RadixNode ord = Tk.Put(t, Tk.Key(t, Tk.Seq(200, 20)), 12, s, host: 1);
        RadixNode newest = Tk.Put(t, Tk.Key(t, Tk.Seq(300, 20)), 12, s, host: 1);
        var evicted = new List<RadixNode>();
        var all = new[] { pubTop, bp, ord, newest };
        for (int i = 0; i < 4; i++)
        {
            Assert.True(t.Evict(ResourceClass.HostKv, 1, ReleaseReason.Evicted, EvictionTier.PublicTop));
            evicted.Add(all.Single(n => !n.InTree && !evicted.Contains(n)));
            Tk.Valid(t);
        }
        Assert.Equal(new[] { ord, bp, newest, pubTop }, evicted);
        // A ceiling keeps higher tiers.
        PrefixTree t2 = Tk.Tree(Tk.Caps(pages: PageSupport.None));
        int s2 = Tk.Scope(t2);
        RadixNode keep = Tk.Put(t2, Tk.Key(t2, Tk.Seq(1, 20)), 12, s2, host: 1);
        Assert.False(t2.Evict(ResourceClass.HostKv, 1, ReleaseReason.Evicted, EvictionTier.Breakpoint));
        Assert.True(keep.InTree);
    }

    [Fact]
    public void PublicMax_LimitsTierPublicTop_AndTheCountSubCap()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), publicMax: 2);
        var boundaries = new List<RadixNode>();
        for (int i = 0; i < 4; i++)
            boundaries.Add(Tk.Put(t, Tk.Key(t, Tk.Seq(1000 * (i + 1), 20)), 10, 0, p: 10, host: 10));
        Assert.Equal(2, boundaries.Count(n => t.TierOf(n) == EvictionTier.PublicTop));
        Assert.Equal(EvictionTier.PublicTop, t.TierOf(boundaries[3]));
        Assert.Equal(EvictionTier.PublicTop, t.TierOf(boundaries[2]));
        Tk.Valid(t);
        // Touching an old boundary promotes it.
        MatchPlan plan = Tk.Plan(t, Tk.Req(Tk.Key(t, Tk.Seq(1000, 20)), Tk.Scope(t), p: 10));
        LockReceipt r = t.Acquire(plan);
        t.Release(ref r);
        Assert.Equal(EvictionTier.PublicTop, t.TierOf(boundaries[0]));
        Assert.NotEqual(EvictionTier.PublicTop, t.TierOf(boundaries[2]));
        Tk.Valid(t);
        // Count sub-cap: 4 public end states > PublicMax 2 → the two oldest go.
        Assert.True(t.EnforceCountSubCaps());
        Assert.Equal(2, t.PublicEndStateCount);
        Assert.True(boundaries[0].InTree);
        Assert.True(boundaries[3].InTree);
        Tk.Valid(t, new InvariantCheckContext(AfterEvictionTrigger: true));
    }

    /// <summary>Over the count of public states, the common ancestor of two branches goes first until it has served two requests;
    /// from then on the oldest branch that has served none goes in its place, and the ancestor again once every branch has.</summary>
    [Fact]
    public void AnAncestorThatKeepsServingOutlastsBranchesNobodyCameBackTo()
    {
        const int common = 10, whole = 16;
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), publicMax: 3);
        int[] Branch(int i) => Tk.Cat(Tk.Seq(1, common), Tk.Seq(1000 * i, 10));
        RadixNode Put(int i) => Tk.Put(t, Tk.Key(t, Branch(i)), whole, 0, p: whole, host: 1);
        int Resume(int i)
        {
            MatchPlan plan = Tk.Plan(t, Tk.Req(Tk.Key(t, Branch(i)), Tk.Scope(t), p: whole));
            LockReceipt r = t.Acquire(plan);
            t.Release(ref r);
            return plan.Length;
        }
        RadixNode ancestor = Tk.Put(t, Tk.Key(t, Branch(1)), common, 0, p: common, host: 1), one = Put(1);
        Assert.Equal(common, Resume(2));
        RadixNode two = Put(2);
        Assert.Equal(common, Resume(3));
        RadixNode three = Put(3);
        Assert.Equal(2, ancestor.Served);
        Assert.True(t.EnforceCountSubCaps(three));
        Assert.True(one.EndState is null && ancestor.EndState is not null && two.EndState is not null && three.EndState is not null);
        Tk.Valid(t);
        Assert.Equal(common, Resume(4));
        RadixNode four = Put(4);
        Assert.True(t.EnforceCountSubCaps(four));
        Assert.True(two.EndState is null && ancestor.EndState is not null && three.EndState is not null && four.EndState is not null);
        // Every branch is asked for again: now the ancestor is the one to give up.
        Assert.Equal((whole, whole), (Resume(3), Resume(4)));
        RadixNode five = Put(5);
        Assert.True(t.EnforceCountSubCaps(five));
        Assert.True(ancestor.EndState is null && three.EndState is not null && four.EndState is not null && five.EndState is not null);
        Tk.Valid(t);
    }

    /// <summary>An eviction pass reads every class's spare bytes once, through the all-classes query, and evicts as it did
    /// asking each class: every class's cap had asked the model twice a pass, a device query each on CUDA.</summary>
    [Fact]
    public void EvictionPassReadsTheSpareBytesOnce()
    {
        int all = 0, single = 0;
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None),
                               optionCap: new ResourceVector { HostKv = 500, DeviceKv = 500, StateSnapshot = 500, NativeSlot = 500 },
                               spare: _ => { single++; return 400; }, allSpare: perClass => { all++; Array.Fill(perClass, 400L); });
        int s = Tk.Scope(t);
        RadixNode a = Tk.Put(t, Tk.Key(t, Tk.Seq(1, 20)), 10, s, host: 300);
        RadixNode b = Tk.Put(t, Tk.Key(t, Tk.Seq(100, 20)), 10, s, host: 300);   // 600 cached over the 500 cap
        all = single = 0;
        Assert.True(t.EnforceCaps(EvictionTier.PublicTop));
        Assert.Equal((1, 0), (all, single));
        Assert.False(a.InTree);                       // the older one
        Assert.True(b.InTree);
        all = single = 0;
        t.RelieveMemoryPressure(PressureLevel.Moderate);
        Assert.Equal((1, 0), (all, single));
        Tk.Valid(t);
    }

    [Fact]
    public void ScopeQuota_AndScopedCountSubCap()
    {
        long spare = 400;
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), scopedMax: 2, optionCap: new ResourceVector { HostKv = 400, DeviceKv = 400, StateSnapshot = 400, NativeSlot = 400 },
                               spare: c => spare);
        int s = Tk.Scope(t);
        t.RefreshBudgets();
        Assert.Equal(1600 / 4, t.ScopeQuota);
        RadixNode a = Tk.Put(t, Tk.Key(t, Tk.Seq(1, 20)), 10, s, host: 100);
        Assert.Equal(EvictionTier.ScopeNewest, t.TierOf(a));
        RadixNode b = Tk.Put(t, Tk.Key(t, Tk.Seq(100, 20)), 10, s, host: 350);   // scope bytes 450 > quota 400
        Assert.Equal(EvictionTier.Ordinary, t.TierOf(b));
        Tk.Valid(t);
        RadixNode c = Tk.Put(t, Tk.Key(t, Tk.Seq(200, 20)), 10, s, host: 1);
        Assert.Equal(3, t.ScopedEndStateCount);
        Assert.True(t.EnforceCountSubCaps());
        Assert.Equal(2, t.ScopedEndStateCount);
        Assert.False(a.InTree);                       // the oldest in the category
        // An idle scope loses ScopeNewest protection.
        long now = 0;
        PrefixTree idle = Tk.Tree(Tk.Caps(pages: PageSupport.None), clock: () => now);
        int si = Tk.Scope(idle);
        idle.NoteRequests(si, 1, 0);
        RadixNode leaf = Tk.Put(idle, Tk.Key(idle, Tk.Seq(1, 20)), 10, si);
        idle.NoteRequests(si, -1, 0);
        Assert.Equal(EvictionTier.ScopeNewest, idle.TierOf(leaf));
        now = 700_000;
        idle.RefreshScopeActivity();
        Assert.Equal(EvictionTier.Ordinary, idle.TierOf(leaf));
        Tk.Valid(idle);
        idle.NoteRequests(si, 0, 1);
        Assert.Equal(EvictionTier.ScopeNewest, idle.TierOf(leaf));
        Assert.Throws<InvalidOperationException>(() => idle.NoteRequests(si, -5, 0));
        idle.NoteRequests(0, 1, 1);                   // public: ignored
    }

    [Fact]
    public void LockedPinnedAndDonationPending_AreNeverEvicted()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None));
        int s = Tk.Scope(t), other = Tk.Scope(t);
        RadixNode locked = Tk.Put(t, Tk.Key(t, Tk.Seq(1, 20)), 10, s, host: 10);
        RadixNode pinned = Tk.Put(t, Tk.Key(t, Tk.Seq(100, 20)), 10, s, host: 10);
        RadixNode pending = Tk.Put(t, Tk.Key(t, Tk.Seq(200, 20)), 10, s, host: 10);
        Tk.Put(t, Tk.Key(t, Tk.Seq(300, 20)), 10, other, host: 1);
        LockReceipt r = t.AcquireState(locked);
        t.Pin(pinned);
        t.MarkDonationPending(pending);
        Assert.False(t.Evict(ResourceClass.HostKv, 1000, ReleaseReason.Evicted, EvictionTier.PublicTop));
        Assert.True(locked.InTree && pinned.InTree && pending.InTree);
        Assert.NotNull(locked.EndState);
        Assert.NotNull(pinned.EndState);
        Assert.NotNull(pending.EndState);
        Tk.Valid(t, new InvariantCheckContext(TransactionOpen: true));
        t.RelieveMemoryPressure(PressureLevel.Critical);
        Assert.True(locked.InTree && pinned.InTree && pending.InTree);
        // Commit consumes the donation without a release; cancel restores visibility.
        t.CommitDonation(pending);
        Assert.False(pending.InTree);
        Assert.Throws<InvalidOperationException>(() => t.CommitDonation(locked));
        t.CancelDonation(locked);                     // not pending: no-op
        t.Release(ref r);
        t.Unpin(pinned);
        Assert.Throws<InvalidOperationException>(() => t.Unpin(pinned));
        Assert.Throws<InvalidOperationException>(() => t.MarkDonationPending(t.Insert(Tk.Key(t, Tk.Seq(900, 20)), 10, s, 0, NodeFlags.None, null)));
        t.CollectIfEmpty(t.Insert(Tk.Key(t, Tk.Seq(900, 20)), 10, s, 0, NodeFlags.None, null));
        Assert.Throws<InvalidOperationException>(() => t.Pin(t.Root));
        Tk.Valid(t);
    }

    [Fact]
    public void E7_InternalPagesAreFreedOnlyWithTheLeaf()
    {
        var host = new FakePageHost(B);
        PrefixTree t = Tk.Tree(Tk.Caps(), host: host);
        int s = Tk.Scope(t);
        KeyRope key = Tk.Key(t, Tk.Seq(1, 80));
        RadixNode parent = t.Insert(key, 2 * B, s, 0, NodeFlags.None, null);
        t.AttachPages(parent, Tk.Pages(host, 2));
        RadixNode child = t.Insert(key, 4 * B, s, 0, NodeFlags.None, null);
        t.AttachPages(child, Tk.Pages(host, 2, first: 2));
        // Only leaves are in LeafLru: the parent's pages cannot be taken while the child exists.
        Assert.Equal(0, parent.LruList);
        Assert.True(t.Evict(ResourceClass.PoolPages, 1, ReleaseReason.Evicted, EvictionTier.PublicTop));
        Assert.False(child.InTree);
        Assert.Equal(2, parent.PageCount);            // untouched until it becomes a leaf
        Assert.Equal(2, host.TreeRefs);
        Assert.True(t.Evict(ResourceClass.PoolPages, 2, ReleaseReason.Evicted, EvictionTier.PublicTop));
        Assert.Equal(0, host.TreeRefs);
        Tk.Valid(t);
    }

    [Fact]
    public void PromptEndSplit_EvictsOutputPagesFirst()
    {
        var host = new FakePageHost(B);
        PrefixTree t = Tk.Tree(Tk.Caps(), host: host);
        int s = Tk.Scope(t), other = Tk.Scope(t);
        KeyRope key = Tk.Key(t, Tk.Seq(1, 80));
        // Finish: pages up to the prompt end (flagged PromptEnd) go in first, then the output pages.
        RadixNode prompt = t.Insert(key, 4 * B, s, 0, NodeFlags.PromptEnd, null);
        t.AttachPages(prompt, Tk.Pages(host, 4));
        RadixNode output = t.Insert(key, 6 * B, s, 0, NodeFlags.None, null);
        t.AttachPages(output, Tk.Pages(host, 2, first: 4));
        Tk.Put(t, Tk.Key(t, Tk.Seq(500, 20)), 10, other, host: 1);
        Assert.True((prompt.Flags & NodeFlags.PromptEnd) != 0);
        // Output is the deeper leaf: evicted first, the prompt pages survive for the next turn.
        t.RefreshBudgets();
        Assert.True(t.Evict(ResourceClass.PoolPages, 2, ReleaseReason.Evicted, EvictionTier.ScopeNewest));
        Assert.False(output.InTree);
        Assert.True(prompt.InTree);
        Assert.Equal(4, prompt.PageCount);
        Tk.Valid(t);
    }

    [Fact]
    public void ReclaimQueue_ReleasesOneBatchPerDrain()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None));
        int s = Tk.Scope(t);
        for (int i = 0; i < 5; i++)
            Tk.Put(t, Tk.Key(t, Tk.Seq(100 * (i + 1), 20)), 10, s, host: 10);
        Tk.Put(t, Tk.Key(t, Tk.Seq(9000, 20)), 10, Tk.Scope(t), host: 10);
        Assert.True(t.Evict(ResourceClass.HostKv, 40, ReleaseReason.Evicted, EvictionTier.ScopeNewest));
        Assert.Equal(4, t.Reclaim.Count);
        Assert.Equal(40, t.PendingReclaim.HostKv);
        Assert.Equal(10 * 6 - 40, t.Cached.HostKv);
        var calls = new List<(string[] Keys, ReleaseReason Reason)>();
        int released = t.DrainReclaimQueue((keys, reason) => calls.Add((keys.ToArray(), reason)));
        Assert.Equal(4, released);
        Assert.Single(calls);
        Assert.Equal(4, calls[0].Keys.Length);
        Assert.Equal(ReleaseReason.Evicted, calls[0].Reason);
        Assert.True(t.PendingReclaim.IsZero);
        Assert.Equal(0, t.DrainReclaimQueue((keys, reason) => calls.Add((keys.ToArray(), reason))));
        Assert.Single(calls);                          // an empty queue makes no call
        // Disposal takes precedence in a mixed batch; re-queuing does not double count a key.
        var q = new ReclaimQueue();
        Assert.True(q.Enqueue("pc:0:1", ReleaseReason.Duplicate, new ResourceVector { HostKv = 1 }));
        Assert.False(q.Enqueue("pc:0:1", ReleaseReason.Evicted, new ResourceVector { HostKv = 1 }));
        Assert.True(q.Enqueue("pc:0:2", ReleaseReason.Pressure, default));
        Assert.Throws<ArgumentException>(() => q.Enqueue("", ReleaseReason.Evicted, default));
        ReleaseReason seen = ReleaseReason.Reset;
        q.Drain((keys, reason) => seen = reason);
        Assert.Equal(ReleaseReason.Pressure, seen);
        Assert.Equal(1, q.DrainCalls);
        Assert.Equal(2, q.ReleasedKeys);
        Assert.Equal(0, q.Drain(null));
        q.Enqueue("pc:0:3", ReleaseReason.Evicted, default);
        Assert.Equal(1, q.Drain(null));                // a null sink drops the batch
        // A sink that throws still clears the queue.
        q.Enqueue("pc:0:4", ReleaseReason.Evicted, default);
        Assert.Throws<InvalidOperationException>(() => q.Drain((k, r) => throw new InvalidOperationException()));
        Assert.Equal(0, q.Count);
    }

    [Theory]
    [InlineData(ReleaseReason.Pressure)]
    [InlineData(ReleaseReason.Invalidated)]
    [InlineData(ReleaseReason.Reset)]
    public void ReclaimQueue_DisposalReasonSurvivesOrdinaryReleasesInEitherOrder(ReleaseReason disposal)
    {
        foreach (bool disposalFirst in new[] { false, true })
        {
            var q = new ReclaimQueue();
            q.Enqueue("pc:0:1", disposalFirst ? disposal : ReleaseReason.Evicted, new ResourceVector { HostKv = 10 });
            q.Enqueue("pc:0:2", disposalFirst ? ReleaseReason.Duplicate : disposal, new ResourceVector { HostKv = 20 });
            int calls = 0;
            q.Drain((keys, reason) =>
            {
                calls++;
                Assert.Equal(disposal, reason); // holders must be disposed instead of returned to the pool
                Assert.Equal(new[] { "pc:0:1", "pc:0:2" }, keys.ToArray());
            });
            Assert.Equal(1, calls);
            Assert.True(q.PendingReclaim.IsZero);

            // A completed pressure batch must not disable pooling in the next ordinary batch.
            q.Enqueue("pc:0:3", ReleaseReason.Evicted, default);
            q.Drain((keys, reason) => Assert.Equal(ReleaseReason.Evicted, reason));
        }
    }

    [Theory]
    [InlineData(ReleaseReason.Pressure)]
    [InlineData(ReleaseReason.Invalidated)]
    [InlineData(ReleaseReason.Reset)]
    public void ReclaimQueue_RepeatedKeyCanRequireDisposalWithoutDoubleCounting(ReleaseReason disposal)
    {
        var q = new ReclaimQueue();
        Assert.True(q.Enqueue("pc:0:1", ReleaseReason.Evicted, new ResourceVector { HostKv = 10 }));
        Assert.False(q.Enqueue("pc:0:1", disposal, new ResourceVector { HostKv = 10 }));
        Assert.Equal(1, q.Count);
        Assert.Equal(10, q.PendingReclaim.HostKv);
        q.Drain((keys, reason) =>
        {
            Assert.Equal(1, keys.Length);
            Assert.Equal(disposal, reason);
        });
    }

    [Fact]
    public void RelieveMemoryPressure_ModerateHalvesCritical_KeepsNewestPublicAndScopeLeaf()
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), publicMax: 2, optionCap: new ResourceVector { HostKv = 1000 });
        int a = Tk.Scope(t), b = Tk.Scope(t);
        RadixNode pub1 = Tk.Put(t, Tk.Key(t, Tk.Seq(1, 20)), 10, 0, p: 10, host: 100);
        RadixNode pub2 = Tk.Put(t, Tk.Key(t, Tk.Seq(100, 20)), 10, 0, p: 10, host: 100);
        RadixNode a1 = Tk.Put(t, Tk.Key(t, Tk.Seq(200, 20)), 10, a, host: 100, flags: NodeFlags.EndsAtBreakpoint);
        RadixNode a2 = Tk.Put(t, Tk.Key(t, Tk.Seq(300, 20)), 10, a, host: 200);
        t.NoteRequests(b, 1, 0);
        t.NoteRequests(b, -1, 0);
        RadixNode b1 = Tk.Put(t, Tk.Key(t, Tk.Seq(400, 20)), 10, b, host: 200);
        RadixNode b0 = Tk.Put(t, Tk.Key(t, Tk.Seq(500, 20)), 10, b, host: 150);
        RadixNode bNew = Tk.Put(t, Tk.Key(t, Tk.Seq(600, 20)), 10, b, host: 50);
        Assert.Equal(900, t.Cached.HostKv);
        // Moderate: HostKv to 50% of the 1000 cap (need 400), never above tier Breakpoint:
        // Ordinary b1 + b0 (350), then Breakpoint a1 (100).
        t.RelieveMemoryPressure(PressureLevel.Moderate);
        Assert.Equal(450, t.Cached.HostKv);
        Assert.False(b1.InTree || b0.InTree || a1.InTree);
        Assert.True(pub1.InTree && pub2.InTree && a2.InTree && bNew.InTree);
        Tk.Valid(t);
        // Critical: everything except the newest PublicTop node and the most recently used scope's newest leaf.
        t.RelieveMemoryPressure(PressureLevel.Critical);
        Assert.True(pub2.InTree);
        Assert.True(bNew.InTree);
        Assert.False(pub1.InTree);
        Assert.False(a2.InTree);
        Assert.Equal(2, t.NodeCount);
        Tk.Valid(t);
    }

    [Fact]
    public void EffectiveCaps_EnforceCaps()
    {
        long spare = 1000;
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None, subCap: new ResourceVector { DeviceKv = 700 }),
                               spare: c => c == ResourceClass.DeviceKv ? spare : -1, poolPagesCap: 10);
        int s = Tk.Scope(t);
        Assert.Equal(500, t.OptionCaps.DeviceKv);    // auto: half of the spare at construction
        Assert.Equal(500, t.EffectiveCap(ResourceClass.DeviceKv));
        Assert.Equal(long.MaxValue, t.EffectiveCap(ResourceClass.HostKv));
        Assert.Equal(10, t.EffectiveCap(ResourceClass.PoolPages));
        for (int i = 0; i < 6; i++)
            Tk.Put(t, Tk.Key(t, Tk.Seq(100 * (i + 1), 20)), 10, s, host: 0, payload: Tk.Holder(t, host: 0, device: 100));
        spare = 50;
        t.SetRunningReserve(new ResourceVector { DeviceKv = 30 });
        Assert.Equal(500, t.EffectiveCap(ResourceClass.DeviceKv));
        spare = 0;
        Assert.Equal(500, t.EffectiveCap(ResourceClass.DeviceKv));
        Assert.True(t.EnforceCaps(EvictionTier.ScopeNewest));
        Assert.True(t.Cached.DeviceKv <= t.EffectiveCap(ResourceClass.DeviceKv));
        Tk.Valid(t, new InvariantCheckContext(AfterEvictionTrigger: true));
        // Spare below the reserve clamps the cap to what is cached.
        spare = 10;
        t.SetRunningReserve(new ResourceVector { DeviceKv = 30 });
        Assert.Equal(500, t.EffectiveCap(ResourceClass.DeviceKv));
        // A locked payload cannot be evicted: the trigger reports failure.
        PrefixTree locked = Tk.Tree(Tk.Caps(pages: PageSupport.None), optionCap: new ResourceVector { HostKv = 10 });
        RadixNode big = Tk.Put(locked, Tk.Key(locked, Tk.Seq(1, 20)), 10, Tk.Scope(locked), host: 100);
        LockReceipt hold = locked.AcquireState(big);
        Assert.False(locked.EnforceCaps(EvictionTier.PublicTop));
        locked.Release(ref hold);
        Assert.True(locked.EnforceCaps(EvictionTier.PublicTop));
        // Option caps from RAM for HostKv.
        PrefixTree ram = new(new PrefixTreeOptions { Capabilities = Tk.Caps(), BlockSize = B, HostRamBytes = 4000 });
        Assert.Equal(2000, ram.OptionCaps.HostKv);
    }

    [Fact]
    public void CountSubCap_EvictsTheOldestAcrossLeafAndStateLists()
    {
        // Review addition: the count sub-cap victim is the oldest end state of the category across
        // both lists, not the head of whichever list happens to be scanned last (DEC-20).
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), scopedMax: 2);
        int s = Tk.Scope(t), other = Tk.Scope(t);
        KeyRope key = Tk.Key(t, Tk.Seq(1, 80));
        RadixNode mid = Tk.Put(t, key, 30, s, host: 1);             // oldest, becomes internal (StateLru)
        RadixNode leaf = Tk.Put(t, key, 60, s, host: 1);            // newer (LeafLru)
        Tk.Put(t, Tk.Key(t, Tk.Seq(300, 20)), 10, other, host: 1);  // newest scoped end state (other scope's newest leaf)
        Assert.Equal(EvictionLists.ListId(LruKind.State, EvictionTier.Ordinary), mid.LruList);
        Assert.Equal(EvictionLists.ListId(LruKind.Leaf, EvictionTier.ScopeNewest), leaf.LruList);
        Assert.True(t.EnforceCountSubCaps());
        Assert.Equal(2, t.ScopedEndStateCount);
        Assert.Null(mid.EndState);                                  // the oldest, although it is in the other list
        Assert.NotNull(leaf.EndState);
        Tk.Valid(t);
    }

    /// <summary>Beside the states the count allows stay the most recently used of those that other prompts start from, read by another
    /// conversation or not yet. The others of them count as they did: one nobody has read goes before what conversations go on from.</summary>
    [Theory]
    [InlineData(0, false, false)]
    [InlineData(1, false, true)]
    [InlineData(2, true, true)]
    [InlineData(9, true, true)]
    public void CountSubCap_StatesOthersStartFromStayBesideIt(int beside, bool olderStays, bool newerStays)
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), scopedMax: 3, othersMax: beside);
        RadixNode Talk(int seed) => Tk.Put(t, Tk.Key(t, Tk.Seq(1000 * seed, 40)), 30, Tk.Scope(t), host: 1);
        (RadixNode Text, RadixNode Newest) About(int seed)
        {
            int scope = Tk.Scope(t);
            KeyRope key = Tk.Key(t, Tk.Seq(1000 * seed, 80));
            return (Tk.Put(t, key, 40, scope, flags: NodeFlags.ForOthers, host: 1), Tk.Put(t, key, 60, scope, host: 1));
        }
        RadixNode first = Talk(1), second = Talk(2);
        (RadixNode older, RadixNode one) = About(3);
        (RadixNode newer, RadixNode two) = About(4);

        Assert.True(t.EnforceCountSubCaps());

        Assert.Equal((olderStays, newerStays), (older.EndState is not null, newer.EndState is not null));
        Assert.Null(first.EndState);                                // the oldest of four conversations, whatever stays beside three
        Assert.All(new[] { second, one, two }, n => Assert.NotNull(n.EndState));
        Tk.Valid(t, new InvariantCheckContext(AfterEvictionTrigger: true));
        // With none beside the cap, one that has served another conversation is among those it counts, by its last use.
        if (beside != 1) return;
        t.NoteServesOthers(second);
        LockReceipt read = t.AcquireState(second);
        t.Release(ref read);
        RadixNode third = Talk(5);
        Assert.True(t.EnforceCountSubCaps());
        Assert.Null(newer.EndState);                                // its place beside the cap is the one read since
        Assert.All(new[] { second, one, two, third }, n => Assert.NotNull(n.EndState));
        Tk.Valid(t, new InvariantCheckContext(AfterEvictionTrigger: true));
    }

    /// <summary>Beside the states the count allows stay the newest of the live conversations' scopes used last, and of each the one before: a call's requests go
    /// on from several, and all of them are needed as soon as its user has spoken, the ones before where they spoke into a reply.</summary>
    [Theory]
    [InlineData(0, 0)]
    [InlineData(2, 2)]
    [InlineData(3, 3)]
    [InlineData(9, 3)]
    public void CountSubCap_WhatALiveConversationGoesOnFromStaysBesideIt(int beside, int kept)
    {
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), scopedMax: 2, liveMax: beside);
        (RadixNode Oldest, RadixNode Before, RadixNode Newest) Line(int seed)
        {
            int scope = Tk.Scope(t);
            t.Scopes[scope].IsSpoken = true;
            t.NoteRequests(scope, 1, 0);
            t.NoteRequests(scope, -1, 0);
            KeyRope key = Tk.Key(t, Tk.Seq(1000 * seed, 80));
            return (Tk.Put(t, key, 20, scope, host: 1), Tk.Put(t, key, 40, scope, host: 1), Tk.Put(t, key, 60, scope, host: 1));
        }
        (RadixNode Oldest, RadixNode Before, RadixNode Newest)[] lines = { Line(1), Line(2), Line(3) };
        RadixNode[] chats = Enumerable.Range(4, 3).Select(seed => Tk.Put(t, Tk.Key(t, Tk.Seq(1000 * seed, 40)), 30, Tk.Scope(t), host: 1)).ToArray();

        Assert.True(t.EnforceCountSubCaps());

        Assert.Equal(Enumerable.Range(0, 3).Select(i => i >= 3 - kept), lines.Select(line => line.Newest.EndState is not null));
        Assert.All(lines, line => Assert.Equal((null, line.Newest.EndState is null), (line.Oldest.EndState, line.Before.EndState is null)));
        // The chats have the cap for themselves, as without a call.
        Assert.Equal(new[] { false, true, true }, chats.Select(chat => chat.EndState is not null));
        Tk.Valid(t, new InvariantCheckContext(AfterEvictionTrigger: true));

        // A conversation that is over has no place beside it.
        foreach ((_, _, RadixNode newest) in lines)
            if (newest.EndState is not null) t.RetireScope(t.Scopes[newest.ScopeIx].Id);
        Assert.True(t.EnforceCountSubCaps());
        Assert.Equal(2, t.ScopedEndStateCount);
        Tk.Valid(t, new InvariantCheckContext(AfterEvictionTrigger: true));
    }

    [Fact]
    public void CountSubCap_EvictsAnotherScopesSupersededStateBeforeAnIdleScopesNewest()
    {
        // Four Web UI conversations in step, three of them in tool loops: each round of a loop leaves a state its next
        // round extends (an earlier end state, a prompt-tail checkpoint), and the scoped count went over its cap while the
        // fourth conversation sat between turns. The victim was the oldest scoped state of any tier, which was that
        // conversation's only resumable one: its next turn reused the shared prefix alone (Qwen3.5-0.8B, ggml_metal and
        // ggml_cuda, 3456 of 3721 prompt tokens). A state its own conversation has extended goes first.
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None), scopedMax: 3);
        int idle = Tk.Scope(t), looping = Tk.Scope(t);
        RadixNode waiting = Tk.Put(t, Tk.Key(t, Tk.Seq(500, 40)), 30, idle, host: 1);   // the oldest scoped state
        KeyRope loop = Tk.Key(t, Tk.Seq(1, 80));
        RadixNode round1 = Tk.Put(t, loop, 20, looping, host: 1);
        RadixNode round2 = Tk.Put(t, loop, 40, looping, host: 1);
        RadixNode round3 = Tk.Put(t, loop, 60, looping, host: 1);
        Assert.Equal(EvictionTier.ScopeNewest, t.TierOf(waiting));
        Assert.Equal(EvictionTier.Ordinary, t.TierOf(round1));
        Assert.Equal(EvictionTier.ScopeNewest, t.TierOf(round3));

        Assert.True(t.EnforceCountSubCaps());

        Assert.Equal(3, t.ScopedEndStateCount);
        Assert.NotNull(waiting.EndState);
        Assert.Null(round1.EndState);                                // the oldest the looping conversation has extended
        Assert.NotNull(round2.EndState);
        Assert.NotNull(round3.EndState);
        Tk.Valid(t);
    }

    [Fact]
    public void PreemptHold_KeepsANodeInTierScopeNewest()
    {
        // Review addition: a node inserted by OnPreempted while its request waits is tier ScopeNewest (§5.11),
        // even when it is not the scope's newest leaf.
        PrefixTree t = Tk.Tree(Tk.Caps(pages: PageSupport.None));
        int s = Tk.Scope(t);
        RadixNode held = Tk.Put(t, Tk.Key(t, Tk.Seq(1, 20)), 10, s, host: 1, flags: NodeFlags.PreemptHold);
        RadixNode plain = Tk.Put(t, Tk.Key(t, Tk.Seq(100, 20)), 10, s, host: 1);
        RadixNode newest = Tk.Put(t, Tk.Key(t, Tk.Seq(200, 20)), 10, s, host: 1);
        Assert.Equal(EvictionTier.ScopeNewest, t.TierOf(newest));
        Assert.Equal(EvictionTier.Ordinary, t.TierOf(plain));
        Assert.Equal(EvictionTier.ScopeNewest, t.TierOf(held));
        Assert.Equal(EvictionLists.ListId(LruKind.Leaf, EvictionTier.ScopeNewest), held.LruList);
        Tk.Valid(t);
        Assert.True(t.Evict(ResourceClass.HostKv, 1, ReleaseReason.Evicted, EvictionTier.Ordinary));
        Assert.False(plain.InTree);
        Assert.False(t.Evict(ResourceClass.HostKv, 1, ReleaseReason.Evicted, EvictionTier.Breakpoint));
        Assert.True(held.InTree);
        Tk.Valid(t);
    }
}
