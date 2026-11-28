// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// D07: a wide-token program names its family's measured tuning as a backend-neutral key (<see cref="GraphWideTokenProfile"/>),
/// with no thresholds or routes in the IR. The key is part of the signature, deterministic across processes, and tells apart
/// programs a backend may lower differently.
/// </summary>
public sealed class GraphProgramWideTokenProfileTests
{
    private static GraphProgramBuilder Builder(bool record, bool wide, GraphWideTokenProfile profile)
    {
        var g = new GraphProgramBuilder(record);
        if (profile != null) g.MarkWideTokenProducts(profile);
        else if (wide) g.MarkWideTokenProducts();
        int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { 4, 2 }, IntPtr.Zero, 32);
        g.Output(g.Op(GraphOp.Scale, stackalloc[] { x }, default, stackalloc[] { 2f }), 8);
        return g;
    }

    private static GraphProgram Program(bool wide, GraphWideTokenProfile profile = null)
        => Builder(record: true, wide, profile).ToProgram(replayable: true, reorder: false);

    /// <summary>FNV-1a 64 over UTF-16 code units, written out independently of the implementation.</summary>
    private static long Fnv(string name)
    {
        ulong h = 0xcbf29ce484222325UL;
        foreach (char c in name) h = (h ^ c) * 0x100000001b3UL;
        return unchecked((long)h);
    }

    [Fact]
    public void TheKeyIsTheNamesAloneAndTheSameInEveryProcess()
    {
        // The published FNV-1a 64 of "a": a literal, so a key computed with a per-process string hash would fail here.
        Assert.Equal(unchecked((long)0xaf63dc4c8601ec8cUL), new GraphWideTokenProfile("a").Key);
        Assert.Equal(Fnv("family/denoiser-step"), new GraphWideTokenProfile("family/denoiser-step").Key);
        Assert.Equal(new GraphWideTokenProfile("p"), new GraphWideTokenProfile("p"));
        Assert.NotEqual(new GraphWideTokenProfile("p").Key, new GraphWideTokenProfile("q").Key);
        Assert.Throws<ArgumentException>(() => new GraphWideTokenProfile(" "));
        Assert.Throws<ArgumentException>(() => new GraphWideTokenProfile(null));
    }

    [Fact]
    public void TheProgramCarriesItsProfileAndItsSignatureTellsProfilesApart()
    {
        var a = new GraphWideTokenProfile("wide-profile-a");
        var b = new GraphWideTokenProfile("wide-profile-b");
        GraphProgram narrow = Program(wide: false), wide = Program(wide: true), withA = Program(wide: true, a),
            againA = Program(wide: true, new GraphWideTokenProfile("wide-profile-a")), withB = Program(wide: true, b);
        Assert.Null(narrow.WideTokenProfile);
        Assert.Null(wide.WideTokenProfile);
        Assert.True(withA.WideTokenProducts);
        Assert.Equal(a, withA.WideTokenProfile);

        // Deterministic: the same program with an equal profile (another instance) has the same signature.
        Assert.Equal(withA.Signature, againA.Signature);
        // Programs that may lower differently never share a signature (or a cached plan).
        Assert.Equal(4, new[] { narrow.Signature, wide.Signature, withA.Signature, withB.Signature }.Distinct().Count());
        GraphProgramBuilder sa = Builder(record: true, wide: true, a), sb = Builder(record: true, wide: true, b);
        Assert.NotEqual(sa.StructuralSignature, sb.StructuralSignature);

        // A hash-only trace has the recorded program's signature, profile included, so a plan looked up by it is that program's.
        GraphProgramBuilder trace = Builder(record: false, wide: true, a);
        Assert.Equal(withA.Signature, trace.Signature);
        Assert.Equal(a, trace.WideTokenProfile);
        Assert.True(trace.WideTokenProducts);
    }

    [Fact]
    public void AProfileIsMarkedOnceBeforeTheFirstEntry()
    {
        var p = new GraphWideTokenProfile("wide-profile-once");
        var twice = new GraphProgramBuilder(record: true);
        twice.MarkWideTokenProducts(p);
        Assert.Throws<InvalidOperationException>(() => twice.MarkWideTokenProducts(p));
        // Wide first, then the profile: one program, the same signature as the profile alone.
        var wideFirst = new GraphProgramBuilder(record: false);
        wideFirst.MarkWideTokenProducts();
        wideFirst.MarkWideTokenProducts(p);
        var profileOnly = new GraphProgramBuilder(record: false);
        profileOnly.MarkWideTokenProducts(p);
        Assert.Equal(profileOnly.Signature, wideFirst.Signature);

        var late = new GraphProgramBuilder(record: true);
        late.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { 4 }, IntPtr.Zero, 16);
        Assert.Throws<InvalidOperationException>(() => late.MarkWideTokenProducts(p));
        Assert.Throws<ArgumentNullException>(() => new GraphProgramBuilder(record: true).MarkWideTokenProducts((GraphWideTokenProfile)null));
    }
}
