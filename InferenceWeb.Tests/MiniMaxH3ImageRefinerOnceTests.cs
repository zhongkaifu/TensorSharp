// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp;
using TensorSharp.Models.MiniMaxH3Image;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// MiniMax-H3-Image's token refiner reads the text alone (no modulation, no RoPE, nothing of the step), so a request refines its
/// text once in a refiner-only program and every step takes the refined rows as an input. On the pinned GGML backend each
/// step's velocity is the one the step computes with its own refiner (<c>RefineEveryStep</c>, the earlier form) bit for bit,
/// for a text-to-image request, an edit with references and the many-segment edit; the refiner runs once a text, and a
/// request with the same text runs it no more.
/// </summary>
public sealed class MiniMaxH3ImageRefinerOnceTests(ITestOutputHelper output)
{
    private static void AssertSameBits(string what, float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        int differ = 0;
        for (int i = 0; i < want.Length; i++)
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i])) differ++;
        Assert.True(differ == 0, $"{what}: {differ} of {want.Length} velocities differ from the every-step refiner's bits");
    }

    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void TheTokenRefinerRunsOnceATextAndTheStepsKeepTheirBits()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        using var fx = new MiniMaxH3ImageFixture(MiniMaxH3ImageFixture.Q4_K);
        var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
        using var once = new MiniMaxH3ImageDenoiser(fx.DitPath, backend);
        using var every = new MiniMaxH3ImageDenoiser(fx.DitPath, backend) { RefineEveryStep = true };
        var requests = new (string Name, MiniMaxH3ImageGoldens.Request Rq)[]
        {
            ("TextToImage", MiniMaxH3ImageGoldens.Request.TextToImage),
            ("WithReferences", MiniMaxH3ImageGoldens.Request.WithReferences),
            ("ManySegments", MiniMaxH3ImageGoldens.Request.ManySegments),
        };
        foreach (var (name, rq) in requests)
        {
            var (kept, own) = MiniMaxH3ImageGoldens.Run(family, once, rq, also: every, steps: 3);
            for (int i = 0; i < kept.Count; i++) AssertSameBits($"{backend} {name} step {i}", own[i], kept[i]);
            output.WriteLine($"{backend} {name}: {kept.Count} steps bit-identical, refiner runs {once.RefinerRuns}");
        }
        // One refiner run a text: WithReferences and ManySegments draw the same 12 text rows (the same seed), whose
        // modalities differ, and the refiner reads the rows alone. The earlier form runs none on its own.
        Assert.Equal(2, once.RefinerRuns);
        Assert.Equal(0, every.RefinerRuns);
        // The same text again (a reseeded request): the kept rows.
        var (again, _) = MiniMaxH3ImageGoldens.Run(family, once, MiniMaxH3ImageGoldens.Request.ManySegments, steps: 2);
        Assert.Equal(2, once.RefinerRuns);
        Assert.Equal(2, again.Count);
        // A released workspace refines again.
        once.ReleaseWorkspace();
        MiniMaxH3ImageGoldens.Run(family, once, MiniMaxH3ImageGoldens.Request.ManySegments, steps: 1);
        Assert.Equal(3, once.RefinerRuns);
    }
}
