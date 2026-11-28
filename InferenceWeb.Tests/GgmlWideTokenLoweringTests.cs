// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Models.QwenImage21;
using TensorSharp.Models.SharedDiffusion;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// D07: the GGML backend owns what a wide-token program's profile means (<see cref="GgmlWideTokenLowering"/>): the routes a
/// family registered for it, handed to the native graph (TSGgml_GraphWideTokenRoutes) when the program compiles, or the
/// offload's defaults without one. Qwen-Image-2.1's steps hand it the retired graph's routes exactly as they did when the
/// routes were the Core IR's (MinRows 256, flags Q6_K | strided cuDNN queries | BF16 weights on ggml = 7); MiniMax-H3-Image's
/// (like MiniMax-H3's and LTX-2.5's) are marked wide alone. The routes are recorded where the native call is made, so this
/// runs on ggml_cpu, which holds them unused.
/// </summary>
public sealed class GgmlWideTokenLoweringTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-wide-lowering-" + Guid.NewGuid().ToString("N"));

    public GgmlWideTokenLoweringTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>A profile no other test registers (the policy is process-wide and a profile lowers one way).</summary>
    private static GraphWideTokenProfile Fresh(string what) => new($"test/{what}/{Guid.NewGuid():N}");

    private static GraphProgram Program(bool wide, GraphWideTokenProfile profile)
    {
        var g = new GraphProgramBuilder(record: true);
        if (profile != null) g.MarkWideTokenProducts(profile);
        else if (wide) g.MarkWideTokenProducts();
        int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { 8, 4 }, IntPtr.Zero, 8 * 4 * 4);
        g.Output(g.Op(GraphOp.Scale, stackalloc[] { x }, default, stackalloc[] { 0.5f }), 32);
        return g.ToProgram(replayable: true, reorder: false);
    }

    [Fact]
    public void ARegisteredProfileLowersOneWay()
    {
        GraphWideTokenProfile p = Fresh("one-way");
        var routes = new GgmlWideTokenRoutes(MinRows: 512, Q6K: false, StridedAttention: true, FloatWeightsOnGgml: false);
        Assert.Same(p, GgmlWideTokenLowering.Register(p, routes));
        Assert.Equal(routes, GgmlWideTokenLowering.RoutesFor(p));
        Assert.Equal(routes, GgmlWideTokenLowering.RoutesFor(new GraphWideTokenProfile(p.Name)));   // by name, not by instance
        Assert.Equal(2, routes.Flags);
        // The same routes again are a no-op; others are refused, so a signature (which carries the key) names one lowering.
        GgmlWideTokenLowering.Register(p, routes with { });
        Assert.Contains("lowers one way", Assert.Throws<InvalidOperationException>(() =>
            GgmlWideTokenLowering.Register(p, routes with { MinRows = 256 })).Message);
        Assert.Equal(routes, GgmlWideTokenLowering.Lower(Program(wide: true, p)));

        // A profile lowered before it was registered took the defaults: registering it then would change that signature's plan.
        GraphWideTokenProfile late = Fresh("late");
        Assert.Null(GgmlWideTokenLowering.Lower(Program(wide: true, late)));
        Assert.Contains("register it before any program carries it", Assert.Throws<InvalidOperationException>(() =>
            GgmlWideTokenLowering.Register(late, routes)).Message);

        Assert.Throws<ArgumentOutOfRangeException>(() => GgmlWideTokenLowering.Register(Fresh("rows"), routes with { MinRows = 0 }));
        Assert.Null(GgmlWideTokenLowering.RoutesFor(null));
        Assert.Null(GgmlWideTokenLowering.Lower(Program(wide: true, profile: null)));
        Assert.Null(GgmlWideTokenLowering.Lower(Program(wide: false, profile: null)));
    }

    /// <summary>The routes that were the Core IR's (Qwen-Image-2.1's CudaRoutes), now the family's registration with the GGML
    /// backend under its profile.</summary>
    [Fact]
    public void QwenImageRegistersTheRetiredGraphsRoutesUnderItsProfile()
    {
        GgmlWideTokenRoutes routes = QwenImage21Tuning.GgmlCudaRoutes;
        Assert.Equal(new GgmlWideTokenRoutes(MinRows: 256, Q6K: true, StridedAttention: true, FloatWeightsOnGgml: true), routes);
        Assert.Equal(1 | 2 | 4, routes.Flags);
        Assert.Equal(routes, GgmlWideTokenLowering.RoutesFor(QwenImage21Tuning.WideTokenProfile));
        Assert.DoesNotContain("256", QwenImage21Tuning.WideTokenProfile.Name);   // a key, not a threshold
    }

    /// <summary>What the GGML executor hands the native graph for each kind of program, on the pinned GGML backend: nothing for
    /// a narrow program, the wide mark alone without a registered profile, the routes with one. The numerics do not change
    /// off ggml_cuda, which alone reads the routes.</summary>
    [Fact]
    public void TheExecutorHandsTheNativeGraphTheProfilesRoutes()
    {
        GgmlBasicOps.EnsureBackendAvailable(TestGates.PinnedGgmlBackendType);
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(TestGates.PinnedGgmlBackendType);
        GraphWideTokenProfile registered = Fresh("registered"), unregistered = Fresh("unregistered");
        var routes = new GgmlWideTokenRoutes(MinRows: 300, Q6K: true, StridedAttention: false, FloatWeightsOnGgml: true);
        GgmlWideTokenLowering.Register(registered, routes);

        float[] input = Enumerable.Range(0, 32).Select(i => i * 0.25f - 3f).ToArray();
        GCHandle pin = GCHandle.Alloc(input, GCHandleType.Pinned);
        var results = new List<float[]>();
        try
        {
            foreach ((GraphProgram program, bool wide, GgmlWideTokenRoutes expected) in new[]
            {
                (Program(wide: false, null), false, (GgmlWideTokenRoutes)null),
                (Program(wide: true, null), true, null),
                (Program(wide: true, unregistered), true, null),
                (Program(wide: true, registered), true, routes),
            })
            {
                using IGraphPlan plan = executor.Compile(program);
                (bool markedWide, GgmlWideTokenRoutes marked) = GgmlGraphExecutor.WideTokenLowering(plan);
                Assert.Equal(wide, markedWide);
                Assert.Equal(expected, marked);
                if (expected != null) Assert.Equal((300L, 1 | 4), (marked.MinRows, marked.Flags));
                Assert.True(plan.Run(new[] { 0 }, new[] { pin.AddrOfPinnedObject() }, new[] { input.Length * 4L }), plan.LastError);
                results.Add((float[])plan.Outputs[0].Clone());
            }
        }
        finally
        {
            pin.Free();
        }
        if (TestGates.PinnedGgmlBackendType != GgmlBackendType.Cuda)
            foreach (float[] r in results) Assert.Equal(results[0], r);
        Assert.Equal(input.Select(v => v * 0.5f), results[0]);
    }

    /// <summary>A Qwen-Image-2.1 step on the pinned GGML backend: every plan the steps keep was handed MinRows 256 and flags 7,
    /// the arguments the Core IR's routes produced before the move.</summary>
    [Fact]
    public void QwenImageStepsHandTheNativeGraphTheRetiredGraphsRoutes()
    {
        string path = QwenImage21DenoiserTests.WriteTransformer(_dir);
        using var denoiser = new QwenImage21Denoiser(path, TestGates.PinnedGgmlBackend);
        var (text, refs, layout, target) = QwenImage21DenoiserTests.Request(1, 11);
        float[] x = (float[])target.Clone();
        foreach (var (sigma, step) in new[] { (1f, 0), (0.6f, 1) })
            denoiser.Predict(x, text, refs, layout, sigma, step, false, null);
        IReadOnlyList<IGraphPlan> plans = denoiser.RetainedStepPlans;
        Assert.NotEmpty(plans);
        foreach (IGraphPlan plan in plans)
        {
            (bool wide, GgmlWideTokenRoutes routes) = GgmlGraphExecutor.WideTokenLowering(plan);
            Assert.True(wide);
            Assert.NotNull(routes);
            Assert.Equal((256L, 7), (routes.MinRows, routes.Flags));
        }
        denoiser.FinishRequest();
    }

    /// <summary>MiniMax-H3-Image's step (as MiniMax-H3's and LTX-2.5's) carries no profile: it is marked wide alone and takes
    /// the offload's defaults (MiniMax-H3's: TS_H3_CUBLAS_MIN_ROWS), as before.</summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void MiniMaxH3ImageStepsAreMarkedWideAlone()
    {
        using var fx = new MiniMaxH3ImageFixture(MiniMaxH3ImageFixture.Q8_0);
        var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
        using var runtime = new MiniMaxH3ImageDenoiser(fx.DitPath, TestGates.PinnedGgmlBackend);
        MiniMaxH3ImageGoldens.Run(family, runtime, new MiniMaxH3ImageGoldens.Request(8, 8, 5), steps: 1);
        Assert.Equal((true, (GgmlWideTokenRoutes)null), GgmlGraphExecutor.WideTokenLowering(runtime.LastPlan));
    }
}
