// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// MiniMax-H3-Image's opt-in, approximate reference key/value reuse (MiniMaxH3ImageDenoiser.ReferenceKv.cs) on the tiny
/// synthetic checkpoint: the default program is untouched, an Extract step is the default step bit for bit, a cached step's
/// mechanics (its rows, rotary tables, segments, the stored keys and values in the sequence's order, ggml-metal's padded keys
/// and chunked queries) reproduce the default velocity where nothing moved between the two steps, the modes follow the
/// refresh interval, and the cache is budgeted, declined, and released with the request.
/// </summary>
public sealed class MiniMaxH3ImageReferenceKvTests(ITestOutputHelper output)
{
    private const int Q8_0 = MiniMaxH3ImageFixture.Q8_0;

    /// <summary>Text with an image's tags, two references and a target: 21 + 16 + 24 + 196 = 257 rows, past 256, so V is
    /// divided by 2 in the attention (and in the stores).</summary>
    private static readonly MiniMaxH3ImageGoldens.Request Edit =
        new(28, 28, 21, Enumerable.Range(0, 21).Select(i => i is >= 4 and < 9 ? 0 : 1).ToArray(), new[] { (8, 8), (12, 8) });

    private static readonly ReferenceKvPolicy References = new(ReferenceKvRows.References, 0);
    private static readonly ReferenceKvPolicy TextAndReferences = new(ReferenceKvRows.TextAndReferences, 0);

    /// <summary>One request's step inputs: the text, the references and the target at step <paramref name="index"/> of
    /// <paramref name="steps"/>, the state given.</summary>
    private sealed class Case
    {
        public readonly MiniMaxH3ImageFamily Family;
        public readonly ConditioningSet Text;
        public readonly LatentRef[] References;
        public readonly LatentShape Target;
        public readonly float[] X;

        public Case(MiniMaxH3ImageFamily family, MiniMaxH3ImageGoldens.Request rq, int seed = 7)
        {
            Family = family;
            var rng = new Random(seed);
            float[] Random(long n, float scale = 1f)
            {
                var v = new float[n];
                for (long i = 0; i < n; i++) v[i] = scale * (float)(rng.NextDouble() * 2 - 1);
                return v;
            }
            Text = new ConditioningSet(Random((long)rq.TextRows * MiniMaxH3ImageFixture.TextDim, 2f), rq.TextRows, MiniMaxH3ImageFixture.TextDim,
                rq.Modalities);
            References = (rq.References ?? Array.Empty<(int, int)>()).Select((r, i) =>
            {
                var shape = new LatentShape(MiniMaxH3ImageFixture.Channels, 1, r.H, r.W);
                return new LatentRef(i, shape, family.ToRows(new LatentTensor(shape, Random(shape.Count))));
            }).ToArray();
            Target = new LatentShape(MiniMaxH3ImageFixture.Channels, 1, rq.LatentHeight, rq.LatentWidth);
            X = family.ToRows(new LatentTensor(Target, family.Noise(seed).Next(Target.Count)));
        }

        public DenoiseStepInputs Inputs(float[] x, int index, int steps, float sigma, float next, bool request = false)
        {
            var (start, stop) = Family.DefaultRecipe.HeadsFor(index, sigma, next);
            var state = new StepState(index, steps, sigma, next, start, stop);
            return new DenoiseStepInputs
            {
                Latent = x,
                Conditioning = Text,
                References = References,
                Layout = Family.Pack(Text, References, Target, state),
                Step = state,
                Recipe = Family.DefaultRecipe,
                ReuseReferenceKv = request,
            };
        }

        /// <summary>Euler steps from the case's noise: each step's velocity from <paramref name="denoiser"/>, and the mode it
        /// ran.</summary>
        public (List<float[]> Velocities, List<MiniMaxH3ImageDenoiser.ReuseMode> Modes) Run(MiniMaxH3ImageDenoiser denoiser, int steps)
        {
            float[] x = (float[])X.Clone();
            float[] sigmas = Family.DefaultRecipe.SigmasFor(steps);
            var velocities = new List<float[]>();
            var modes = new List<MiniMaxH3ImageDenoiser.ReuseMode>();
            for (int i = 0; i < steps; i++)
            {
                float[] v = (float[])denoiser.Step(Inputs(x, i, steps, sigmas[i], sigmas[i + 1]), AdapterSet.Empty, CancellationToken.None)
                    .Velocity.Clone();
                velocities.Add(v);
                modes.Add(denoiser.LastReuseMode);
                for (long k = 0; k < x.Length; k++) x[k] += v[k] * (sigmas[i + 1] - sigmas[i]);
            }
            denoiser.FinishRequest();
            return (velocities, modes);
        }
    }

    private static (double MaxAbs, double Scale) Distance(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0, scale = 0;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(float.IsFinite(b[i]), $"value {i} is {b[i]}");
            max = Math.Max(max, Math.Abs(a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs(a[i]));
        }
        return (max, scale);
    }

    /// <summary>With the reuse off (the default) and with a declined cache, every step is the default program: the same
    /// velocities bit for bit and no cache. With the reuse on, the first (Extract) step is the default step bit for bit (its
    /// stores are side outputs), and the steps after it differ: they are the approximation.</summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void TheDefaultAndTheExtractStepAreTheDefaultProgramBitForBit()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        using var fx = new MiniMaxH3ImageFixture(Q8_0);
        var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
        var c = new Case(family, Edit);
        List<float[]> baseline;
        using (var runtime = new MiniMaxH3ImageDenoiser(fx.DitPath, backend))
            baseline = c.Run(runtime, 3).Velocities;

        using (var off = new MiniMaxH3ImageDenoiser(fx.DitPath, backend))
        {
            Assert.False(off.ReferenceKv.Enabled);
            var (velocities, modes) = c.Run(off, 3);
            for (int i = 0; i < 3; i++) Assert.Equal(baseline[i], velocities[i]);
            Assert.All(modes, m => Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Full, m));
        }

        using (var declined = new MiniMaxH3ImageDenoiser(fx.DitPath, backend) { ReferenceKv = References, FreeMemory = () => 1024 })
        {
            var (velocities, modes) = c.Run(declined, 3);
            for (int i = 0; i < 3; i++) Assert.Equal(baseline[i], velocities[i]);
            Assert.All(modes, m => Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Full, m));
            Assert.Equal(0, declined.ReuseCacheBytes);
        }

        foreach (ReferenceKvPolicy policy in new[] { References, TextAndReferences })
        {
            using var reuse = new MiniMaxH3ImageDenoiser(fx.DitPath, backend) { ReferenceKv = policy };
            var (velocities, modes) = c.Run(reuse, 3);
            Assert.Equal(new[] { MiniMaxH3ImageDenoiser.ReuseMode.Extract, MiniMaxH3ImageDenoiser.ReuseMode.Cached,
                MiniMaxH3ImageDenoiser.ReuseMode.Cached }, modes);
            Assert.Equal(baseline[0], velocities[0]);
            var (max, scale) = Distance(baseline[2], velocities[2]);
            output.WriteLine($"{policy}: step 3 differs from the default by {max:G4} (|v| up to {scale:G4})");
            Assert.True(max > 0, "a cached step after the state moved is an approximation, not the default step");
            Assert.Equal(0, reuse.ReuseCacheCount);   // FinishRequest released it
        }
    }

    /// <summary>A cached step at the Extract step's own inputs (the same latent and sigma: nothing the stored rows depend on
    /// has moved) computes what the whole sequence computes: its rows' rotary tables and modulation segments, the stored
    /// keys and values joined in the sequence's order and the target's head all line up. Both variants, with the keys
    /// unpadded and padded to 64 with the queries in chunks (ggml-metal's form). The attention sums the same F16 keys and
    /// values in the same order, and every other op of a row is the row's own.</summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void ACachedStepAtTheExtractStepsInputsReproducesTheDefaultVelocity()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        using var fx = new MiniMaxH3ImageFixture(Q8_0);
        var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
        var c = new Case(family, Edit);
        float[] sigmas = family.DefaultRecipe.SigmasFor(6);
        foreach (ReferenceKvPolicy policy in new[] { References, TextAndReferences })
            foreach (bool padded in new[] { false, true })
            {
                using var runtime = new MiniMaxH3ImageDenoiser(fx.DitPath, backend) { ReferenceKv = policy, PadKeysForTest = padded };
                // Step 2 of 6 (sigma below 1, so the references' timestep is a row of its own), as an Extract step, then the
                // same inputs as the next step: a Cached one.
                float[] full = (float[])runtime.Step(c.Inputs(c.X, 0, 6, sigmas[2], sigmas[3]), AdapterSet.Empty, CancellationToken.None)
                    .Velocity.Clone();
                Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Extract, runtime.LastReuseMode);
                float[] cached = runtime.Step(c.Inputs(c.X, 1, 6, sigmas[2], sigmas[3]), AdapterSet.Empty, CancellationToken.None).Velocity;
                Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Cached, runtime.LastReuseMode);
                var (max, scale) = Distance(full, cached);
                output.WriteLine($"{policy}, keys {(padded ? "padded" : "unpadded")}: max |cached - full| {max:G4} of |v| up to {scale:G4}");
                // ggml_cpu and ggml_metal attend with the same kernel both ways and compute each row's products alike: bit
                // for bit. ggml_cuda serves the whole sequence's attention with cuDNN and a cached step's with ggml's kernel.
                if (backend == BackendType.GgmlCuda)
                    Assert.True(max <= 2e-3 * scale, $"{policy} (padded {padded}): the cached step is {max:G4} from the whole sequence's");
                else
                    Assert.True(max == 0, $"{policy} (padded {padded}): the cached step is {max:G4} from the whole sequence's");
                runtime.FinishRequest();
            }
    }

    /// <summary>A refresh interval of 0 stores once (the first step); an interval of 2 refreshes every other step. A cached
    /// step's program compiles once and replays; the steps alternate two programs with a refresh.</summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void TheModesFollowTheRefreshInterval()
    {
        using var fx = new MiniMaxH3ImageFixture(Q8_0);
        var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
        var c = new Case(family, Edit);
        const MiniMaxH3ImageDenoiser.ReuseMode E = MiniMaxH3ImageDenoiser.ReuseMode.Extract, C = MiniMaxH3ImageDenoiser.ReuseMode.Cached;

        using (var once = new MiniMaxH3ImageDenoiser(fx.DitPath, TestGates.PinnedGgmlBackend) { ReferenceKv = References })
        {
            var (_, modes) = c.Run(once, 6);
            Assert.Equal(new[] { E, C, C, C, C, C }, modes);
            Assert.Equal(2, once.Compiles);
        }
        using (var every2 = new MiniMaxH3ImageDenoiser(fx.DitPath, TestGates.PinnedGgmlBackend)
               { ReferenceKv = new ReferenceKvPolicy(ReferenceKvRows.TextAndReferences, 2) })
        {
            var (velocities, modes) = c.Run(every2, 6);
            Assert.Equal(new[] { E, C, E, C, E, C }, modes);
            Assert.All(velocities, v => Assert.All(v, f => Assert.True(float.IsFinite(f))));
        }
        Assert.True(new ReferenceKvPolicy(ReferenceKvRows.References, 3).Refreshes(3));
        Assert.False(new ReferenceKvPolicy(ReferenceKvRows.References, 0).Refreshes(4));
    }

    /// <summary>The cache is the request's: FinishRequest and a released workspace drop it (and the plan that binds it), and
    /// the next request stores its own from its first step. Its bytes are the F16 keys and values of the kept rows of every
    /// block; text to image (no references) keeps nothing.</summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void TheCacheIsTheRequestsAndHoldsTheKeptRowsF16()
    {
        using var fx = new MiniMaxH3ImageFixture(Q8_0);
        var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
        var c = new Case(family, Edit);
        float[] sigmas = family.DefaultRecipe.SigmasFor(6);
        using var runtime = new MiniMaxH3ImageDenoiser(fx.DitPath, TestGates.PinnedGgmlBackend) { ReferenceKv = TextAndReferences };
        runtime.Step(c.Inputs(c.X, 0, 6, sigmas[0], sigmas[1]), AdapterSet.Empty, CancellationToken.None);
        Assert.Equal(1, runtime.ReuseCacheCount);
        const long kept = 21 + 16 + 24;   // the text and both references
        Assert.Equal(2L * MiniMaxH3ImageFixture.Blocks * kept * MiniMaxH3ImageFixture.Inner * 2, runtime.ReuseCacheBytes);
        runtime.ReleaseWorkspace();
        Assert.Equal(0, runtime.ReuseCacheCount);
        Assert.Null(runtime.LastPlan);
        // Nothing stored any more: the next step stores again whatever its index.
        runtime.Step(c.Inputs(c.X, 3, 6, sigmas[3], sigmas[4]), AdapterSet.Empty, CancellationToken.None);
        Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Extract, runtime.LastReuseMode);
        runtime.FinishRequest();
        Assert.Equal(0, runtime.ReuseCacheCount);
        Assert.Null(runtime.LastPlan);

        // Text to image has no reference rows to keep: the default program.
        var t2i = new Case(family, MiniMaxH3ImageGoldens.Request.TextToImage);
        var (_, modes) = t2i.Run(runtime, 2);
        Assert.All(modes, m => Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Full, m));
        Assert.Equal(0, runtime.ReuseCacheCount);
    }

    /// <summary>A request that asks for the reuse (<see cref="DenoiseStepInputs.ReuseReferenceKv"/>) gets the opt-in policy
    /// (the references, stored at the first step) on a denoiser whose own default is off, and its workload's working memory
    /// counts the stores: F16 keys and values of every block for the references' rows.</summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void ARequestThatAsksForTheReuseGetsTheOptInPolicy()
    {
        using var fx = new MiniMaxH3ImageFixture(Q8_0);
        var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
        var c = new Case(family, Edit);
        float[] sigmas = family.DefaultRecipe.SigmasFor(2);
        using var runtime = new MiniMaxH3ImageDenoiser(fx.DitPath, TestGates.PinnedGgmlBackend);
        Assert.False(runtime.ReferenceKv.Enabled);
        Assert.Equal(new ReferenceKvPolicy(ReferenceKvRows.References, 0), MiniMaxH3ImageDenoiser.OptIn);
        float[] x = (float[])c.X.Clone();
        runtime.Step(c.Inputs(x, 0, 2, sigmas[0], sigmas[1], request: true), AdapterSet.Empty, CancellationToken.None);
        Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Extract, runtime.LastReuseMode);
        Assert.Equal(2L * MiniMaxH3ImageFixture.Blocks * (16 + 24) * MiniMaxH3ImageFixture.Inner * 2, runtime.ReuseCacheBytes);
        runtime.Step(c.Inputs(x, 1, 2, sigmas[1], sigmas[2], request: true), AdapterSet.Empty, CancellationToken.None);
        Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Cached, runtime.LastReuseMode);
        runtime.FinishRequest();
        // The same step without the request is the default program.
        runtime.Step(c.Inputs(x, 1, 2, sigmas[1], sigmas[2]), AdapterSet.Empty, CancellationToken.None);
        Assert.Equal(MiniMaxH3ImageDenoiser.ReuseMode.Full, runtime.LastReuseMode);
        Assert.Equal(0, runtime.ReuseCacheCount);

        var references = c.References.Select(r => r.Shape).ToArray();
        const string prompt = "put the teapot on the table";
        var plain = new DiffusionWorkload(c.Target, references, prompt);
        long kept = 4 * 4 + 6 * 4;   // the references' 2x2 patches
        Assert.Equal(2L * MiniMaxH3ImageFixture.Blocks * kept * MiniMaxH3ImageFixture.Inner * 2,
            runtime.WorkingBytes(plain with { ReuseReferenceKv = true }) - runtime.WorkingBytes(plain));
        var textToImage = new DiffusionWorkload(c.Target, Array.Empty<LatentShape>(), prompt);
        Assert.Equal(runtime.WorkingBytes(textToImage), runtime.WorkingBytes(textToImage with { ReuseReferenceKv = true }));
    }

    /// <summary>ggml-metal's query chunk (tsg_metal_flash_query_chunk): 64 until the chunks of every head pass one grid
    /// dimension.</summary>
    [Fact]
    public void TheQueryChunkIsGgmlMetalsChunk()
    {
        Assert.Equal(64, MiniMaxH3ImageDenoiser.MetalQueryChunk(4095, 56));
        Assert.Equal(64, MiniMaxH3ImageDenoiser.MetalQueryChunk(74_880, 56));
        Assert.Equal(128, MiniMaxH3ImageDenoiser.MetalQueryChunk(74_944, 56));
    }
}
