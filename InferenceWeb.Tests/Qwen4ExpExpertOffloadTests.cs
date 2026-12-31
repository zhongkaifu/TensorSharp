// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// MoE CPU offload for Qwen3.8-Flash-Next (qwen4exp): a layer whose routed experts run on the host,
/// between two slices of the token span, answers as the all-accelerator span does. Run on the tiny
/// checkpoint of <see cref="Qwen4ExpSyntheticModelBuilder"/> (8 layers, GDN and QSA, PLE at layer 1).
/// </summary>
[Collection("MoeCpuOffloadConfig")]
public sealed class Qwen4ExpExpertOffloadTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-qwen4exp-offload-" + Guid.NewGuid().ToString("N"));
    private readonly EnvScope _env = new EnvScope();
    // Adaptive tier slots are on by default; these tests hold fixed slots to the accelerator unless they turn it on.
    private readonly NativeEnvScope _nativeEnv = new NativeEnvScope();
    // The process-wide KV choice the class found: other classes set an explicit F32 and leave it, and these tests judge the
    // model's own cache type (F16 here; tsm's QSA attention reads only F16 caches, and the tier comparisons were bounded
    // on it), so each test starts with no explicit choice and puts back what it found.
    private readonly KvCacheDtype _kvFound = KvCacheDtypeConfig.Current;
    private readonly bool _kvFoundExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public Qwen4ExpExpertOffloadTests(ITestOutputHelper output)
    {
        _output = output;
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, explicitlySet: false);
        _nativeEnv.Set("TS_MOE_TIER_ADAPT", "0");
        Directory.CreateDirectory(_dir);
        _env.Set("MAX_CONTEXT", "1024");
        _env.ClearSpeculationVars();
        // Offloaded runs record a routing profile; keep it out of the user's cache.
        _env.Set("TENSORSHARP_MOE_PROFILE", null);
        _env.Set("TENSORSHARP_MOE_PROFILE_DIR", _dir);
        MoeCpuOffloadConfig.Reset();
    }

    public void Dispose()
    {
        MoeCpuOffloadConfig.Reset();
        KvCacheDtypeConfig.RestoreForTests(_kvFound, _kvFoundExplicit);
        _nativeEnv.Dispose();
        _env.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static readonly int[] Prompt = Enumerable.Range(0, 40).Select(i => (i * 37 + 11) % 250).ToArray();
    // Past the host-MoE stream threshold (128 tokens): an offloaded layer's prefill
    // runs on the accelerator with its experts streamed in, not on the host.
    private static readonly int[] LongPrompt = Enumerable.Range(0, 160).Select(i => (i * 53 + 7) % 250).ToArray();
    /// <summary>As long, for ggml_metal's arms that round in different places: LongPrompt has two experts there whose scores lie within that
    /// rounding of each other (whichever is taken, the answer is 1.3e-2 from the other's; this one's arms and exact arithmetic take the same).</summary>
    private static readonly int[] UntiedPrompt = LongPrompt.Select(t => (t + 11) % 250).ToArray();
    private static readonly int[] Steps = { 17, 203, 99, 4, 150, 61 };

    private float[][] Run(BackendType backend, Action configure) => Run(backend, configure, Prompt);

    private float[][] Run(BackendType backend, Action configure, int[] prompt, Action<ModelBase>? loaded = null,
        Action<ModelBase>? done = null) => Run(backend, configure, prompt, Steps, loaded, done);

    private float[][] Run(BackendType backend, Action configure, int[] prompt, int[] steps, Action<ModelBase>? loaded,
        Action<ModelBase>? done, string? fixture = null)
    {
        MoeCpuOffloadConfig.Reset();
        configure();
        string path = fixture ?? Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp.gguf"), 16);
        using ModelBase model = ModelBase.Create(path, backend);
        Assert.IsType<Qwen4ExpRuntimeModel>(model);
        loaded?.Invoke(model);
        var rows = new float[steps.Length + 1][];
        rows[0] = (float[])model.ForwardRefill(prompt).Clone();
        for (int i = 0; i < steps.Length; i++)
            rows[i + 1] = (float[])model.Forward(new[] { steps[i] }).Clone();
        done?.Invoke(model);
        return rows;
    }

    /// <summary>The first half of the layers, then every layer, on the host. Prefill (40 tokens) and
    /// decode both cross the seams; the host quantizes activations to Q8_K where Metal keeps its own
    /// kernels, so the bound is a tolerance, not equality. Measured on an M5 Pro: at most 7.4e-4
    /// relative error with half the layers offloaded and 1.03e-3 with all of them, every argmax
    /// equal.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OffloadedExperts_AnswerAsTheAccelerator_Metal() => OffloadedExperts(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void OffloadedExperts_AnswerAsTheAccelerator_Cuda() => OffloadedExperts(BackendType.GgmlCuda);

    /// <summary>The step that ends a prompt computes its last layer's experts for the row the head reads where the device holds them.
    /// A host's take every row of the prompt: a few run as a decode step's there, without the low-ranked routes to experts the tier
    /// misses. So do those whose routes are being counted for a later load's tiers, in the steps before that one too, whose stream
    /// nobody reads.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void PromptsLastExperts_AreCutOnTheDeviceAlone_Cpu() => PromptsLastExperts(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void PromptsLastExperts_AreCutOnTheDeviceAlone_Metal() => PromptsLastExperts(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void PromptsLastExperts_AreCutOnTheDeviceAlone_Cuda() => PromptsLastExperts(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void PromptsLastExperts_AreCutOnTheDeviceAlone_Vulkan() => PromptsLastExperts(BackendType.GgmlVulkan);

    private void PromptsLastExperts(BackendType backend)
    {
        (int Cut, long Routes) Last(Action configure, bool counted, int steps = 1)
        {
            int cut = 0;
            long routes = 0;
            Run(backend, configure, LongPrompt, [], model =>
            {
                if (steps > 1) ((StandardDecoderModel)model).PromptChunkTokensForTests = LongPrompt.Length / steps;
                if (counted) model.RecordDeviceRoutesForTests(true);
            }, model =>
            {
                cut = ((StandardDecoderModel)model).LastLayerPrunedSteps;
                routes = model.RoutingCountsForTests(model.Config.NumLayers - 1) is ulong[] counts ? (long)counts.Aggregate(0UL, (a, c) => a + c) : 0;
            });
            return (cut, routes);
        }
        long every = Qwen4ExpSyntheticModelBuilder.ExpertsUsed * LongPrompt.Length;
        Assert.Equal((1, 0), Last(() => { }, counted: false));
        Assert.Equal((1, 0), Last(() => MoeCpuOffloadConfig.SetLayers(4), counted: false));   // the last four stay on the device
        Assert.Equal((0, every), Last(MoeCpuOffloadConfig.SetAllLayers, counted: false));
        Assert.Equal((0, every), Last(() => MoeCpuOffloadConfig.SetLayers(4), counted: true));
        Assert.Equal((0, every), Last(() => MoeCpuOffloadConfig.SetLayers(4), counted: true, steps: 4));
    }

    private void OffloadedExperts(BackendType backend)
    {
        float[][] device = Run(backend, () => { });
        float[][] half = Run(backend, () => MoeCpuOffloadConfig.SetLayers(4));
        float[][] all = Run(backend, MoeCpuOffloadConfig.SetAllLayers);
        CheckGraphReference(backend, "prefill40-device", device);
        CheckGraphReference(backend, "prefill40-host4", half);
        CheckGraphReference(backend, "prefill40-host8", all);
        AssertClose("--n-cpu-moe 4", half, device, Bound(backend));
        AssertClose("--cpu-moe", all, device, Bound(backend));
    }

    /// <summary>For two arms on ggml_metal of which one hands its hyper-connection streams on as halves and the other cuts its graph at the
    /// layers: over twenty prompts of 160 rows the two lay at most 2.4e-4 apart, each at most 5.5e-4 from exact arithmetic.</summary>
    private const double StreamsApart = 5e-4;

    /// <summary>Metal multiplies with F32 activations, so the host's Q8_K quantization is the only
    /// difference (measured 1.03e-3). ggml-cuda's MMQ quantizes activations to Q8_1 per 32 values,
    /// and a span cut changes which multiplies and adds it fuses (see q4e_nodes_ffn), so two
    /// different roundings meet: measured 6.5e-3 on an A40, and 2.065e-2 at decode 4 on an RTX 3080
    /// Laptop. The latter also occurs with the original host graph (TS_HOST_MOE_DECODE=0); it is not
    /// introduced by the decode kernel. The host-prefill comparisons on ggml-cuda take 2.5e-2; streamed
    /// prefill on ggml-cuda is judged against an F32 reference instead (<see cref="StreamedPrefill"/>).
    /// Compare that kernel against the host graph separately at 1e-6 via
    /// eng/validation/qwen4exp-offload-parity.py, retaining argmax equality in both checks. On ggml_cpu a tier's held
    /// routes run on ggml-cpu's MUL_MAT_ID beside the host kernel's: measured 6.2e-3 over 64-row prompt chunks on an M5 Pro,
    /// 7.5e-3 on x64 (Xeon Gold 6342, ggml's x86-64-v3 baseline, with and without AVX-512).</summary>
    private static double Bound(BackendType backend)
        => backend == BackendType.GgmlCuda ? 2.5e-2 : backend == BackendType.GgmlCpu ? 1e-2 : 5e-3;

    /// <summary>Accelerator expert tiers on every offloaded layer (ggml_ops_moe_hot_tier.cpp). With a
    /// window wide enough for every route, the accelerator computes every expert from the compact
    /// slots with the all-accelerator span's own kernels, so the answer matches it far inside the
    /// host bound. With only fixed slots, or a window too small for a step (evictions every token, the
    /// rest overflowing to the host), the split meets the host's Q8_K arithmetic: the host bound.
    /// Prefill (40 tokens) runs the split too; every decode step reads misses into the window.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TieredExperts_AnswerAsTheAccelerator_Metal()
    {
        // ggml's tier mechanics on its own kernels; the grouped tsm kernels are held to these in TsmExperts_*.
        _nativeEnv.Set("TS_METAL_MOE", "0");
        float[][] device = Run(BackendType.GgmlMetal, () => { });
        int experts = 0;
        float[][] wide = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, model =>
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            experts = q.ExpertCountForTests;
            Assert.Equal(8, q.RegisterExpertTiersForTests(experts / 4, experts));
        });
        float[][] fixedOnly = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, model =>
            Assert.Equal(8, model.RegisterExpertTiersForTests(experts / 2, 0)));
        float[][] narrow = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, model =>
            Assert.Equal(8, model.RegisterExpertTiersForTests(1, 2)));
        // The slots' experts round unlike the span's, and the delta net's input rows, as halves, amplify that. The span's streams go from layer
        // to layer as halves; a host's layers take them exact. 2.2e-4 at worst.
        AssertClose("tier, window covers every route", wide, device, StreamsApart);
        AssertClose("tier, fixed slots only", fixedOnly, device, Bound(BackendType.GgmlMetal));
        AssertClose("tier, narrow window", narrow, device, Bound(BackendType.GgmlMetal));
    }

    /// <summary>A tier's held routes on Metal through tsm's grouped expert kernels (Strata's, tsm/kernels) against
    /// ggml-metal's MUL_MAT_ID over the same slots, format by format: every route held (the window covers them all), so
    /// the decode steps differ only in the expert arithmetic. Prompts (40 rows) take MUL_MAT_ID either way.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("iq3s-iq4nl")]
    [InlineData("q2_0")]
    [InlineData("q4k-q51")]
    [InlineData("iq2xs-iq4nl")]
    public void TsmExperts_AnswerAsMulMatId_Metal(string formats)
    {
        string path = formats switch
        {
            "q2_0" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q2_0.gguf"), 16,
                expertGateUpType: SyntheticGguf.GgmlType.Q2_0, expertDownType: SyntheticGguf.GgmlType.Q2_0),
            "q4k-q51" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4k.gguf"), 16, q4kxlExperts: true),
            "iq2xs-iq4nl" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q2kxl.gguf"), 16, q2kxlExperts: true),
            _ => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "default.gguf"), 16),
        };
        float[][] Answer(string tsm)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_METAL_MOE", tsm);
            return Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, Steps, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 4, q.ExpertCountForTests));
            }, null, path);
        }
        float[][] mulMatId = Answer("0"), grouped = Answer("1");
        // Both are float arithmetic over the same bytes in a different order: measured 1.1e-7 .. 1.1e-6 on an M5 Pro
        // (the grouped kernels alone agree with a double-precision reference to ~2e-7, TsmMoeKernelTests).
        AssertClose($"tsm vs MUL_MAT_ID ({formats})", grouped, mulMatId, 1e-5);
    }

    /// <summary>Seams on a shared event (tsm_moe.h seams_*): the decode steps' segments are enqueued ahead and each seam
    /// is a handshake on ggml-metal's queue instead of a submit and a wait. The kernels, their order and their buffers
    /// are the same, so the logits are the same bits - with every route in a slot, and with half the experts left to
    /// the host (whose routes reach the GPU at the seam's last handshake). The pass counter proves the event path ran.
    /// </summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    [InlineData(true)]
    public void TsmSeams_OnASharedEvent_AnswerAsSubmitAndWait_Metal(bool hostHalf)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q2_0.gguf"), 16,
            expertGateUpType: SyntheticGguf.GgmlType.Q2_0, expertDownType: SyntheticGguf.GgmlType.Q2_0);
        float[][] Answer(string events)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_METAL_SEAM_EVENTS", events);
            return Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, Steps, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                int experts = q.ExpertCountForTests;
                Assert.Equal(8, hostHalf
                    ? q.RegisterExpertTiersForTests(experts / 2, 0)
                    : q.RegisterExpertTiersForTests(experts / 4, experts));
            }, null, path);
        }
        float[][] submitAndWait = Answer("0");
        long before = GgmlBasicOps.TsmSeamPasses();
        float[][] events = Answer("1");
        Assert.True(GgmlBasicOps.TsmSeamPasses() - before >= Steps.Length,
            "the decode steps did not run on the event seams");
        Assert.Equal(submitAndWait.Length, events.Length);
        for (int i = 0; i < events.Length; i++)
            Assert.True(events[i].AsSpan().SequenceEqual(submitAndWait[i]),
                $"step {i}: the event seams changed the logits ({(hostHalf ? "half the experts on the host" : "every route held")})");
    }

    /// <summary>
    /// The pinned window (ggml_ops_moe_pinned_window.cpp): the experts outside a tier's fixed slots packed into page-locked host
    /// memory, a step's missed ones copied into window slots, a prompt-width span's streamed from there. The device
    /// computes every route, so the answers are its own but for the order a row's routes are summed in, whatever the slots hold:
    /// a wide window, one a step overflows (the rest streamed), staging of one expert a half (every group boundary), slots
    /// exchanging roles over a long decode, the next layer's predicted experts copied ahead on a second stream. Two runs of one
    /// configuration are the same bits: no step reads a slot or a place before the copy it waits for.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void PinnedWindow_ComputesEveryRouteOnTheDevice_Cuda()
    {
        int[] steps = Enumerable.Range(0, 48).Select(i => (i * 29 + 5) % 250).ToArray();
        float[][] device = Run(BackendType.GgmlCuda, () => { }, LongPrompt, steps, null, null);
        var failures = new List<string>();
        float[][] Pinned(string label, int fixedSlots, int window, bool adapt, long half, bool wantExchange = false, bool ahead = false,
            int places = int.MaxValue)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_MOE_TIER_ADAPT", adapt ? "1" : "0");
            env.Set("TS_MOE_TIER_PREFETCH", ahead ? "6" : "0");
            GgmlBasicOps.MoePinnedWindowStagingForTests(half);
            try
            {
                var before = GgmlBasicOps.MoePinnedWindowCounters();
                var readsBefore = GgmlBasicOps.MoeTierPrefetchStats();
                float[][] rows = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, steps, model =>
                {
                    Assert.Equal(8, model.RegisterExpertTiersForTests(fixedSlots, window, places));
                    Assert.True(model.HasPinnedExpertsForTests, "no layer's experts were packed into page-locked memory");
                }, null);
                var after = GgmlBasicOps.MoePinnedWindowCounters();
                var reads = GgmlBasicOps.MoeTierPrefetchStats();
                double worst = rows.Zip(device, (a, b) => RelativeError(a, b)).Max();
                _output.WriteLine($"{label}: {reads.Reads - readsBefore.Reads} experts read ahead ({reads.Hits - readsBefore.Hits} routed), {after.Fills - before.Fills} window fills, {after.Exchanges - before.Exchanges} exchanges, " +
                    $"{after.Spans - before.Spans} spans streamed ({after.SpanExperts - before.SpanExperts} experts); from the file {after.StepReads - before.StepReads} experts for steps, " +
                    $"{after.SpanReads - before.SpanReads} for spans, {after.AheadReads - before.AheadReads} ahead ({after.AheadRouted - before.AheadRouted} routed), {after.SpanAheadReads - before.SpanAheadReads} ahead of spans ({after.SpanAheadRouted - before.SpanAheadRouted} routed); worst {worst:E3} from the device's experts");
                bool spills = places < Qwen4ExpSyntheticModelBuilder.Experts - fixedSlots;
                if (after.StepReads > before.StepReads != spills || after.SpanReads > before.SpanReads != spills)
                    failures.Add($"{label}: {after.StepReads - before.StepReads} and {after.SpanReads - before.SpanReads} experts read from the file");
                if (after.AheadReads > before.AheadReads != (spills && ahead) || after.AheadRouted > before.AheadRouted != (spills && ahead))
                    failures.Add($"{label}: {after.AheadReads - before.AheadReads} experts read ahead from the file, {after.AheadRouted - before.AheadRouted} routed");
                if (after.SpanAheadReads > before.SpanAheadReads != (spills && ahead) || after.SpanAheadRouted > before.SpanAheadRouted != (spills && ahead))
                    failures.Add($"{label}: {after.SpanAheadReads - before.SpanAheadReads} experts read ahead of a span, {after.SpanAheadRouted - before.SpanAheadRouted} routed");
                // (Slots for every expert are filled at the load.)
                bool misses = fixedSlots + window < Qwen4ExpSyntheticModelBuilder.Experts;
                if (reads.Reads > readsBefore.Reads != (ahead && misses)) failures.Add($"{label}: {reads.Reads - readsBefore.Reads} experts read ahead");
                if (after.Fills > before.Fills != misses) failures.Add($"{label}: {after.Fills - before.Fills} experts copied into the window");
                if (after.Spans > before.Spans != misses) failures.Add($"{label}: {after.Spans - before.Spans} spans streamed");
                if (wantExchange ? after.Exchanges == before.Exchanges : !adapt && after.Exchanges != before.Exchanges)
                    failures.Add($"{label}: {after.Exchanges - before.Exchanges} exchanges");
                if (!(worst <= Bound(BackendType.GgmlCuda))) failures.Add($"{label}: {worst:E3} from the device's experts");
                return rows;
            }
            finally { GgmlBasicOps.MoePinnedWindowStagingForTests(-1); }
        }
        float[][] wide = Pinned("window for every expert", 4, 12, adapt: false, -1);
        float[][] narrow = Pinned("narrow window", 2, 4, adapt: false, -1);
        float[][] again = Pinned("narrow window, again", 2, 4, adapt: false, -1);
        Pinned("one expert a group", 2, 4, adapt: false, 1);
        float[][] exchanged = Pinned("exchanging roles", 4, 4, adapt: true, -1, wantExchange: true);
        float[][] exchangedAgain = Pinned("exchanging roles, again", 4, 4, adapt: true, -1, wantExchange: true);
        float[][] ahead = Pinned("reading ahead", 4, 4, adapt: true, -1, wantExchange: true, ahead: true);
        float[][] aheadAgain = Pinned("reading ahead, again", 4, 4, adapt: true, -1, wantExchange: true, ahead: true);
        // Copies for fewer experts than the fixed slots leave: the others are read from the file, for a step into the place used
        // longest ago, for a span through staging (in one group, and an expert at a time).
        float[][] fromFile = Pinned("experts in the file", 2, 4, adapt: false, -1, places: 8);
        Pinned("experts in the file, one expert a group", 2, 4, adapt: false, 1, places: 8);
        float[][] fromFileTraded = Pinned("experts in the file, exchanging roles and reading ahead", 4, 4, adapt: true, -1, wantExchange: true, ahead: true, places: 8);
        float[][] fromFileOneAhead = Pinned("experts in the file, one expert a group and reading ahead", 2, 4, adapt: false, 1, ahead: true, places: 8);
        float[][] fromFileAgain = Pinned("experts in the file, exchanging roles and reading ahead, again", 4, 4, adapt: true, -1, wantExchange: true, ahead: true, places: 8);
        // (The prompt: a step's read-ahead changes which window slots its experts take, not what they compute.)
        if (!fromFileOneAhead[0].AsSpan().SequenceEqual(narrow[0])) failures.Add("experts in the file, reading ahead of spans: the prompt's row differs");
        for (int i = 0; i < narrow.Length; i++)
        {
            // Where an expert's copy came from is no part of the arithmetic.
            if (!narrow[i].AsSpan().SequenceEqual(fromFile[i])) failures.Add($"experts in the file: row {i} differs from the same window with a copy of each");
            if (!fromFileTraded[i].AsSpan().SequenceEqual(fromFileAgain[i])) failures.Add($"experts in the file, exchanging roles: row {i} differs between two runs");
            if (!ahead[i].AsSpan().SequenceEqual(aheadAgain[i])) failures.Add($"reading ahead: row {i} differs between two runs");
            if (!narrow[i].AsSpan().SequenceEqual(again[i])) failures.Add($"narrow window: row {i} differs between two runs");
            if (!exchanged[i].AsSpan().SequenceEqual(exchangedAgain[i])) failures.Add($"exchanging roles: row {i} differs between two runs");
        }
        Assert.Equal(device.Length, wide.Length);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>Decode steps exchange roles, not only prompt spans: a 40-row prompt promotes at most one expert a layer
    /// (kPromotionsDecode, under kHeatPromptRows), so what comes on top of that is the 48 steps'. A decode graph asks for 8-bit
    /// activations on FP4 products whatever its weights are, and the segment took that for FP4 experts: no decode step of any
    /// model traded an expert or left its result on the device.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void PinnedWindow_DecodeStepsExchangeRoles_Cuda()
    {
        int[] steps = Enumerable.Range(0, 48).Select(i => (i * 29 + 5) % 250).ToArray();
        float[][] device = Run(BackendType.GgmlCuda, () => { }, Prompt, steps, null, null);
        using var env = new NativeEnvScope();
        env.Set("TS_MOE_TIER_ADAPT", "1");
        env.Set("TS_MOE_TIER_PREFETCH", "0");
        var before = GgmlBasicOps.MoePinnedWindowCounters();
        int layers = 0;
        float[][] rows = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, Prompt, steps, model =>
        {
            layers = model.RegisterExpertTiersForTests(4, 4);
            Assert.True(model.HasPinnedExpertsForTests, "no layer's experts were packed into page-locked memory");
        }, null);
        var after = GgmlBasicOps.MoePinnedWindowCounters();
        long exchanges = after.Exchanges - before.Exchanges;
        double worst = rows.Zip(device, (a, b) => RelativeError(a, b)).Max();
        _output.WriteLine($"{exchanges} exchanges over {layers} layers and {steps.Length} steps, {after.Fills - before.Fills} window fills; worst {worst:E3} from the device's experts");
        Assert.True(exchanges > layers, $"{exchanges} exchanges: no more than the prompt's own ({layers} layers)");
        Assert.True(worst <= Bound(BackendType.GgmlCuda), $"{worst:E3} from the device's experts");
    }

    /// <summary>A span the device lacks the memory for (one group graph's allocation fails) starts over in groups half as large
    /// and is still the device's: every layer's span streamed, the answers the device's.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void PinnedWindow_ASpanShortOfMemoryTakesSmallerGroups_Cuda()
    {
        float[][] device = Run(BackendType.GgmlCuda, () => { }, LongPrompt);
        (long Spans, float[][] Rows) Answer(int faults)
        {
            GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamAllocation, faults);
            try
            {
                var before = GgmlBasicOps.MoePinnedWindowCounters();
                float[][] rows = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, model => Assert.Equal(8, model.RegisterExpertTiersForTests(2, 4)));
                return (GgmlBasicOps.MoePinnedWindowCounters().Spans - before.Spans, rows);
            }
            finally { GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamAllocation, 0); }
        }
        var room = Answer(0);
        var shortOnce = Answer(1);
        _output.WriteLine($"{room.Spans} spans streamed with room, {shortOnce.Spans} when one allocation failed");
        Assert.True(room.Spans > 0, "no span streamed");
        Assert.Equal(room.Spans, shortOnce.Spans);
        AssertClose("a span short of memory", shortOnce.Rows, device, Bound(BackendType.GgmlCuda));
    }

    /// <summary>A prompt span of IQ1_M / IQ2 experts on TensorSharp's routed-expert kernels (tsg_routed_ffn.h) instead of ggml-cuda's
    /// products of a stack (TS_GGML_CUDA_ROUTED_FFN=0): every layer's span runs there, slots' routes and streamed ones, and answers
    /// as the device's own experts do. A route's result does not depend on those beside it and a row's are added in one order, so
    /// the groups a span is split into (an expert at a time; halved when the device is short of memory once) and where its experts
    /// came from (the file) change no bit. Without the memory for the kernels at all the layer's span runs untiered.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("IQ1_M", "IQ1_M")]
    [InlineData("IQ1_M", "IQ2_XXS")]
    [InlineData("IQ2_XXS", "IQ2_XS")]
    public void PinnedWindow_RoutedKernelsAnswerAsTheDevice_Cuda(string gateUp, string down)
    {
        const GgmlBasicOps.HostMoeSeamFault streamFault = GgmlBasicOps.HostMoeSeamFault.StreamAllocation;
        // The kernels take widths of whole 256-value blocks.
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"{gateUp}-{down}.gguf"), 16, expertFf: 256,
            expertGateUpType: Enum.Parse<SyntheticGguf.GgmlType>(gateUp), expertDownType: Enum.Parse<SyntheticGguf.GgmlType>(down));
        float[][] device = Run(BackendType.GgmlCuda, () => { }, LongPrompt, Steps, null, null, path);
        var failures = new List<string>();
        float[][] Answer(string label, int wantSpans, int wantKernelSpans, string kernels = "1", int fixedSlots = 2, int window = 4,
            long half = -1, int places = int.MaxValue, GgmlBasicOps.HostMoeSeamFault fault = streamFault, int faults = 0)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_GGML_CUDA_ROUTED_FFN", kernels);
            env.Set("TS_MOE_TIER_ADAPT", "0");
            env.Set("TS_MOE_TIER_PREFETCH", "0");
            GgmlBasicOps.MoePinnedWindowStagingForTests(half);
            GgmlBasicOps.HostMoeInjectSeamFaults(fault, faults);
            try
            {
                var before = GgmlBasicOps.MoePinnedWindowCounters();
                float[][] rows = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, Steps, model =>
                {
                    Assert.Equal(8, model.RegisterExpertTiersForTests(fixedSlots, window, places));
                    Assert.True(model.HasPinnedExpertsForTests, "no layer's experts were packed into page-locked memory");
                }, null, path);
                var after = GgmlBasicOps.MoePinnedWindowCounters();
                long spans = after.Spans - before.Spans, kernelSpans = after.KernelSpans - before.KernelSpans;
                double worst = rows.Zip(device, (a, b) => RelativeError(a, b)).Max();
                _output.WriteLine($"{gateUp}/{down}, {label}: {spans} spans streamed, {kernelSpans} on the kernels; worst {worst:E3} from the device's experts");
                if (spans != wantSpans || kernelSpans != wantKernelSpans)
                    failures.Add($"{label}: {spans} spans streamed (not {wantSpans}), {kernelSpans} on the kernels (not {wantKernelSpans})");
                if (!(worst <= Bound(BackendType.GgmlCuda))) failures.Add($"{label}: {worst:E3} from the device's experts");
                return rows;
            }
            finally
            {
                GgmlBasicOps.HostMoeInjectSeamFaults(fault, 0);
                GgmlBasicOps.MoePinnedWindowStagingForTests(-1);
            }
        }
        float[][] kernel = Answer("the kernels", 8, 8);
        Answer("ggml's products", 8, 0, kernels: "0");
        Answer("the kernels, a slot for every expert", 0, 8, fixedSlots: 4, window: 12);
        foreach (var (label, rows) in new[]
        {
            ("again", Answer("the kernels, again", 8, 8)),
            ("one expert a group", Answer("the kernels, one expert a group", 8, 8, half: 1)),
            ("experts in the file", Answer("the kernels, experts in the file", 8, 8, places: 8)),
            ("short of memory once", Answer("the kernels, short of memory once", 8, 8, faults: 1)),
        })
            for (int i = 0; i < kernel.Length; i++)
                if (!rows[i].AsSpan().SequenceEqual(kernel[i])) failures.Add($"{label}: row {i} differs");
        Answer("no memory for the kernels", 0, 0, faults: int.MaxValue);
        Answer("no staging", 0, 0, fault: GgmlBasicOps.HostMoeSeamFault.StagingAllocation, faults: int.MaxValue);
        Assert.True(failures.Count == 0, $"{gateUp}/{down}: " + string.Join("; ", failures));
    }

    /// <summary>Without page-locked memory (the PinnedUnavailable fault) a tier keeps its fixed slots and the host computes the
    /// rest, and a span whose device staging is not allocated (StagingAllocation) falls back to the host for its routes past the
    /// window, and so does the host where an expert cannot be read from the file (FileRead): all answer within the host
    /// arithmetic's bound.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(GgmlBasicOps.HostMoeSeamFault.FileRead)]
    [InlineData(GgmlBasicOps.HostMoeSeamFault.PinnedUnavailable)]
    [InlineData(GgmlBasicOps.HostMoeSeamFault.StagingAllocation)]
    [InlineData(GgmlBasicOps.HostMoeSeamFault.StreamAllocation)]
    public void PinnedWindow_FallsBackToTheHost_Cuda(GgmlBasicOps.HostMoeSeamFault fault)
    {
        float[][] device = Run(BackendType.GgmlCuda, () => { }, LongPrompt);
        GgmlBasicOps.HostMoeInjectSeamFaults(fault, int.MaxValue);
        try
        {
            float[][] rows = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, model =>
            {
                Assert.Equal(8, model.RegisterExpertTiersForTests(4, 4, fault == GgmlBasicOps.HostMoeSeamFault.FileRead ? 8 : int.MaxValue));
                Assert.Equal(fault != GgmlBasicOps.HostMoeSeamFault.PinnedUnavailable, model.HasPinnedExpertsForTests);
            });
            AssertClose($"pinned window under {fault}", rows, device, Bound(BackendType.GgmlCuda));
        }
        finally
        {
            GgmlBasicOps.HostMoeInjectSeamFaults(fault, 0);
            GgmlBasicOps.MoePinnedWindowStagingForTests(-1);
        }
    }

    /// <summary>The route tail skip (Strata's STRATA_ROUTE_TAIL_SKIP, on by default at rank 7): a decode step does not
    /// read or compute a missed expert that every row routes only at a low rank. The fixture routes 4 experts a token,
    /// so the test lowers the rank to 2. With a window too small for the routes, decode steps skip some (the counter)
    /// and stay close to the exact answer; the prompt (a prompt-width batch) never skips, so its logits are the exact
    /// run's bits; and a tier that holds every expert skips nothing (the same bits throughout).</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void RouteTailSkip_SkipsOnlyMissedLowRankRoutesAtDecode_Metal()
    {
        float[][] Answer(string rank, bool allHeld)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_MOE_ROUTE_TAIL_SKIP", rank);
            env.Set("TS_MOE_TAIL_SKIP_MAX_CACHED", "100");
            return Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                int experts = q.ExpertCountForTests;
                Assert.Equal(8, allHeld
                    ? q.RegisterExpertTiersForTests(experts, 0)
                    : q.RegisterExpertTiersForTests(experts / 4, 2));
            });
        }
        float[][] exact = Answer("0", allHeld: false);
        // The counter is a native test hook (-1 where the library was built without them): the bits are compared regardless.
        long before = GgmlBasicOps.MoeTailSkippedRoutes();
        float[][] skipped = Answer("2", allHeld: false);
        long dropped = GgmlBasicOps.MoeTailSkippedRoutes() - before;
        _output.WriteLine(before < 0 ? "routes skipped: no counter (native test hooks not built)" : $"routes skipped: {dropped}");
        if (before >= 0)
            Assert.True(dropped > 0, "no decode step skipped a missed low-rank route");
        Assert.True(skipped[0].AsSpan().SequenceEqual(exact[0]), "the prompt skipped routes (prompt widths compute every route)");
        for (int i = 1; i < skipped.Length; i++)
        {
            Assert.All(skipped[i], v => Assert.True(float.IsFinite(v)));
            _output.WriteLine($"decode {i}: relative error {RelativeError(skipped[i], exact[i]):E3}");
        }

        float[][] heldExact = Answer("0", allHeld: true);
        before = GgmlBasicOps.MoeTailSkippedRoutes();
        float[][] heldSkip = Answer("2", allHeld: true);
        Assert.Equal(0, GgmlBasicOps.MoeTailSkippedRoutes() - before);
        for (int i = 0; i < heldSkip.Length; i++)
            Assert.True(heldSkip[i].AsSpan().SequenceEqual(heldExact[i]), $"row {i}: a tier holding every expert skipped routes");
    }

    /// <summary>A prompt-width span runs its GDN layers' whole mixer (conv, L2 norms, gates, the state scan, the gated norm:
    /// tsg_gdn_blocks.metal on the tensor API, tsm_gdn_prompt.metal after Strata's gdn_prompt elsewhere), its hyper-connection
    /// reads and writes (tsg_step_rows.metal on the tensor API) and its attention over the QSA selection's cells (tsm_qsa_attn)
    /// as nodes of TensorSharp's own, instead of
    /// ggml's ops. The decode steps run ggml's gated delta net on the state the kernels left, so they also prove the conv
    /// history and the state are written in ggml's layout. Only the rounding differs (this fixture amplifies it, the read's
    /// halves most of all), with every expert on the accelerator and with every expert at a host seam, whose Q8_K activations
    /// amplify it again. Rounding can also settle a near-tie of the QSA selection the other way (1.3e-2 on one prompt here, the
    /// managed runtime on the kernels' side), which is no kernel's error: the mixers and hyper-connections run with a budget of
    /// every cell, and the attention over a selection is compared with ggml's over the same one, on a prompt without such a tie
    /// (of 40 prompts, one has it behind the mixers' row scan, two behind their blocks). The counters prove the kernels ran, and
    /// that they did not in the run they are compared with.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("gdn", false)]
    [InlineData("gdn blocks", false)]
    [InlineData("hc", false)]
    [InlineData("gdn,hc", false)]
    [InlineData("gdn blocks,hc", false)]
    [InlineData("gdn,hc", true)]
    [InlineData("gdn blocks,hc", true)]
    [InlineData("attn", false)]
    [InlineData("gdn,hc,attn", false)]
    [InlineData("gdn blocks,hc,attn", false)]
    [InlineData("gdn,hc,attn", true)]
    [InlineData("gdn blocks,hc,attn", true)]
    public void PromptKernels_AnswerAsGgmlsOps_Metal(string kernels, bool hostExperts)
    {
        bool gdn = kernels.Contains("gdn"), blocks = kernels.Contains("blocks"), hc = kernels.Contains("hc"), attn = kernels.Contains("attn");
        // The attention kernels read only F16 caches: the cache type the run had says why no attention pass ran, if none did.
        KvCacheDtype cache = default;
        int parts = GgmlMetalStepKernels.Parts;
        string fixture = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp-prompt.gguf"), attn ? 16 : 512);
        int[] prompt = attn ? Enumerable.Range(0, 160).Select(i => (i * 55 + 8) % 250).ToArray() : LongPrompt;
        (float[][] Rows, long Gdn, long Nodes, long Attn) Answer(bool useGdn, bool useHc, bool useAttn)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_METAL_GDN_PROMPT", useGdn ? "1" : "0");
            env.Set("TS_METAL_QSA_ATTN", useAttn ? "1" : "0");
            env.Set("TS_METAL_QSA_ATTN_MIN_CELLS", "1");   // the fixture's window is a few hundred cells
            GgmlMetalStepKernels.Parts = (useHc ? GgmlMetalStepKernels.HyperConnections : 0) | (useGdn && blocks ? GgmlMetalStepKernels.DeltaNets : 0);
            try
            {
                long layers = GgmlBasicOps.TsmGdnPromptCount(), nodes = GgmlMetalStepKernels.Nodes, passes = GgmlBasicOps.TsmQsaAttnCount();
                float[][] rows = Run(BackendType.GgmlMetal, hostExperts ? MoeCpuOffloadConfig.SetAllLayers : () => { }, prompt, Steps,
                    model => cache = model.KvCacheDtype, null, fixture);
                return (rows, GgmlBasicOps.TsmGdnPromptCount() - layers, GgmlMetalStepKernels.Nodes - nodes, GgmlBasicOps.TsmQsaAttnCount() - passes);
            }
            finally
            {
                GgmlMetalStepKernels.Parts = parts;
            }
        }
        var ggml = Answer(attn && gdn, attn && hc, false);
        var own = Answer(gdn, hc, attn);
        _output.WriteLine($"{own.Gdn} GDN layers, {own.Nodes} nodes, {own.Attn} attention passes ({cache} cache)");
        Assert.Equal((attn ? own.Gdn : 0, attn ? own.Nodes : 0, 0L), (ggml.Gdn, ggml.Nodes, ggml.Attn));
        // The fixture's 8 layers: 6 GDN, 2 QSA, 16 half-layers with a read and a write each, and an n-gram layer. A step of one row
        // leaves the reads to ggml, whose weights here are not the Q8_0 the kernels of few rows take; so does the prompt's for its
        // last one, which only the row that the head reads needs where the experts behind it are the device's. In blocks a GDN
        // layer's prompt is two nodes, and the part that has them makes one node of its decode step too.
        Assert.Equal(gdn ? 6 : 0, own.Gdn);
        Assert.Equal((hc && GgmlMetalStepKernels.Available ? (hostExperts ? 33 : 32) + 16 * Steps.Length : 0)
            + (blocks ? (GgmlMetalStepKernels.PromptBlocksAvailable ? 2 * 6 : 0) + (GgmlMetalStepKernels.DeltaNetsAvailable ? 6 * Steps.Length : 0) : 0), own.Nodes);
        Assert.Equal(attn ? 2 : 0, own.Attn);
        AssertClose($"own {kernels}", own.Rows, ggml.Rows, hostExperts ? 2e-3 : hc && !attn ? 1e-3 : 2e-4);
    }

    /// <summary>A prompt the scheduler feeds in chunks hints each next chunk (IModelArchitecture.PrepareNextPrefillChunk):
    /// the PLE rows of the next chunk are gathered on the thread pool while the current one computes, from the n-gram
    /// history it will have, and the next chunk takes them when its tokens, position and history match. The same rows
    /// either way, so the logits are bit for bit those of gathering each chunk when it runs (PlePrefetchDisabled). A
    /// hint for a chunk that never comes (another request's forward in between) is discarded; a chunk that starts the
    /// hinted one (the scheduler holds a prompt's last token back) takes its leading rows.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void PleRows_PrefetchedForTheNextChunk_AnswerAsGatheredInPlace_Metal()
    {
        int[] first = LongPrompt.Concat(LongPrompt).Take(300).ToArray();
        int[] second = LongPrompt.Reverse().Concat(LongPrompt).Take(300).ToArray();
        float[][] Answer(bool prefetch, bool strayHint, out long hits, int secondLength = 300)
        {
            MoeCpuOffloadConfig.Reset();
            string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp.gguf"), 16);
            using ModelBase model = ModelBase.Create(path, BackendType.GgmlMetal);
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            q.PlePrefetchDisabled = !prefetch;
            model.PrepareNextPrefillChunk(second, first.Length);
            var rows = new List<float[]> { (float[])model.ForwardRefill(first).Clone() };
            if (strayHint)
                model.PrepareNextPrefillChunk(second.Reverse().ToArray(), first.Length + second.Length);
            rows.Add((float[])model.Forward(second.Take(secondLength).ToArray()).Clone());
            foreach (int step in Steps)
                rows.Add((float[])model.Forward(new[] { step }).Clone());
            hits = q.PlePrefetchHitsForTests;
            return rows.ToArray();
        }
        float[][] inPlace = Answer(false, false, out long offHits);
        float[][] prefetched = Answer(true, false, out long onHits);
        float[][] stray = Answer(true, true, out long strayHits);
        float[][] shortInPlace = Answer(false, false, out _, 299);
        float[][] shortPrefetched = Answer(true, false, out long shortHits, 299);
        Assert.Equal(0, offHits);
        Assert.Equal(1, onHits);
        Assert.Equal(1, strayHits);   // the stray hint is gathered, then not taken (the decode steps differ)
        Assert.Equal(1, shortHits);
        for (int i = 0; i < inPlace.Length; i++)
        {
            Assert.True(prefetched[i].AsSpan().SequenceEqual(inPlace[i]), $"row {i}: the prefetched PLE rows changed the logits");
            Assert.True(stray[i].AsSpan().SequenceEqual(inPlace[i]), $"row {i}: a stray hint changed the logits");
            Assert.True(shortPrefetched[i].AsSpan().SequenceEqual(shortInPlace[i]), $"row {i}: a shorter chunk's prefetched rows changed the logits");
        }
    }

    /// <summary>A prompt-width offloaded layer of Q2_0 experts runs on Strata's grouped expert GEMM (tsm::moe_mm_encode).
    /// With its stacks staged by the prefetch, the seam runs the GEMM on the span graph's own tensors (the router's ids
    /// and weights, the FFN input, moe_out) instead of downloading the input, streaming it through a graph of its own and
    /// uploading the result. Same kernels on the same bytes, so the prompt answers bit for bit as the round trip; decode
    /// keeps the host kernels either way.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void PromptExperts_GemmAtTheSeam_AnswerAsTheRoundTrip_Metal()
    {
        string fixture = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp-q2.gguf"), 16,
            expertGateUpType: SyntheticGguf.GgmlType.Q2_0, expertDownType: SyntheticGguf.GgmlType.Q2_0);
        float[][] Answer(string seam, out long gemms, out long seamLayers)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_METAL_MOE_MM_SEAM", seam);
            long mm0 = GgmlBasicOps.TsmMoeMmCount(), seam0 = GgmlBasicOps.MoeMmSeamLayers();
            float[][] rows = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, Steps, null, null, fixture);
            gemms = GgmlBasicOps.TsmMoeMmCount() - mm0;
            seamLayers = GgmlBasicOps.MoeMmSeamLayers() - seam0;
            return rows;
        }
        float[][] roundTrip = Answer("0", out long rtGemms, out long rtSeam);
        float[][] seam = Answer("1", out long seamGemms, out long seamLayers);
        _output.WriteLine($"round trip: {rtGemms} expert GEMMs, {rtSeam} at the seam; seam: {seamGemms} GEMMs, {seamLayers} at the seam");
        Assert.Equal(8, rtGemms);   // the fixture's 8 layers, each through the streamed graph's GEMM
        Assert.Equal(0, rtSeam);
        Assert.Equal(8, seamGemms);
        Assert.Equal(8, seamLayers);
        for (int i = 0; i < seam.Length; i++)
            Assert.True(seam[i].AsSpan().SequenceEqual(roundTrip[i]), $"row {i}: the seam's GEMM changed the logits");
    }

    /// <summary>A prefill-width batch streams every expert an offloaded layer routes into its staging tensor. With a
    /// tier on unified memory, the experts the tier's fixed slots hold are copied from those slots instead of read
    /// from the file (ggml_ops_moe.cpp stage_experts_from_tier); the staged bytes are the same, so the prompt answers
    /// bit for bit as the untiered offload does - every expert in a slot, and half of them (copies and reads mixed).
    /// </summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TieredExperts_StagePrefillFromTheirSlots_Metal()
    {
        float[][] plain = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, LongPrompt);
        foreach (int divisor in new[] { 1, 2 })
        {
            float[][] tiered = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / divisor, 0));
            });
            Assert.True(tiered[0].AsSpan().SequenceEqual(plain[0]),
                $"fixed slots for 1/{divisor} of the experts: the {LongPrompt.Length}-token prompt's staging changed its logits");
        }
    }

    /// <summary>A prompt span of a tiered layer past the window's split keeps its tier through Magnitude's prompt conveyor
    /// (ggml_ops_moe_hot_tier.cpp host_moe_prompt_conveyor): the routes the slots hold run from the slots, the cold experts
    /// are read a group at a time into staging slots, and every route runs on Strata's grouped GEMM, where the span had
    /// streamed the whole layer (staged from the slots and the file) into the same GEMM. Same kernels on the same rows of
    /// the same expert bytes, the routes summed in route order once: the prompt answers bit for bit as the untiered stream,
    /// with fixed slots only and with a window holding some experts, and the decode steps after it as the stream on the
    /// same tier (<c>TS_HOST_MOE_PROMPT_COLD=0</c>). The conveyor takes such a span by default (Q2_0 experts, from 128 rows;
    /// <c>TS_HOST_MOE_PROMPT_COLD=device</c> is the same default); <c>TS_HOST_MOE_TIER_MAX_ROWS=64</c> keeps the 160-token prompt
    /// past the window's split.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void TieredExperts_PromptConveyor_AnswersAsTheStream_Metal()
    {
        string fixture = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp-q2.gguf"), 16,
            expertGateUpType: SyntheticGguf.GgmlType.Q2_0, expertDownType: SyntheticGguf.GgmlType.Q2_0);
        float[][] Answer(string? cold, int fixedDivisor, int windowDivisor, out long spans, out long coldExperts, out long bytes)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_HOST_MOE_PROMPT_COLD", cold);
            env.Set("TS_HOST_MOE_TIER_MAX_ROWS", "64");
            Action<ModelBase>? tiers = null;
            if (fixedDivisor > 0)
                tiers = model =>
                {
                    var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                    int experts = q.ExpertCountForTests;
                    Assert.Equal(8, q.RegisterExpertTiersForTests(experts / fixedDivisor, windowDivisor > 0 ? experts / windowDivisor : 0));
                };
            long[] before = GgmlBasicOps.MoePromptColdCounters();
            float[][] rows = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, Steps, tiers, null, fixture);
            long[] after = GgmlBasicOps.MoePromptColdCounters();
            spans = after[0] - before[0];
            coldExperts = after[4] - before[4];
            bytes = after[5] - before[5];
            return rows;
        }
        float[][] stream = Answer(null, 0, 0, out long streamSpans, out _, out _);
        Assert.Equal(0, streamSpans);
        var failures = new List<string>();
        foreach (var (label, fixedDivisor, windowDivisor) in new[] { ("fixed half", 2, 0), ("fixed quarter, window quarter", 4, 4) })
        {
            float[][] conveyed = Answer("device", fixedDivisor, windowDivisor, out long spans, out long coldExperts, out long bytes);
            float[][] streamed = Answer("0", fixedDivisor, windowDivisor, out long offSpans, out _, out _);
            float[][] byDefault = Answer(null, fixedDivisor, windowDivisor, out long defaultSpans, out _, out _);
            _output.WriteLine($"{label}: {spans} conveyed spans, {coldExperts} cold experts read ({bytes / 1048576.0:F2} MiB); " +
                $"off: {offSpans} spans; by default: {defaultSpans}");
            if (spans != 8) failures.Add($"{label}: {spans} of the 8 layers' prompt spans took the conveyor");
            if (coldExperts <= 0 || bytes <= 0) failures.Add($"{label}: no cold expert was read ({coldExperts}, {bytes} bytes)");
            if (offSpans != 0) failures.Add($"{label}: {offSpans} spans conveyed with TS_HOST_MOE_PROMPT_COLD=0");
            if (defaultSpans != 8) failures.Add($"{label}: {defaultSpans} of the 8 layers' spans conveyed by default");
            for (int i = 0; i < byDefault.Length; i++)
                if (!byDefault[i].AsSpan().SequenceEqual(conveyed[i])) failures.Add($"{label}: row {i} by default differs from the conveyor asked for");
            if (!conveyed[0].AsSpan().SequenceEqual(stream[0])) failures.Add($"{label}: the prompt's logits differ from the untiered stream's");
            if (!streamed[0].AsSpan().SequenceEqual(stream[0])) failures.Add($"{label}: the tiered stream's prompt differs from the untiered one");
            for (int i = 1; i < conveyed.Length; i++)
                if (!conveyed[i].AsSpan().SequenceEqual(streamed[i])) failures.Add($"{label}: decode step {i} differs from the stream's on the same tier");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>A tier with window slots on unified memory splits prompt chunks too (up to
    /// <c>kHostMoeHotTierWindowMaxRows</c>): the fixed slots hold most of a prompt's routes and the window reads the
    /// rest, where streaming would first stage the whole layer (~1.3 s a chunk on Flash Next at any width, which made
    /// every prompt past 64 tokens take ~1.35 s to its first token). With a window that holds every route the split
    /// computes every expert from the slots on the accelerator's own kernels, so the 160-token prompt answers as the
    /// all-accelerator span, and as the streamed prompt it replaces. No layer stages: the prefetch counter does not move
    /// unless <c>TS_HOST_MOE_TIER_MAX_ROWS</c> narrows the split back below the prompt.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TieredExperts_WithAWindow_SplitPromptChunks_Metal()
    {
        float[][] device = Run(BackendType.GgmlMetal, () => { }, UntiedPrompt);
        float[][] Tiered(string? maxRows, out long staged)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_HOST_MOE_TIER_MAX_ROWS", maxRows);
            long before = GgmlBasicOps.MoeStagePrefetchHits();
            float[][] rows = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, UntiedPrompt, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                int experts = q.ExpertCountForTests;
                Assert.Equal(8, q.RegisterExpertTiersForTests(experts / 4, experts - experts / 4));
            });
            staged = GgmlBasicOps.MoeStagePrefetchHits() - before;
            return rows;
        }
        float[][] split = Tiered(null, out long splitStaged);
        float[][] streamed = Tiered("64", out long streamedStaged);
        Assert.Equal(0, splitStaged);
        Assert.True(streamedStaged >= 2, $"the narrowed split did not stream the {LongPrompt.Length}-token prompt");
        AssertClose("windowed tier, prompt split", split, device, StreamsApart);
        // Streaming stages the layer and computes its experts on other kernels, so the two prompts differ in
        // rounding (4.3e-5 at the prefill on an M5 Pro), which this fixture amplifies; with the router on ggml-metal's
        // fused top-k chain (q4e_metal_fusions) one decode step measured 1.4e-4, every argmax equal.
        AssertClose("windowed tier, prompt split vs streamed", split, streamed, 3e-4);
    }

    /// <summary>A prompt-width split whose routes overflow the window (one fixed slot and three window slots for four
    /// routes a token here)
    /// computes the overflow on the accelerator too, its experts staged by explicit reads into the one staging buffer,
    /// rather than on the host decode kernel in blocks of 8 rows, which read every overflow expert again per block
    /// (3.2-3.7 s a 1024-token span of Strata's records prompt). So the prompt answers as the all-accelerator span far
    /// inside the host bound; the decode steps still put their overflow on the host.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TieredExperts_PromptOverflow_RunsOnTheAccelerator_Metal()
    {
        // (Every row of the prompt goes through the last layer's experts, as with a tier: one row alone takes other kernels.)
        float[][] device = Run(BackendType.GgmlMetal, () => { }, UntiedPrompt, model => ((StandardDecoderModel)model).LastLayerPruningDisabledForTests = true);
        // (2, 2) leaves rows with three overflow routes, which ggml-metal's MUL_MAT_ID has no kernel for: they are
        // padded to four (an abort before the padding).
        foreach (var (fixedSlots, window) in new[] { (1, 3), (2, 2) })
        {
            long before = GgmlBasicOps.MoeStageBorrows();
            float[][] narrow = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, UntiedPrompt, model =>
                Assert.Equal(8, model.RegisterExpertTiersForTests(fixedSlots, window)));
            long borrows = GgmlBasicOps.MoeStageBorrows() - before;
            _output.WriteLine($"{fixedSlots} fixed + {window} window slots: staging borrows {borrows}");
            Assert.True(borrows >= 8,
                $"the {LongPrompt.Length}-token prompt's overflow did not run on the accelerator ({borrows} borrows)");
            AssertClose($"{fixedSlots}+{window} slots, prompt overflow on the accelerator", new[] { narrow[0] }, new[] { device[0] }, StreamsApart);
            AssertClose($"{fixedSlots}+{window} slots, decode overflow on the host", narrow, device,
                Bound(BackendType.GgmlMetal));
        }
    }

    /// <summary>A prompt-width pass stages the next offloaded layer's experts on a thread while the accelerator runs
    /// the current one (ggml_ops_moe.cpp moe_stage_prefetch_start), and the layer's MoE graph binds them instead of
    /// staging its own. The staged bytes are the same, so the prompt answers bit for bit as staging each layer when it
    /// runs - every expert offloaded, and with half of them in tier slots (copied from the slots ahead). The hit counter
    /// proves the prefetched stacks were the ones used.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void PromptExpertPrefetch_AnswersAsStagingEachLayer_Metal()
    {
        foreach (bool tiered in new[] { false, true })
        {
            float[][] Answer(string prefetch)
            {
                using var env = new NativeEnvScope();
                env.Set("TS_HOST_MOE_STAGE_PREFETCH", prefetch);
                return Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, model =>
                {
                    if (!tiered) return;
                    var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                    Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 2, 0));
                });
            }
            float[][] eachLayer = Answer("0");
            long before = GgmlBasicOps.MoeStagePrefetchHits();
            float[][] prefetched = Answer("1");
            Assert.True(GgmlBasicOps.MoeStagePrefetchHits() - before >= 2,
                $"the {LongPrompt.Length}-token prompt's layers did not take prefetched experts (tiered={tiered})");
            for (int i = 0; i < prefetched.Length; i++)
                Assert.True(prefetched[i].AsSpan().SequenceEqual(eachLayer[i]),
                    $"row {i}: prefetched experts changed the logits (tiered={tiered})");
        }
    }

    /// <summary>A prompt-sized gather of the on-disk PLE n-gram table reads its rows with one pread each on the native
    /// I/O team (Qwen4ExpModel.ReadPleRowsPacked, TSGgml_HostReadRows) instead of faulting each row through the mapping.
    /// The rows are the same bytes, so the prompt answers bit for bit as reading the mapping; the I/O layer's read bytes
    /// prove the explicit reads ran.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void PleRows_ReadExplicitly_AnswerAsTheMapping_Metal()
    {
        float[][] Answer(bool explicitRead, out long readBytes)
        {
            long before = GgmlBasicOps.HostExpertIoStats().ReadBytes;
            float[][] rows = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                q.PleExplicitReadDisabled = !explicitRead;
                Assert.True(q.EnableHostExpertIoForTests(256L << 20), "the mapping could not be registered for explicit reads");
            });
            readBytes = GgmlBasicOps.HostExpertIoStats().ReadBytes - before;
            return rows;
        }
        float[][] mapping = Answer(false, out long mappingBytes);
        float[][] explicitRows = Answer(true, out long explicitBytes);
        Assert.True(explicitBytes > mappingBytes, $"no PLE rows were read explicitly ({explicitBytes} vs {mappingBytes} bytes)");
        for (int i = 0; i < explicitRows.Length; i++)
            Assert.True(explicitRows[i].AsSpan().SequenceEqual(mapping[i]), $"row {i}: explicitly read PLE rows changed the logits");
    }

    /// <summary>A file registered for the rows of its n-gram table alone (a load on a Mac whose experts are not read explicitly:
    /// ModelBase.EnableExplicitTableReads) has its experts read through the mapping, those of a tier's window too, although the
    /// budget of an expert cache stands: an earlier model's stays. Registered for its experts as well, later, it serves them.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    [InlineData(true)]
    public void AFileReadForItsTableAlone_ServesNoExperts_Metal(bool tiers)
    {
        (long Bytes, long Slices, float[][] Rows) Reads(params bool[] experts)
        {
            var before = GgmlBasicOps.HostExpertIoStats();
            float[][] rows = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                Assert.True(q.EnableHostExpertIoForTests(256L << 20), "the mapping could not be registered for explicit reads");
                foreach ((IntPtr at, long length, string path) in q.MappedRegionsForTests)
                {
                    GgmlBasicOps.HostExpertIoUnregister(at);
                    foreach (bool own in experts) Assert.True(GgmlBasicOps.HostExpertIoRegister(at, length, path, own), GgmlBasicOps.LastNativeError());
                }
                if (tiers) Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 8, q.ExpertCountForTests / 2));
            });
            var after = GgmlBasicOps.HostExpertIoStats();
            return (after.ReadBytes - before.ReadBytes, after.Hits + after.Misses - before.Hits - before.Misses, rows);
        }
        (long table, long none, float[][] mapped) = Reads(false);
        Assert.True(table > 0 && none == 0, $"{table} bytes of the table's rows read explicitly, {none} slices of experts");
        foreach (bool[] registered in new[] { new[] { true }, new[] { false, true }, new[] { true, false } })
        {
            (long both, long served, float[][] read) = Reads(registered);
            Assert.True(both > table && (tiers || served > 0), $"{both} bytes read explicitly, {served} slices of experts asked of the cache");
            for (int i = 0; i < mapped.Length; i++) Assert.True(mapped[i].AsSpan().SequenceEqual(read[i]), $"row {i} differs");
        }
    }

    /// <summary>A model that releases what the backend keeps for some of its file's bytes while it serves (GLM-5.3 Flash
    /// drops its absorbed MLA rows' device copies at load) keeps the file registered for explicit reads: the tier's window
    /// misses are still read with preads in flight, not copied from the mapping on one thread, and answer as before. The
    /// release had dropped the whole file's registration (HostExpertIoRegistrationTests). Disposed and loaded again, the model
    /// leaves no descriptor open on its file.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TieredExperts_ReleasingBytesInsideTheFile_KeepsWindowReadsExplicit_Metal()
    {
        string fixture = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp-release.gguf"), 16);
        int idle = HostExpertIoRegistrationTests.OpenDescriptorsOf(fixture);
        float[][] Answer(bool release, out long readBytes)
        {
            long before = GgmlBasicOps.HostExpertIoStats().ReadBytes;
            IntPtr mapping = IntPtr.Zero;
            float[][] rows = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, Steps, model =>
            {
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                Assert.True(q.EnableHostExpertIoForTests(256L << 20), "the mapping could not be registered for explicit reads");
                // A few fixed slots and a window, so the prompt and the decode steps read window misses.
                Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 8, q.ExpertCountForTests / 2));
                mapping = q.MappedRegionsForTests[0].Base;
                if (release)
                {
                    // Bytes inside the file's header: no weight's copy is keyed there, and nothing of the model changes.
                    GgmlBasicOps.ReleaseHostRanges(new[] { (mapping + 8, 1L) }, Array.Empty<IntPtr>());
                    GgmlBasicOps.InvalidateHostBuffer(mapping + 16);
                }
            }, _ => AssertStillRegistered(mapping, release), fixture);
            readBytes = GgmlBasicOps.HostExpertIoStats().ReadBytes - before;
            Assert.Equal(idle, HostExpertIoRegistrationTests.OpenDescriptorsOf(fixture));
            return rows;
        }
        float[][] kept = Answer(false, out long keptBytes);
        float[][] released = Answer(true, out long releasedBytes);
        _output.WriteLine($"explicit reads: {keptBytes} bytes, {releasedBytes} after the release");
        Assert.True(keptBytes > 0, "the tier's window read nothing explicitly");
        // The counter is the process's (another class's explicit reads may land in it): the release's own run read about as much.
        Assert.True(releasedBytes * 2 >= keptBytes,
            $"after a range inside the file was released, {releasedBytes} bytes were read explicitly against {keptBytes} without it");
        for (int i = 0; i < released.Length; i++)
            Assert.True(released[i].AsSpan().SequenceEqual(kept[i]), $"row {i}: the release changed the logits");
    }

    /// <summary>The model file is still registered for explicit reads once the steps ran (TSGgml_HostReadRows reads nothing
    /// from a mapping that is not).</summary>
    private static unsafe void AssertStillRegistered(IntPtr mapping, bool released)
    {
        var row = new byte[64];
        fixed (byte* dst = row)
            Assert.True(GgmlBasicOps.HostReadRows(mapping, row.Length, new[] { 0 }, (IntPtr)dst),
                $"the model file is no longer registered for explicit reads{(released ? " after a range inside it was released" : "")}");
    }

    /// <summary>A batched verify-width span (here a 4-token prefill) reads up to two window misses a
    /// row in the background while the accelerator computes the routes its slots already hold, then
    /// computes those after a second cut (host_moe_build_hot_part's overlap group). Only the
    /// order the routes are summed in changes, so with a window wide enough for every route the
    /// answer still matches the all-accelerator span far inside the host bound; a misread or
    /// half-written slot would not.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TieredExperts_VerifyWidthOverlap_Metal()
    {
        // The overlap group is MUL_MAT_ID's; the grouped tsm kernels read a window's misses before they run.
        _nativeEnv.Set("TS_METAL_MOE", "0");
        int[] verifyWidth = Prompt.Take(4).ToArray();
        float[][] device = Run(BackendType.GgmlMetal, () => { }, verifyWidth);
        long deferred = 0;
        float[][] overlapped = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, verifyWidth, model =>
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 4, q.ExpertCountForTests));
        }, _ => deferred = GgmlBasicOps.MoeHotTierStats().Deferred);
        Assert.True(deferred > 0, "no window miss was read in the background");
        AssertClose("tier, verify-width overlap", overlapped, device, 1e-4);
    }

    /// <summary>Strata's read-ahead: at each seam the next layer's router, applied to this layer's FFN input, names
    /// the experts the next tier will likely miss, and they are read into its window while the accelerator works. A
    /// slot holds the expert's bytes wherever it came from, so with the route tail skip off (it decides on what the
    /// slots hold) decoding answers as without the read-ahead; the counters show it read and was used. Both ways a tier
    /// computes its routes on ggml_metal: Strata's tier kernels, and ggml's MUL_MAT_ID (the formats those do not take).</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("1")]
    [InlineData("0")]
    public void TieredExperts_ReadAhead_AnswersAsWithout_Metal(string tierKernels)
    {
        _nativeEnv.Set("TS_METAL_MOE", tierKernels);
        _nativeEnv.Set("TS_MOE_ROUTE_TAIL_SKIP", "0");
        Action<ModelBase> smallTier = model =>
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            // A few fixed slots and a window, so decode steps miss and the read-ahead has something to read.
            Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 8, q.ExpertCountForTests / 2));
        };
        _nativeEnv.Set("TS_MOE_TIER_PREFETCH", "0");
        long readsBefore = GgmlBasicOps.MoeTierPrefetchStats().Reads;
        float[][] without = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, smallTier, null);
        Assert.Equal(readsBefore, GgmlBasicOps.MoeTierPrefetchStats().Reads);

        _nativeEnv.Set("TS_MOE_TIER_PREFETCH", "6");
        var before = GgmlBasicOps.MoeTierPrefetchStats();
        float[][] with = Run(BackendType.GgmlMetal, MoeCpuOffloadConfig.SetAllLayers, Prompt, smallTier, null);
        var after = GgmlBasicOps.MoeTierPrefetchStats();
        _output.WriteLine($"read ahead {after.Reads - before.Reads}, used {after.Hits - before.Hits}, failed {after.Failed - before.Failed}");
        Assert.True(after.Reads > before.Reads, "the read-ahead read nothing");
        Assert.True(after.Hits > before.Hits, "no expert read ahead was routed to");
        Assert.Equal(before.Failed, after.Failed);
        AssertClose("tier, read-ahead", with, without, 1e-5);
    }

    /// <summary>Discrete VRAM: fixed slots only (no host-writable window), the rest of every
    /// route on the host. Prefill (40 tokens) runs the batched expert kernels on the slots.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TieredExperts_AnswerAsTheAccelerator_Cuda()
    {
        float[][] device = Run(BackendType.GgmlCuda, () => { });
        float[][] tiered = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, Prompt, model =>
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 2, 0));
        });
        AssertClose("tier, fixed slots only (CUDA)", tiered, device, Bound(BackendType.GgmlCuda));
    }

    /// <summary>A 100-token prompt is wider than a discrete GPU tier's old 64-row split and narrower than the 128 rows
    /// the seam streams from, so it ran every route of every layer on the host (ggml_cuda Flash Next: 1.1-1.4 s for a
    /// 73-76 token prompt against 0.27-0.29 s at 64 rows). The tier now splits up to the streaming width: the slots
    /// compute their routes on the GPU, the host the rest, and the prompt answers as the all-accelerator span.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TieredExperts_SplitASpanNarrowerThanTheStreamingWidth_Cuda()
    {
        int[] prompt = Enumerable.Range(0, 100).Select(i => (i * 29 + 3) % 250).ToArray();
        float[][] device = Run(BackendType.GgmlCuda, () => { }, prompt);
        float[][] tiered = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, prompt, model =>
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 2, 0));
        });
        AssertClose("tier, fixed slots only, 100-row prompt split (CUDA)", tiered, device, Bound(BackendType.GgmlCuda));
    }

    /// <summary>
    /// A chunked prompt's chunks read nothing past the last layer: the prompt's last token runs alone and reads the head
    /// (StandardDecoderModel.Forward). The last MoE layer's host seam has nothing to compute in them, so its pause leaves
    /// those steps, as ggml leaves that layer's device nodes out. It had run anyway, every route of the chunk on the host,
    /// the tier part being unreached too ("the tier part is not in the step's graph": Qwen3.8 Flash Next's layer 47 over
    /// the first 4,096 rows of a longer prompt); on ggml_metal a chunk of 8 rows or fewer, whose tier routes tsm computes at
    /// the seam, failed its step ("tsm: an unbound tensor": the seam enqueued the unplaced tier part). A 134-token prompt in
    /// 64-row chunks (the last of 5 rows) with every layer at a host seam, tiered and not: the last layer's seams route the
    /// prompt's last token and the decode steps only, the first layer's every token; no layer is computed untiered; and the
    /// answers are the accelerator's within the host bound. The walk leaves such a layer's experts out before a graph is built,
    /// so it does so with that switched off (<see cref="StandardDecoderModel.UnreadStreamPruningDisabledForTests"/>) as well.
    /// </summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void ChunkedPrompt_RunsNoSeamItsChunksDoNotRead_Cpu() => ChunkedPromptRunsNoUnreadSeam(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void ChunkedPrompt_RunsNoSeamItsChunksDoNotRead_Metal() => ChunkedPromptRunsNoUnreadSeam(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void ChunkedPrompt_RunsNoSeamItsChunksDoNotRead_Cuda() => ChunkedPromptRunsNoUnreadSeam(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ChunkedPrompt_RunsNoSeamItsChunksDoNotRead_Vulkan() => ChunkedPromptRunsNoUnreadSeam(BackendType.GgmlVulkan);

    private void ChunkedPromptRunsNoUnreadSeam(BackendType backend)
    {
        // Two 64-row chunks and a 5-row one (tsm's seam width), then the last token.
        const int chunk = 64;
        int[] prompt = LongPrompt[..(2 * chunk + 6)];
        static void Chunked(ModelBase model) => ((StandardDecoderModel)model).PromptChunkTokensForTests = chunk;
        static long[] Routes(ModelBase model) => Enumerable.Range(0, model.Config.NumLayers)
            .Select(l => model.RoutingCountsForTests(l) is ulong[] counts ? (long)counts.Aggregate(0UL, (a, c) => a + c) : 0).ToArray();
        float[][] device = Run(backend, () => { }, prompt, Chunked);
        long used = Qwen4ExpSyntheticModelBuilder.ExpertsUsed;
        var failures = new List<string>();
        foreach (var (tiered, emitted) in new[] { (false, false), (true, false), (false, true), (true, true) })
        {
            long[] before = null, routes = null;
            long[] guards = GgmlBasicOps.HostMoeSeamGuards();
            float[][] rows = Run(backend, MoeCpuOffloadConfig.SetAllLayers, prompt, model =>
            {
                Chunked(model);
                ((StandardDecoderModel)model).UnreadStreamPruningDisabledForTests = emitted;
                var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                if (tiered) Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 2, 0));
                before = Routes(model);
            }, model => routes = Routes(model).Zip(before, (after, at) => after - at).ToArray());
            long untiered = GgmlBasicOps.HostMoeSeamGuards()[0] - guards[0], dropped = GgmlBasicOps.HostMoeSeamGuards()[1] - guards[1];
            int last = routes.Length - 1;
            string run = (tiered ? "tiered" : "untiered") + (emitted ? ", the last layer emitted" : "");
            _output.WriteLine($"{run} on {backend}: routes by layer {string.Join(", ", routes)}; {dropped} pause(s) dropped, " +
                $"{untiered} seam(s) computed untiered");
            // Every layer but the last routes every token (no pause whose result a later layer reads is dropped); the last, the
            // prompt's last token and the steps.
            for (int l = 0; l < last; l++)
                if (routes[l] != used * (prompt.Length + Steps.Length))
                    failures.Add($"{run}: layer {l} routed {routes[l]}, not {used * (prompt.Length + Steps.Length)}");
            if (routes[last] != used * (1 + Steps.Length))
                failures.Add($"{run}: layer {last} routed {routes[last]}, not {used * (1 + Steps.Length)} (the last token and the steps)");
            if (dropped > 0 != emitted) failures.Add($"{run}: {dropped} pause(s) dropped");
            if (untiered != 0) failures.Add($"{run}: {untiered} seam(s) computed a layer untiered");
            if (failures.Count == 0) AssertClose($"{run}, chunked prompt", rows, device, Bound(backend));
        }
        Assert.True(failures.Count == 0, $"qwen4exp on {backend}: " + string.Join("; ", failures));
    }

    /// <summary>Adaptive fixed slots (<c>TS_MOE_TIER_ADAPT=1</c>, discrete VRAM): 96 decode steps over a
    /// few repeating tokens concentrate the routing on experts the initial slots (ids 0..n/4-1) mostly
    /// do not hold. Every 32 seams the hottest of them are copied into the coldest slots, so more
    /// routes land in slots than with the slots fixed, and a swapped-in slot must hold exactly that
    /// expert's bytes: the logits stay within the host bound of the all-accelerator span.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void AdaptiveSlots_FollowTheRoutesAndStillAnswerAsTheAccelerator_Cuda()
    {
        int[] steps = Enumerable.Range(0, 96).Select(i => 40 + (i * 7) % 5).ToArray();
        float[][] device = Run(BackendType.GgmlCuda, () => { }, Prompt, steps, null, null);
        long fixedHits = 0, adaptiveHits = 0;
        void Register(ModelBase model)
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 4, 0));
        }
        float[][] fixedRows = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, Prompt, steps, Register,
            _ => fixedHits = GgmlBasicOps.MoeHotTierStats().Hits);
        float[][] adaptive;
        using (var env = new NativeEnvScope())
        {
            env.Set("TS_MOE_TIER_ADAPT", "1");
            adaptive = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, Prompt, steps, Register,
                _ => adaptiveHits = GgmlBasicOps.MoeHotTierStats().Hits);
        }
        _output.WriteLine($"slot hits: fixed {fixedHits}, adaptive {adaptiveHits}");
        Assert.True(adaptiveHits > fixedHits, $"adaptive slots held no more routes ({adaptiveHits} vs {fixedHits})");
        // 96 steps on random weights meet near-ties (one measured at a normal 5.7e-3 step): a
        // differing argmax must be one the step's own deviation explains.
        AssertClose("tier, fixed slots (long decode)", fixedRows, device, Bound(BackendType.GgmlCuda),
            allowExplainedTies: true);
        AssertClose("tier, adaptive slots", adaptive, device, Bound(BackendType.GgmlCuda),
            allowExplainedTies: true);
    }

    /// <summary>An adaptive swap copies its incoming expert from the source on the seam's critical path, so it takes only an
    /// expert whose source pages are all in memory: one the page cache dropped would be read from disk there (DeepSeek V4.1's
    /// 9.1 MB experts at 25 ms a swap on a SATA disk). With every source reading as evicted (the SwapSourceEvicted fault) the
    /// same 96 steps make no swap, count each one left out, and answer bit for bit as fixed slots do; with the sources in
    /// memory they swap (AdaptiveSlots_FollowTheRoutesAndStillAnswerAsTheAccelerator_Cuda).</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void AdaptiveSwapsLeaveOutExpertsWhoseSourceIsNotInMemory_Cuda() => AdaptiveSwapsNeedResidentSources(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void AdaptiveSwapsLeaveOutExpertsWhoseSourceIsNotInMemory_Vulkan() => AdaptiveSwapsNeedResidentSources(BackendType.GgmlVulkan);

    private void AdaptiveSwapsNeedResidentSources(BackendType backend)
    {
        int[] steps = Enumerable.Range(0, 96).Select(i => 40 + (i * 7) % 5).ToArray();
        void Register(ModelBase model)
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 4, 0));
        }
        float[][] fixedRows = Run(backend, MoeCpuOffloadConfig.SetAllLayers, Prompt, steps, Register, null);
        long[] before = GgmlBasicOps.MoeOffloadCounters(), resident, evictedCounts;
        float[][] adaptive, evicted, waited = null;
        long waitedSwaps = 0;
        using (var env = new NativeEnvScope())
        {
            env.Set("TS_MOE_TIER_ADAPT", "1");
            adaptive = Run(backend, MoeCpuOffloadConfig.SetAllLayers, Prompt, steps, Register, null);
            resident = GgmlBasicOps.MoeOffloadCounters();
            if (backend == BackendType.GgmlVulkan)
            {
                // A discrete Vulkan device queues the swaps' copies through pinned memory (host_moe_seam_set); without it
                // they are synchronous writes. The same swaps, the same bytes.
                GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.PinnedUnavailable, int.MaxValue);
                try
                {
                    waited = Run(backend, MoeCpuOffloadConfig.SetAllLayers, Prompt, steps, Register, null);
                }
                finally
                {
                    GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.PinnedUnavailable, 0);
                }
                long[] afterWaited = GgmlBasicOps.MoeOffloadCounters();
                waitedSwaps = afterWaited[4] - resident[4];
                resident = afterWaited;
            }
            GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.SwapSourceEvicted, int.MaxValue);
            try
            {
                evicted = Run(backend, MoeCpuOffloadConfig.SetAllLayers, Prompt, steps, Register, null);
            }
            finally
            {
                GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.SwapSourceEvicted, 0);
            }
            evictedCounts = GgmlBasicOps.MoeOffloadCounters();
        }
        long swaps = resident[4] - before[4], swapsEvicted = evictedCounts[4] - resident[4];
        long leftOut = evictedCounts[12] - resident[12];
        _output.WriteLine($"{backend}: sources in memory {swaps} swaps; sources evicted {swapsEvicted} swaps, {leftOut} left out");
        Assert.True(swaps > 0, "the steps made no swap with their sources in memory: the test no longer reaches the case");
        if (waited != null)
        {
            _output.WriteLine($"{backend}: synchronous swap copies {waitedSwaps} swaps");
            Assert.Equal(swaps - waitedSwaps, waitedSwaps);
            for (int i = 0; i < adaptive.Length; i++)
                Assert.True(adaptive[i].AsSpan().SequenceEqual(waited[i]), $"row {i}: queued and synchronous swap copies differ");
        }
        Assert.Equal(0, swapsEvicted);
        Assert.True(leftOut > 0, "no swap was counted as left out");
        for (int i = 0; i < fixedRows.Length; i++)
            Assert.True(fixedRows[i].AsSpan().SequenceEqual(evicted[i]), $"row {i}: the run whose swaps were all left out differs from fixed slots");
    }

    /// <summary>A discrete-VRAM layer plan has no host seam on its resident layers, so a profile built
    /// from the seams alone never covers the model and the next load could never tier it. While
    /// recording, the resident layers' graphs hand their router ids to the same counters: every MoE
    /// layer then counts the same routes, and the logits are those of the plan without recording.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void ResidentLayersRecordTheirRouting_Metal() => ResidentLayersRecordTheirRouting(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void ResidentLayersRecordTheirRouting_Cuda() => ResidentLayersRecordTheirRouting(BackendType.GgmlCuda);

    private void ResidentLayersRecordTheirRouting(BackendType backend)
    {
        var plainTotals = new List<ulong>();
        var totals = new List<ulong>();
        void Collect(ModelBase model, List<ulong> into)
        {
            var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            for (int l = 0; l < q.Config.NumLayers; l++)
                if (q.RoutingCountsForTests(l) is ulong[] counts)
                    into.Add(counts.Aggregate(0UL, (a, c) => a + c));
                else
                    into.Add(0);
        }
        float[][] plain = Run(backend, () => MoeCpuOffloadConfig.SetLayers(4), Prompt,
            model => ((StandardDecoderModel)model).LastLayerPruningDisabledForTests = true,   // as recording does
            m => Collect(m, plainTotals));
        float[][] recorded = Run(backend, () => MoeCpuOffloadConfig.SetLayers(4), Prompt,
            model => model.RecordDeviceRoutesForTests(true),
            model => Collect(model, totals));

        // Without recording only the four host layers count; with it every layer does, alike.
        Assert.Contains(plainTotals, t => t == 0);
        Assert.All(totals, t => Assert.True(t > 0));
        Assert.Single(totals.Distinct());
        Assert.Equal(plainTotals.Max(), totals[0]);
        for (int i = 0; i < plain.Length; i++)
            Assert.Equal(plain[i], recorded[i]);
    }

    /// <summary>
    /// The warm-up of the kernels, and the timing of the steps that a speculation takes, run tokens of no text. A routing profile leaves
    /// their routes out and keeps those of the requests before and behind them. On Qwen3.8-Flash-Next the timing alone routed enough for the
    /// next load to take the profile for a complete one: it read 19 GB of the experts that no text had asked for.
    /// </summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    [InlineData(true)]
    public void MadeUpTokens_StayOutOfTheRoutingProfile_Metal(bool timing)
    {
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), 16);
        string? draft = timing ? Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true) : null;
        int layers = 0;
        MoeRoutingProfile Profile(string name, bool madeUp)
        {
            MoeCpuOffloadConfig.Reset();
            MoeCpuOffloadConfig.SetAllLayers();
            string file = Path.Combine(_dir, name);
            _env.Set("TENSORSHARP_MOE_PROFILE", file);
            using (var model = new Qwen4ExpRuntimeModel(target, BackendType.GgmlMetal, draftModelPath: draft))
            {
                layers = model.Config.NumLayers;
                model.ForwardRefill(Prompt);
                model.ResetKVCache();
                if (madeUp)
                {
                    if (timing) Assert.True(TimeSpeculation(model));
                    else model.WarmUpKernels();
                    for (int l = 0; l < layers; l++) Assert.DoesNotContain(model.RoutingCountsForTests(l) ?? [], count => count > 0);
                }
                model.ForwardRefill(LongPrompt);
            }
            MoeRoutingProfile? profile = MoeRoutingProfile.TryLoad(file, "qwen4exp-fixture", layers, Qwen4ExpSyntheticModelBuilder.Experts);
            _env.Set("TENSORSHARP_MOE_PROFILE", null);
            return Assert.IsType<MoeRoutingProfile>(profile);
        }
        bool TimeSpeculation(ModelBase model)
        {
            model.PrepareSpeculation(new TensorSharp.Runtime.Speculative.SpeculationOptions { Enabled = true }, Path.Combine(_dir, "costs"));
            return ((StandardDecoderModel)model).SpecCostTable != null;
        }
        MoeRoutingProfile plain = Profile("plain.json", madeUp: false), with = Profile("with.json", madeUp: true);
        for (int l = 0; l < layers; l++)
        {
            Assert.Contains(plain.Counts(l).ToArray(), count => count > 0);
            Assert.Equal(plain.Counts(l).ToArray(), with.Counts(l).ToArray());
        }
    }

    /// <summary>A 160-token prefill streams each offloaded layer's experts to the accelerator. The
    /// seam then reads a result the stream path published through an asynchronous download on
    /// Metal; before the drain was added it passed on the PREVIOUS layer's expert output (relative error 2e-2
    /// at 16 tokens, a race at long prompts). Same kernels as the in-span chain, so on Metal the bound is
    /// tight. On ggml-cuda the two paths round in different places, so each is held to an F32 reference
    /// instead (<see cref="StreamedExactShare"/>).</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void StreamedPrefill_AnswersAsTheAccelerator_Metal() => StreamedPrefill(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void StreamedPrefill_AnswersAsTheAccelerator_Cuda() => StreamedPrefill(BackendType.GgmlCuda);

    /// <summary>
    /// A tiered layer's prompt span on ggml_cuda (160 tokens, past the 128-row stream threshold; fixed slots for half the
    /// experts) gives the routes its tier does not hold to the whole-stack stream or to the prompt conveyor, per layer and step
    /// (ggml_ops_moe.cpp, prompt_cold_span_impl). With <c>TS_HOST_MOE_PROMPT_COLD</c> unset:
    /// <list type="bullet">
    /// <item>where the stream fits, its stacks lock and its measured rate beats the conveyor's, the stream takes every span and
    /// the conveyor none (main's default conveyed them all), answering as the conveyor's spans do and as the all-accelerator
    /// span does, within the ggml-cuda bound;</item>
    /// <item>where the conveyor's rate is the better one, the conveyor takes them, bit for bit as an explicit
    /// <c>TS_HOST_MOE_PROMPT_COLD=device</c>, which keeps the conveyor whatever the rates say;</item>
    /// <item><c>TS_HOST_MOE_PROMPT_COLD=0</c> streams whatever the rates say, without the choice: the span leaves the tier and its
    /// prompt row is the untiered stream's, bit for bit;</item>
    /// <item>with no rates, the spans measure both paths (the conveyor's first), then choose.</item>
    /// </list>
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TieredPromptSpans_TakeTheWholeStackStreamWhereItFitsAndMeasuresFaster_Cuda()
    {
        float[][] Tiered(string? cold, (double Stream, double Cold) rates, out long[] choice, out long conveyed)
        {
            using var env = new NativeEnvScope();
            env.Set("TS_HOST_MOE_PROMPT_COLD", cold);
            GgmlBasicOps.MoePromptStreamRatesForTests(rates.Stream, rates.Cold);
            long[] choiceBefore = GgmlBasicOps.MoePromptStreamChoiceCounters();
            long conveyedBefore = GgmlBasicOps.MoePromptColdCounters()[0];
            try
            {
                float[][] rows = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, LongPrompt, model =>
                {
                    var q = Assert.IsType<Qwen4ExpRuntimeModel>(model);
                    Assert.Equal(8, q.RegisterExpertTiersForTests(q.ExpertCountForTests / 2, 0));
                });
                choice = GgmlBasicOps.MoePromptStreamChoiceCounters().Zip(choiceBefore, (a, b) => a - b).ToArray();
                conveyed = GgmlBasicOps.MoePromptColdCounters()[0] - conveyedBefore;
                return rows;
            }
            finally
            {
                if (rates.Stream > 0) GgmlBasicOps.MoePromptStreamRatesForTests(0, 0);
            }
        }
        var streamFaster = (Stream: 0.01, Cold: 1.0);
        var coldFaster = (Stream: 1.0, Cold: 0.01);
        float[][] device = Run(BackendType.GgmlCuda, () => { }, LongPrompt);
        float[][] untiered = Run(BackendType.GgmlCuda, MoeCpuOffloadConfig.SetAllLayers, LongPrompt);
        float[][] streamed = Tiered(null, streamFaster, out long[] streamChoice, out long streamConveyed);
        float[][] conveyed = Tiered(null, coldFaster, out long[] coldChoice, out long coldConveyed);
        float[][] forcedDevice = Tiered("device", streamFaster, out long[] deviceChoice, out long deviceConveyed);
        float[][] forcedOff = Tiered("0", coldFaster, out long[] offChoice, out long offConveyed);
        float[][] measured = Tiered(null, (0, 0), out long[] measuredChoice, out long measuredConveyed);
        var rates = GgmlBasicOps.MoePromptStreamRates();
        GgmlBasicOps.MoePromptStreamRatesForTests(0, 0);
        string Counts(long[] c, long n) => $"{c[0]} spans chosen: {c[1]} streamed, {c[2]} conveyed, {c[3]} no room, {c[4]} unlocked; {n} conveyor spans";
        _output.WriteLine($"stream faster: {Counts(streamChoice, streamConveyed)}");
        _output.WriteLine($"conveyor faster: {Counts(coldChoice, coldConveyed)}");
        _output.WriteLine($"=device: {Counts(deviceChoice, deviceConveyed)}");
        _output.WriteLine($"=0: {Counts(offChoice, offConveyed)}");
        _output.WriteLine($"measured: {Counts(measuredChoice, measuredConveyed)}; stream {rates.StreamNsPerByte:E3} ns/B over {rates.StreamCalls} " +
            $"calls, conveyor {rates.ColdNsPerByte:E3} ns/B over {rates.ColdCalls}");

        var failures = new List<string>();
        if (!(streamChoice[0] > 0 && streamChoice[1] == streamChoice[0] && streamConveyed == 0))
            failures.Add($"stream faster: {Counts(streamChoice, streamConveyed)} (want every span streamed)");
        if (!(coldChoice[0] > 0 && coldChoice[2] == coldChoice[0] && coldChoice[1] == 0 && coldConveyed == coldChoice[0]))
            failures.Add($"conveyor faster: {Counts(coldChoice, coldConveyed)} (want every span conveyed)");
        if (!(deviceChoice[0] == 0 && deviceConveyed == coldConveyed))
            failures.Add($"=device: {Counts(deviceChoice, deviceConveyed)} (want the conveyor without the choice)");
        if (!(offChoice[0] == 0 && offConveyed == 0))
            failures.Add($"=0: {Counts(offChoice, offConveyed)} (want neither the choice nor the conveyor)");
        if (!(measuredChoice[2] >= 2 && measuredChoice[1] >= 2 && rates.StreamCalls >= 2 && rates.ColdCalls >= 2
              && rates.StreamNsPerByte > 0 && rates.ColdNsPerByte > 0))
            failures.Add($"measured: {Counts(measuredChoice, measuredConveyed)}, rates {rates} (want both paths measured)");
        for (int i = 0; i < conveyed.Length; i++)
            if (!conveyed[i].AsSpan().SequenceEqual(forcedDevice[i])) failures.Add($"row {i}: the conveyor by measure differs from =device");
        if (!forcedOff[0].AsSpan().SequenceEqual(untiered[0])) failures.Add("=0: the prompt row differs from the untiered stream's");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
        AssertClose("tiered prompt, the stream vs the conveyor", streamed, conveyed, Bound(BackendType.GgmlCuda));
        AssertClose("tiered prompt, the stream", streamed, device, Bound(BackendType.GgmlCuda));
        AssertClose("tiered prompt, measured", measured, device, Bound(BackendType.GgmlCuda));
    }

    /// <summary>One run of the fixture on the tiered plan a later launch takes (<see cref="RunTieredPlan"/>): its rows, what the
    /// load's page-locking did, the choice counters' movement over the run, the conveyor's spans, and the first span's path.</summary>
    private sealed record TieredPlanRun(float[][] Rows, ModelBase.TierStreamLockSummary? Lock, long[] Choice, long Conveyed, int FirstPath);

    /// <summary>
    /// The fixture loaded on the tiered plan a later launch takes: a routing profile covers it (every layer 28,000 routes,
    /// expert e 2,500 - 100 e of them) and the device plan keeps four of its eight layers' experts, so every layer runs its
    /// routed experts at a host seam beside a tier of its most-routed ones, and the load page-locks the stacks its prompt spans
    /// stream (ModelBase.LockTieredStacksForPromptStreaming). <paramref name="rates"/> (stream, conveyor ns per byte) are held
    /// through the run; (0, 0) leaves them to be measured from scratch.
    /// </summary>
    private TieredPlanRun RunTieredPlan(string? cold, (double Stream, double Cold) rates, Action? beforeLoad = null,
        long? reserve = null, Action? afterLoad = null)
    {
        // Written afresh for every load: a load merges its own routing into the profile at dispose, and a profile that moved
        // would move the next load's tiers (and with them the decode rows' arithmetic).
        UseTieredPlanProfile();
        StandardDecoderModel.PlanResidentExpertLayersForTests.Value = Qwen4ExpSyntheticModelBuilder.Layers / 2;
        StandardDecoderModel.TierStreamLockReserveForTests.Value = reserve;
        using var env = new NativeEnvScope();
        env.Set("TS_HOST_MOE_PROMPT_COLD", cold);
        GgmlBasicOps.MoePromptStreamRatesForTests(rates.Stream, rates.Cold);
        long[] choiceBefore = GgmlBasicOps.MoePromptStreamChoiceCounters();
        long conveyedBefore = GgmlBasicOps.MoePromptColdCounters()[0];
        ModelBase.TierStreamLockSummary? locked = null;
        try
        {
            beforeLoad?.Invoke();
            float[][] rows = Run(BackendType.GgmlCuda, () => { }, LongPrompt, model =>
            {
                Assert.NotNull(((StandardDecoderModel)model).ExpertOnHostForTests);   // the automatic plan put every layer at a seam
                locked = model.TierStreamLockForTests;
                afterLoad?.Invoke();
            });
            long[] choice = GgmlBasicOps.MoePromptStreamChoiceCounters().Zip(choiceBefore, (a, b) => a - b).ToArray();
            return new TieredPlanRun(rows, locked, choice, GgmlBasicOps.MoePromptColdCounters()[0] - conveyedBefore,
                GgmlBasicOps.MoePromptStreamRates().FirstPath);
        }
        finally
        {
            GgmlBasicOps.MoePromptStreamRatesForTests(0, 0);
            StandardDecoderModel.PlanResidentExpertLayersForTests.Value = null;
            StandardDecoderModel.TierStreamLockReserveForTests.Value = null;
            _env.Set("TENSORSHARP_MOE_PROFILE", null);
        }
    }

    /// <summary>Every layer 28,000 routes, expert e 2,500 - 100 e of them, as the profile the next load reads.</summary>
    private void UseTieredPlanProfile()
    {
        string profile = Path.Combine(_dir, "tiered-plan-profile.json");
        var p = new MoeRoutingProfile("qwen4exp-fixture", Qwen4ExpSyntheticModelBuilder.Layers, Qwen4ExpSyntheticModelBuilder.Experts);
        var counts = Enumerable.Range(0, Qwen4ExpSyntheticModelBuilder.Experts).Select(e => (ulong)(2500 - 100 * e)).ToArray();
        for (int l = 0; l < Qwen4ExpSyntheticModelBuilder.Layers; l++) p.Add(l, counts);
        File.Delete(profile);
        Assert.True(p.TrySave(profile));
        _env.Set("TENSORSHARP_MOE_PROFILE", profile);
    }

    /// <summary>
    /// The experts an automatic plan places in a layer's device tier are the ones the expert host leaves to the device. The
    /// plan's field was renamed in 9c353afc4 while the host kept reading another, always null: on direct CUDA the tiers took
    /// their device memory and every route still ran on the host. Over two stages too, each with its own host and tier.
    /// </summary>
    [CudaFact]
    public void PlannedTiersReachTheExpertHost_DirectCuda() => PlannedTiersReachTheExpertHost(1);

    [MultiCudaFact(2)]
    public void PlannedTiersReachTheExpertHostOfEveryStage_DirectCuda() => PlannedTiersReachTheExpertHost(2);

    private void PlannedTiersReachTheExpertHost(int stages)
    {
        int layers = Qwen4ExpSyntheticModelBuilder.Layers, experts = Qwen4ExpSyntheticModelBuilder.Experts;
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp.gguf"), 16);
        (float[][] Rows, long HostRoutes) Load(bool tiers)
        {
            UseTieredPlanProfile();
            _env.Set("TS_MOE_HOT_TIER", tiers ? "1" : "0");
            StandardDecoderModel.PlanResidentExpertLayersForTests.Value = layers / stages / 2;
            try
            {
                using var model = new Qwen4ExpRuntimeModel(path, BackendType.Cuda, layerSplitDegree: stages);
                model.RouteTailSkipForTests = (0, 100);
                Assert.Contains(true, model.ExpertOnHostForTests);
                if (tiers)
                    for (int l = 0; l < layers; l++)
                    {
                        int[] tier = model.PlannedTierForTests(l);
                        Assert.True(tier is { Length: > 0 } && tier.Length < experts, $"layer {l}: no tier planned");
                        for (int e = 0; e < experts; e++)
                            Assert.True(model.ExpertHostForTests(l).IsResident(l, e) == tier.Contains(e), $"layer {l}, expert {e}: the host and the plan differ");
                    }
                var rows = new List<float[]> { (float[])model.ForwardRefill(Prompt).Clone() };
                foreach (int t in Steps) rows.Add((float[])model.Forward(new[] { t }).Clone());
                return (rows.ToArray(), model.ExpertHostCountsForTests.HostRoutes);
            }
            finally
            {
                StandardDecoderModel.PlanResidentExpertLayersForTests.Value = null;
                _env.Set("TS_MOE_HOT_TIER", null);
                _env.Set("TENSORSHARP_MOE_PROFILE", null);
            }
        }
        (float[][] tiered, long tieredRoutes) = Load(true);
        (float[][] whole, long wholeRoutes) = Load(false);
        _output.WriteLine($"{stages} stage(s): {tieredRoutes} host routes beside the tiers, {wholeRoutes} with half the layers' experts on the host");
        AssertClose("planned tiers against whole layers", tiered, whole, Bound(BackendType.GgmlCuda));
    }

    /// <summary>A layer split's stages on ggml_cuda plan their tiers as one device does (before, a layer split never took one and
    /// recorded no routing): every layer at a host seam beside its own device's tier, and a load without a profile records one
    /// that covers both stages.</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void StagesPlanTheirTiers_Cuda()
    {
        int layers = Qwen4ExpSyntheticModelBuilder.Layers;
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp.gguf"), 16);
        (float[][] Rows, long Hits, int Tiered) Load(Action<Qwen4ExpRuntimeModel>? done = null)
        {
            StandardDecoderModel.PlanResidentExpertLayersForTests.Value = layers / 4;
            try
            {
                using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda, layerSplitDegree: 2);
                int tiered = Enumerable.Range(0, layers).Count(l => model.PlannedTierForTests(l) is { Length: > 0 });
                long before = GgmlBasicOps.MoeOffloadCounters()[0];
                var rows = new List<float[]> { (float[])model.ForwardRefill(Prompt).Clone() };
                foreach (int t in Steps) rows.Add((float[])model.Forward(new[] { t }).Clone());
                done?.Invoke(model);
                return (rows.ToArray(), GgmlBasicOps.MoeOffloadCounters()[0] - before, tiered);
            }
            finally { StandardDecoderModel.PlanResidentExpertLayersForTests.Value = null; }
        }
        string recorded = Path.Combine(_dir, "recorded-profile.json");
        _env.Set("TENSORSHARP_MOE_PROFILE", recorded);
        var recording = Load();
        Assert.Equal(0, recording.Tiered);
        MoeRoutingProfile? profile = MoeRoutingProfile.TryLoad(recorded, "qwen4exp-fixture", layers, Qwen4ExpSyntheticModelBuilder.Experts);
        Assert.NotNull(profile);
        for (int l = 0; l < layers; l++) Assert.True(profile!.Counts(l).ToArray().Sum(c => (long)c) > 0, $"layer {l}'s routing was not recorded");
        UseTieredPlanProfile();
        var tiered = Load();
        _env.Set("TENSORSHARP_MOE_PROFILE", null);
        _output.WriteLine($"{tiered.Tiered} of {layers} layers tiered, {tiered.Hits} routes served by the tiers");
        Assert.Equal(layers, tiered.Tiered);
        Assert.True(tiered.Hits > 0, "no route was served by a tier");
        AssertClose("two stages' tiers against whole layers", tiered.Rows, recording.Rows, Bound(BackendType.GgmlCuda));
    }

    private static string Describe(TieredPlanRun r) =>
        $"locked {(r.Lock is { } l ? $"{l.Locked} of {l.Tiered} layers ({l.Bytes} bytes; {l.DoesNotFit} do not fit, {l.NotLocked} not locked; " +
            $"{l.Required} bytes required, {l.Free} free less a {l.Reserve} reserve)" : "nothing")}; " +
        $"{r.Choice[0]} spans chosen: {r.Choice[1]} streamed, {r.Choice[2]} conveyed, {r.Choice[3]} no room, {r.Choice[4]} unlocked, " +
        $"{r.Choice[5]} bytes locked inside spans; {r.Conveyed} conveyor spans; first span {r.FirstPath switch { 1 => "streamed", 2 => "conveyed", _ => "none" }}";

    /// <summary>
    /// A later launch's tiered plan page-locks the tiered layers' expert stacks at load, before the model serves
    /// (ModelBase.LockTieredStacksForPromptStreaming), where their prompt spans' whole-stack stream fits the device: the first
    /// request no longer locks them on its critical path (Qwen4-35B-A3B UD-Q4_K_M at 16 GB on an RTX A5000: 17.7 GiB, the first
    /// request's TTFT 11.1-13.3 s against 5.0-5.5 s). With no measured rates, the first prompt span streams (a locked layer's
    /// stream is measured first) and no span locks anything itself. A reload in the same process (the first load's locks went
    /// with it) locks again and streams bit for bit as the first load. With <c>TS_HOST_MOE_PROMPT_COLD=device</c> the load
    /// locks nothing and every span takes the conveyor.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TieredLoad_PageLocksTheStreamedStacksSoTheFirstPromptSpanStreams_Cuda()
    {
        var streamFaster = (Stream: 0.01, Cold: 1.0);
        TieredPlanRun first = RunTieredPlan(null, (0, 0));
        TieredPlanRun held = RunTieredPlan(null, streamFaster), reload = RunTieredPlan(null, streamFaster);
        TieredPlanRun device = RunTieredPlan("device", streamFaster);
        foreach (var (label, r) in new[] { ("measured", first), ("held", held), ("reload", reload), ("=device", device) })
            _output.WriteLine($"{label}: {Describe(r)}");
        var failures = new List<string>();
        foreach (var (label, r) in new[] { ("measured", first), ("held", held), ("reload", reload) })
        {
            if (!(r.Lock is { } l && l.Tiered == Qwen4ExpSyntheticModelBuilder.Layers && l.Locked == l.Tiered && l.Bytes > 0))
                failures.Add($"{label}: the load did not lock every tiered layer's stacks ({Describe(r)})");
            if (r.Choice[5] != 0) failures.Add($"{label}: spans locked {r.Choice[5]} bytes themselves");
            if (r.Choice[1] <= 0) failures.Add($"{label}: no span streamed");
        }
        if (first.FirstPath != 1) failures.Add($"measured: the first span did not stream ({Describe(first)})");
        foreach (var (label, r) in new[] { ("held", held), ("reload", reload) })
            if (!(r.Choice[1] == r.Choice[0] && r.Conveyed == 0)) failures.Add($"{label}: not every span streamed ({Describe(r)})");
        for (int i = 0; i < held.Rows.Length; i++)
            if (!reload.Rows[i].AsSpan().SequenceEqual(held.Rows[i])) failures.Add($"row {i}: the reload differs from the first load");
        if (!(device.Lock == null && device.Choice[0] == 0 && device.Conveyed > 0))
            failures.Add($"=device: {Describe(device)} (want no locking and the conveyor)");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
        AssertClose("tiered load, the first prompt measured", first.Rows, device.Rows, Bound(BackendType.GgmlCuda));
    }

    /// <summary>
    /// The load-time locking keeps the pin budget's rails and never locks a stack whose stream does not fit, and every layer it
    /// leaves unlocked keeps the conveyor, even with rates that favour the stream:
    /// <list type="bullet">
    /// <item>a budget for about half the layers' stacks: the load locks those and stops ("host pinning stopped at"); the locked
    /// layers' spans stream and the others' take the conveyor (declined as unlocked);</item>
    /// <item>a budget below one stack: nothing locked, every span conveyed, bit for bit as <c>TS_HOST_MOE_PROMPT_COLD=device</c>;</item>
    /// <item>a stream plan that finds no room (the StreamNoRoom fault, as DeepSeek V4.1's 3.0-3.7 GB stacks beside an A40's tier):
    /// nothing locked, every span conveyed, bit for bit as <c>=device</c> under the same fault;</item>
    /// <item>a stream that fits the room the load sees but not what the runtime's own allocations leave (a reserve 64 MiB past the
    /// free bytes, the step graphs' and caches' stand-in; the stream then finds no room at run time, the fault injected after the
    /// load): nothing locked, every span conveyed, bit for bit as <c>=device</c> under the same fault - where the load had
    /// planned against the free bytes alone, as DeepSeek V4.1 on an A40 did (9 layers locked, 27.1 GiB, then 3,485 MiB required
    /// against 309 free and 3,165 reusable at run time); with the reserve 64 MiB short of the free bytes, every layer locks.</item>
    /// </list>
    /// One of the fixture's eight layers takes no choice: layer 2's experts are larger (IQ4_XS and Q8_0), so the profile's budget
    /// gives it a tier smaller than a row's routes, the step graph builds no tier part for its prompt span, and the span streams
    /// untiered on the ordinary path (which, with no room, runs on the host: hence =device under the same fault).
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TieredLoad_LocksOnlyWhatFitsAndTheBudgetAllows_TheRestKeepTheConveyor_Cuda()
    {
        var streamFaster = (Stream: 0.01, Cold: 1.0);
        TieredPlanRun full = RunTieredPlan(null, streamFaster);
        TieredPlanRun device = RunTieredPlan("device", streamFaster);
        Assert.True(full.Lock is { Locked: > 1 }, $"the unconstrained load locked too little to split: {Describe(full)}");
        long perLayer = full.Lock.Value.Bytes / full.Lock.Value.Locked;
        TieredPlanRun Budget(long bytes)
        {
            try { return RunTieredPlan(null, streamFaster, () => GgmlBasicOps.HostPinBudgetForTests(GgmlBasicOps.HostPinnedBytes() + bytes)); }
            finally { GgmlBasicOps.HostPinBudgetForTests(-1); }
        }
        TieredPlanRun half = Budget(perLayer * Qwen4ExpSyntheticModelBuilder.Layers / 2 + perLayer / 2), none = Budget(1);
        TieredPlanRun NoRoom(string? cold)
        {
            try { return RunTieredPlan(cold, streamFaster, () => GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamNoRoom, int.MaxValue)); }
            finally { GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamNoRoom, 0); }
        }
        TieredPlanRun noRoom = NoRoom(null), noRoomDevice = NoRoom("device");
        // The runtime's allocations leave no room for the stream: the load's reserve past the free bytes, the fault at run time.
        long free = full.Lock.Value.Free, margin = 64L << 20;
        TieredPlanRun RunTimeNoRoom(string? cold, long reserve)
        {
            try
            {
                return RunTieredPlan(cold, streamFaster, reserve: reserve,
                    afterLoad: () => GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamNoRoom, int.MaxValue));
            }
            finally { GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamNoRoom, 0); }
        }
        TieredPlanRun reserved = RunTimeNoRoom(null, free + margin), reservedDevice = RunTimeNoRoom("device", free + margin);
        TieredPlanRun roomy = RunTieredPlan(null, streamFaster, reserve: Math.Max(0, free - margin));
        foreach (var (label, r) in new[] { ("unconstrained", full), ("half budget", half), ("no budget", none), ("no room", noRoom),
                     ("=device", device), ("=device, no room", noRoomDevice), ("reserve past the free bytes", reserved),
                     ("=device, no room at run time", reservedDevice), ("reserve short of the free bytes", roomy) })
            _output.WriteLine($"{label}: {Describe(r)}");
        var failures = new List<string>();
        // Every span the choice saw either streamed (a locked layer) or was declined as unlocked and conveyed: none had no room
        // and none locked anything itself. (The untiered layer's span is not the choice's.)
        if (!(half.Lock is { } h && h.Locked >= 1 && h.NotLocked >= 1 && h.Locked + h.NotLocked == h.Tiered && h.DoesNotFit == 0
              && half.Choice[1] >= 1 && half.Choice[1] <= h.Locked && half.Choice[2] >= 1 && half.Choice[4] == half.Choice[2]
              && half.Choice[4] <= h.NotLocked && half.Choice[1] + half.Choice[2] == half.Choice[0] && half.Choice[3] == 0
              && half.Choice[5] == 0))
            failures.Add($"half budget: {Describe(half)} (want the locked layers streamed, the rest conveyed as unlocked)");
        if (!(none.Lock is { } n && n.Locked == 0 && n.NotLocked == n.Tiered && n.Bytes == 0 && none.Choice[1] == 0
              && none.Conveyed == none.Choice[0] && none.Choice[0] > 0))
            failures.Add($"no budget: {Describe(none)} (want nothing locked and every span conveyed)");
        if (!(noRoom.Lock is { } nr && nr.Locked == 0 && nr.DoesNotFit == nr.Tiered && nr.Bytes == 0 && noRoom.Choice[1] == 0
              && noRoom.Choice[3] == noRoom.Choice[0] && noRoom.Conveyed == noRoom.Choice[0] && noRoom.Choice[0] > 0))
            failures.Add($"no room: {Describe(noRoom)} (want nothing locked and every span conveyed)");
        if (!(noRoomDevice.Lock == null && noRoomDevice.Choice[0] == 0 && noRoomDevice.Conveyed == noRoom.Conveyed))
            failures.Add($"=device, no room: {Describe(noRoomDevice)}");
        if (!(reserved.Lock is { } rs && rs.Locked == 0 && rs.DoesNotFit == rs.Tiered && rs.Bytes == 0 && rs.Required <= rs.Free && rs.Required > rs.Free - rs.Reserve
              && reserved.Choice[0] > 0 && reserved.Choice[1] == 0 && reserved.Choice[3] == reserved.Choice[0] && reserved.Choice[6] == 0
              && reserved.Conveyed == reserved.Choice[0]))
            failures.Add($"reserve past the free bytes: {Describe(reserved)} (want nothing locked, every span conveyed, none declined while locked)");
        if (!(roomy.Lock is { } ry && ry.Locked == ry.Tiered && ry.Bytes > 0 && roomy.Choice[5] == 0))
            failures.Add($"reserve short of the free bytes: {Describe(roomy)} (want every layer locked)");
        for (int i = 0; i < device.Rows.Length; i++)
        {
            if (!none.Rows[i].AsSpan().SequenceEqual(device.Rows[i])) failures.Add($"no budget: row {i} differs from =device");
            if (!noRoom.Rows[i].AsSpan().SequenceEqual(noRoomDevice.Rows[i])) failures.Add($"no room: row {i} differs from =device under the same fault");
            if (!reserved.Rows[i].AsSpan().SequenceEqual(reservedDevice.Rows[i]))
                failures.Add($"reserve past the free bytes: row {i} differs from =device under the same fault");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
        AssertClose("tiered load, half the stacks locked", half.Rows, device.Rows, Bound(BackendType.GgmlCuda));
    }

    private void StreamedPrefill(BackendType backend)
    {
        int[] prompt = backend == BackendType.GgmlMetal ? UntiedPrompt : LongPrompt;
        float[][] device = Run(backend, () => { }, prompt);
        float[][] all = Run(backend, MoeCpuOffloadConfig.SetAllLayers, prompt);
        CheckGraphReference(backend, "prefill160-device", device);
        CheckGraphReference(backend, "prefill160-host8", all);
        if (backend == BackendType.GgmlCuda)
            AssertNoFurtherFromExact("--cpu-moe, streamed prefill", all, device, ExactAnswer(prompt));
        else
            AssertClose("--cpu-moe, streamed prefill", all, device, Bound(backend));
    }

    /// <summary>
    /// How much further from the F32 reference (<see cref="ExactAnswer"/>) than the all-accelerator span a streamed prefill
    /// on ggml-cuda may be, row by row (the prefill row, then each decode step): a ratio of the two rows' relative L2
    /// errors.
    /// <list type="bullet">
    /// <item>Why a reference. ggml-cuda rounds the two paths in different places. Both quantize activations to Q8_1 for the
    /// expert and projection products (MMQ). The all-accelerator span's prefill row also carries the F16 cache's rounding,
    /// which the streamed span's does not: on an A40 (sm_86) the prefill row is 2.25e-2 from F32 for the span and 1.48e-2
    /// streamed, and with an F32 cache 1.43e-2 and 1.46e-2 (the managed kernels' own Q8 products 1.37e-2).
    /// The decode rows are 5.0e-3 to 6.8e-3 for both. So the two paths are 2.03e-2 apart at the prefill row, the sum of two
    /// correct roundings, and over the 2e-2 bound set on the legacy engine (streamed rows up to 1.5e-2 on an A40). A bound on
    /// their distance wide enough for both roundings would pass a defect of the same size.</item>
    /// <item>The share. On the A40, over the test's fixture and three variants of it (BF16 experts, F32 projections, an F32
    /// cache: 28 rows), the streamed row is at most 1.073 times the span's (1.054 on the test's own fixture). 1.25 leaves
    /// 3.4 times that excess.</item>
    /// <item>What it catches. A defect that adds an error e independent of the rounding fails once sqrt(s^2 + e^2) passes
    /// 1.25 times the span's error d, at e above 0.75 d: about 4.5e-3 at the decode rows, which read the streamed prefill's
    /// state. Measured on the A40: an error added to the true streamed answer, in a fixed random direction, passes at 0.5
    /// times the span's error on every row (worst 1.22) and fails from 0.75 (1.33); a streamed run that routes each token
    /// to 3 experts where the model routes 4 fails at 6.0 times, with its argmax unchanged at every row.</item>
    /// </list>
    /// </summary>
    internal const double StreamedExactShare = 1.25;

    /// <summary>The model's answer under exact arithmetic: the managed backend multiplying every block-format weight's
    /// exactly dequantized values by F32 rows (StandardDecoderModel.FloatProductsForTests), with an F32 KV cache.</summary>
    private float[][] ExactAnswer(int[] prompt)
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        return Run(BackendType.Cpu, () => { }, prompt, model => ((StandardDecoderModel)model).FloatProductsForTests = true);
    }

    /// <summary>Row by row: the streamed answer's and the span's relative L2 errors against <paramref name="exact"/>, the
    /// streamed one at most <see cref="StreamedExactShare"/> times the span's, and the two taking the same argmax.</summary>
    private void AssertNoFurtherFromExact(string what, float[][] streamed, float[][] device, float[][] exact)
    {
        Assert.Equal(exact.Length, streamed.Length);
        Assert.Equal(exact.Length, device.Length);
        var failures = new List<string>();
        for (int i = 0; i < exact.Length; i++)
        {
            Assert.All(streamed[i], v => Assert.True(float.IsFinite(v)));
            double s = RelativeError(streamed[i], exact[i]), d = RelativeError(device[i], exact[i]);
            string row = i == 0 ? "prefill" : $"decode {i}";
            _output.WriteLine($"{what} {row}: relative error against F32 {s:E3}, the all-accelerator span's {d:E3} " +
                $"({s / d:F3}x); argmax {ArgMax(streamed[i])} vs {ArgMax(device[i])} (F32 {ArgMax(exact[i])})");
            Assert.Equal(ArgMax(device[i]), ArgMax(streamed[i]));
            if (s > StreamedExactShare * d)
                failures.Add($"{row}: {s:E3} against the span's {d:E3} ({s / d:F3}x)");
        }
        Assert.True(failures.Count == 0,
            $"{what} is further from F32 than the all-accelerator span by more than {StreamedExactShare}x: {string.Join("; ", failures)}");
    }

    // The native environment switches are cached once per process. The validation tool
    // runs fresh graph/optimized/pinned processes and supplies the graph's complete logits
    // here, so a wider CPU-versus-GPU quantization bound cannot hide a kernel regression.
    private void CheckGraphReference(BackendType backend, string scenario, float[][] logits)
    {
        string fileName = $"{backend}-{scenario}.json";
        string captureDir = Environment.GetEnvironmentVariable("TS_TEST_OFFLOAD_CAPTURE_DIR");
        if (!string.IsNullOrEmpty(captureDir))
        {
            Directory.CreateDirectory(captureDir);
            File.WriteAllText(Path.Combine(captureDir, fileName), JsonSerializer.Serialize(logits));
        }
        string referenceDir = Environment.GetEnvironmentVariable("TS_TEST_OFFLOAD_REFERENCE_DIR");
        if (!string.IsNullOrEmpty(referenceDir))
        {
            float[][] reference = JsonSerializer.Deserialize<float[][]>(
                File.ReadAllText(Path.Combine(referenceDir, fileName)))!;
            AssertClose($"host graph reference: {scenario}", logits, reference, 1e-6);
        }
    }

    /// <summary>TensorAgent's desktop default K/V cache is q8_0. Qwen4ExpModel's token span could not read it and loaded an
    /// f16 cache instead; the runtime keeps the q8_0 cache it was asked for (its attention reads quantized caches on
    /// Metal at f16 speed), QSA layers included, and answers within the cache's rounding of an f16 run.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void AQuantizedKvRequest_RunsOnTheQuantizedCache_Metal()
    {
        KvCacheDtype restoreDtype = KvCacheDtypeConfig.Current;
        bool restoreExplicit = KvCacheDtypeConfig.IsExplicitlySet;
        try
        {
            float[][] f16 = Run(BackendType.GgmlMetal, () => KvCacheDtypeConfig.Set(KvCacheDtype.F16));
            float[][] q8 = Run(BackendType.GgmlMetal, () => KvCacheDtypeConfig.Set(KvCacheDtype.Q8_0), Prompt,
                model => Assert.Equal(KvCacheDtype.Q8_0, model.KvCacheDtype));
            AssertClose("--kv-cache-dtype q8_0", q8, f16, 2e-2);
            for (int i = 0; i < q8.Length; i++)
                Assert.Equal(Array.IndexOf(f16[i], f16[i].Max()), Array.IndexOf(q8[i], q8[i].Max()));
        }
        finally
        {
            KvCacheDtypeConfig.RestoreForTests(restoreDtype, restoreExplicit);
        }
    }

    /// <param name="allowExplainedTies">Accept a differing argmax when the expected logits rank the
    /// actual choice within twice the step's largest absolute deviation of the expected maximum: a
    /// near-tie the measured error explains, not a wrong answer.</param>
    private void AssertClose(string what, float[][] actual, float[][] expected, double bound,
        bool allowExplainedTies = false)
    {
        Assert.Equal(expected.Length, actual.Length);
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].Length, actual[i].Length);
            Assert.All(actual[i], v => Assert.True(float.IsFinite(v)));
            double err = RelativeError(actual[i], expected[i]);
            worst = Math.Max(worst, err);
            _output.WriteLine($"{what} {(i == 0 ? "prefill" : $"decode {i}")}: relative error {err:E3}, " +
                $"argmax {ArgMax(actual[i])} vs {ArgMax(expected[i])}");
            int want = ArgMax(expected[i]), got = ArgMax(actual[i]);
            if (allowExplainedTies && want != got)
            {
                double deviation = 0;
                for (int v = 0; v < expected[i].Length; v++)
                    deviation = Math.Max(deviation, Math.Abs(actual[i][v] - expected[i][v]));
                double gap = expected[i][want] - expected[i][got];
                _output.WriteLine($"  near-tie: expected gap {gap:E3}, largest deviation {deviation:E3}");
                Assert.True(gap <= 2 * deviation, $"{what}: argmax {got} vs {want} with a gap of {gap:E3}, " +
                    $"more than twice the step's deviation {deviation:E3}");
                continue;
            }
            Assert.Equal(want, got);
        }
        Assert.True(worst <= bound, $"{what} strayed {worst:E3} from the all-accelerator span");
    }

    /// <summary>--backend mlx is refused before anything is mapped, naming the backend that runs the
    /// model; it used to die with an Int32 overflow while wrapping the 28.8 GB n-gram table.</summary>
    [Fact]
    public void Mlx_IsRefusedUpFront_WithTheBackendThatRunsIt()
    {
        var ctx = new TensorSharp.Models.Architecture.ModelCreateContext(
            Path.Combine(_dir, "never-opened.gguf"), BackendType.Mlx, probe: null);
        var ex = Assert.Throws<NotSupportedException>(() => Qwen4ExpArchitecture.Descriptor.Factory(ctx));
        Assert.Contains("--backend ggml_metal", ex.Message);
        Assert.False(File.Exists(ctx.GgufPath));
    }

    // ---------------------------------------------------------------- the placement plan

    private const long GB = 1_000_000_000L;

    /// <summary>The shipped UD-Q2_K_XL: 48 layers of 0.957 GB of experts and ~4.0 GB of everything
    /// else the span binds, on a 48 GiB M5 Pro (40.2 GB Metal working set).</summary>
    [Fact]
    public void Plan_On48GiBMac_OffloadsTheLeadingLayers()
    {
        long[] experts = Enumerable.Repeat(957_000_000L, 48).ToArray();
        int onDevice = ExpertPlacementPlanner.PlanDeviceExpertLayers(experts, 4 * GB, 40_200_000_000L, 51_539_607_552L);
        _output.WriteLine($"48 GiB: {onDevice} of 48 layers' experts on the accelerator");
        // Measured best on that Mac: 12-16 wired layers (see OffloadedHotFraction).
        Assert.InRange(onDevice, 12, 18);
    }

    [Fact]
    public void Plan_WhenEverythingFits_KeepsEveryLayer()
    {
        long[] experts = Enumerable.Repeat(957_000_000L, 48).ToArray();
        Assert.Equal(48, ExpertPlacementPlanner.PlanDeviceExpertLayers(experts, 4 * GB, 110 * GB, 137_438_953_472L));
    }

    [Fact]
    public void Plan_NeverExceedsTheWorkingSet()
    {
        long[] experts = Enumerable.Repeat(957_000_000L, 48).ToArray();
        // Plenty of RAM, a small working set: the working set is the binding limit.
        int onDevice = ExpertPlacementPlanner.PlanDeviceExpertLayers(experts, 4 * GB, 20 * GB, 512 * GB);
        long wired = 4 * GB + ExpertPlacementPlanner.DeviceScratchBytes + onDevice * 957_000_000L;
        Assert.True(wired <= 20 * GB - 20 * GB / 16, $"{onDevice} layers wire {wired} bytes");
        Assert.True(wired + 957_000_000L > 20 * GB - 20 * GB / 16, "one more layer would still have fit");
    }

    /// <summary>A DFlash drafter is attached after the Metal plan, into the same working set, so the plan counts its
    /// file and one request's KV ring (unplanned, its 0.45 GB was what 4096-token prompt chunks lacked once a quiet
    /// machine at load sized the tier to the limit). A file it cannot read counts nothing: the attach reports it.</summary>
    [Fact]
    public void ThePlan_CountsADFlashDrafterNamedForTheLoad()
    {
        string path = Path.Combine(Path.GetTempPath(), "ts-dflash-size-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, new byte[12345]);
        try
        {
            Assert.Equal(12345 + ExpertPlacementPlanner.DFlashRingAllowanceBytes, ExpertPlacementPlanner.PendingDFlashDraftBytes(path));
        }
        finally { File.Delete(path); }
        Assert.Equal(0, ExpertPlacementPlanner.PendingDFlashDraftBytes(path));
    }

    [Fact]
    public void Plan_TooSmallForAnyLayer_OffloadsEverything()
        => Assert.Equal(0, ExpertPlacementPlanner.PlanDeviceExpertLayers(
            Enumerable.Repeat(957_000_000L, 48).ToArray(), 4 * GB, 8 * GB, 16 * GB));

    private static int ArgMax(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    private static double RelativeError(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }
}
