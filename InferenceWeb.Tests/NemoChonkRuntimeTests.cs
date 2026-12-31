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
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// <see cref="NemoChonkRuntimeModel"/> (Mistral 5) against <see cref="NemoChonkReference"/>, the double-precision forward written from llama.cpp's
/// graph and Mistral's own code, on the synthetic checkpoints of <see cref="NemoChonkSyntheticModelBuilder"/>: prompts and decode steps on both
/// sides of the indexer's top-k, on every backend.
/// </summary>
public sealed class NemoChonkRuntimeTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-nemochonk-runtime-" + Guid.NewGuid().ToString("N"));
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public NemoChonkRuntimeTests(Xunit.Abstractions.ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    private static NemoChonkRuntimeModel Create(string path, BackendType backend = BackendType.Cpu, string draft = null)
        => new(path, backend, draftModelPath: draft) { GraphLoweringEnabled = true };

    /// <summary>A checkpoint whose vocabulary holds the token ids of the shared speculation, slot, engine and checkpoint scripts.</summary>
    private string ScriptFixture(bool mtp = false, bool everyPick = false)
        => new NemoChonkSyntheticModelBuilder { Vocab = 128, Mtp = mtp, EveryPick = everyPick }.Write(Path.Combine(_dir, $"script-{mtp}-{everyPick}.gguf"));

    private static BackendType Backend(string executor) => executor switch
    {
        "managed" => BackendType.Cpu, "ggml" => TestGates.PinnedGgmlBackend, "mlx" => BackendType.Mlx,
        _ => throw new ArgumentOutOfRangeException(nameof(executor)),
    };

    /// <summary>GPU kernels round a verify window's or a batch's rows apart from a lone row's in the last bits: streams may part where plain
    /// greedy decoding's top two logits are this close (relative), and only to the runner-up.</summary>
    private static double Tie(BackendType backend) => backend is BackendType.Cpu or BackendType.GgmlCpu or BackendType.GgmlMetal ? 0 : 2e-2;

    private static double RelL2(float[] actual, double[] expected)
    {
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            num += d * d;
            den += expected[i] * expected[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    [Fact]
    public void TheFactoryCreatesTheRuntime()
    {
        var builder = new NemoChonkSyntheticModelBuilder();
        string path = builder.Write(Path.Combine(_dir, "factory.gguf"));
        using ModelBase model = ModelBase.Create(path, BackendType.Cpu);
        Assert.IsType<NemoChonkRuntimeModel>(model);
        Assert.Equal(builder.Layers, model.Config.NumLayers);
        Assert.Equal(builder.Vocab, model.Config.VocabSize);
    }

    [Theory]
    [InlineData(5)]     // every cell attended, through the decode steps past the indexer's top-k
    [InlineData(17)]    // a selecting prompt
    public void MatchesTheReferenceForward(int promptLength) => AssertMatchesReference(BackendType.Cpu, promptLength, 2e-5);

    [Theory]
    [InlineData(5)]
    [InlineData(17)]
    [InlineData(70)]
    public void PinnedGgmlBackendMatchesTheReferenceForward(int promptLength)
        => AssertMatchesReference(TestGates.PinnedGgmlBackend, promptLength, TestGates.PinnedGgmlBackend == BackendType.GgmlCpu ? 1e-4 : 2e-2);

    [MlxTheory]
    [InlineData(5)]
    [InlineData(17)]
    [InlineData(70)]
    public void MlxMatchesTheReferenceForward(int promptLength) => AssertMatchesReference(BackendType.Mlx, promptLength, 3e-2);

    /// <summary>The variants of the format the published model does not use: a decay bound (<c>ssm.decay_min</c>) and the routers' bias on the
    /// logits.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void TheFormatsVariantsMatchTheReferenceForward(string executor)
    {
        BackendType backend = Backend(executor);
        AssertMatchesReference(backend, 17, backend == BackendType.Cpu ? 2e-5 : backend == BackendType.GgmlCpu ? 1e-4 : 2e-2,
            new NemoChonkSyntheticModelBuilder { DecayMin = -0.12f, BiasSpace = "logit" });
    }

    /// <summary>Routed experts kept in host memory (--cpu-moe, --n-cpu-moe: the host's kernels compute relu(16 tanh(up / 16))^2 over the one projection,
    /// <c>MoeHostExperts</c> activation 5) give the reference's logits and routes, a prompt's and decode steps'. The host rounds an activation to 8
    /// bits only for quantized stacks, and these are F16.</summary>
    [Theory]
    [InlineData("managed", 0)]
    [InlineData("ggml", 0)]
    [InlineData("ggml", 4)]
    public void HostExpertsMatchDeviceExperts(string executor, int layers) => HostExperts(Backend(executor), layers);

    [MlxFact]
    public void HostExpertsMatchDeviceExpertsOnMlx() => HostExperts(BackendType.Mlx, 0);

    [CudaFact]
    public void HostExpertsMatchDeviceExpertsOnDirectCuda() => HostExperts(BackendType.Cuda, 0);

    private void HostExperts(BackendType backend, int layers)
    {
        ModelBase.ValidateExpertOffloadRequest(NemoChonkArchitecture.Descriptor, backend, 1);
        using IDisposable scope = layers == 0 ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : MoeCpuOffloadConfig.LayersForCurrentFlowInTests(layers);
        bool ggml = backend is BackendType.GgmlCpu or BackendType.GgmlMetal or BackendType.GgmlCuda or BackendType.GgmlVulkan;
        // ggml's seams count the routes that the host computed, the direct backends' expert host those and the steps whose experts it streamed. The managed
        // executor's device is the host: its census of the ops is what there is.
        long OnHost(NemoChonkRuntimeModel model) => ggml ? GgmlBasicOps.MoeOffloadCounters()[7]
            : backend == BackendType.Cpu ? model.Census.Paths.HostExpertOps
            : model.ExpertHostCountsForTests.HostRoutes + model.ExpertHostCountsForTests.StreamedSteps;
        long before = ggml ? OnHost(null) : 0;
        AssertMatchesReference(backend, 17, backend == BackendType.Cpu ? 2e-5 : backend == BackendType.GgmlCpu ? 1e-4 : 3e-2, inspect: model =>
        {
            int offloaded = Enumerable.Range(0, model.Config.NumLayers).Count(model.IsExpertLayerOffloadedForTests);
            Assert.True(layers == 0 ? offloaded > 0 : offloaded == layers, $"{offloaded} layers' experts on the host");
            Assert.True(OnHost(model) > before, "the host computed no route");
        });
    }

    /// <summary>Experts and matrices as wide as tsg_metal_few_rows.h's kernels take, which the other fixtures' are not: short prompts, decode steps,
    /// verify windows and the steps of several sequences run a layer's routed experts as one node, two to eight rows the K-quant matrices' products
    /// too, and give the reference's logits and routes and plain greedy decoding's tokens. (The attention layers read all their cells: which of them a
    /// near-tie picks is other tests' business.)</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(16, 0)]    // IQ2_XXS experts, F32 matrices
    [InlineData(39, 12)]   // MXFP4, Q4_K
    [InlineData(21, 13)]   // IQ3_S, Q5_K
    public void BlockQuantizedWeightsOfAFewRowsRunOnOwnKernels(int experts, int matrices)
    {
        NemoChonkSyntheticModelBuilder Fixture() => matrices == 0
            ? new() { Vocab = 128, IndexerTopK = 64, Latent = 512, ExpertFf = 512, ExpertType = (SyntheticGguf.GgmlType)experts }
            : new()
            {
                Vocab = 128, Hidden = 256, HeadDim = 64, IndexerTopK = 64, ProductHeads = 4, DenseFf = 512, Latent = 512, ExpertFf = 512,
                ExpertType = (SyntheticGguf.GgmlType)experts, WeightType = (SyntheticGguf.GgmlType)matrices,
            };
        long layers = GgmlMetalPromptExperts.Layers, products = GgmlMetalStepKernels.KQuantProducts;
        void Served(string what)
        {
            Assert.True(GgmlMetalPromptExperts.Layers > layers, $"{what}: no expert layer ran as a node");
            Assert.Equal(matrices != 0, GgmlMetalStepKernels.KQuantProducts > products);
            (layers, products) = (GgmlMetalPromptExperts.Layers, GgmlMetalStepKernels.KQuantProducts);
        }
        AssertMatchesReference(BackendType.GgmlMetal, 5, 2e-2, Fixture());
        Served("a prompt of 5 tokens and decode steps");
        string path = Fixture().Write(Path.Combine(_dir, "wide-blocks.gguf"));
        Speculates(BackendType.GgmlMetal, path);
        Served("verify windows");
        // A batch's 38 prompt rows take ggml's half-precision products of a K-quant matrix and a lone prompt of six rows the exact ones; these random
        // checkpoints make a thousandfold of a product's rounding.
        Batches(BackendType.GgmlMetal, path, matrices == 0 ? 2.5e-2 : 2e-1);
        Served("steps of several sequences");
    }

    /// <summary><c>--prompt-products</c>: a prompt rounds the rows of its K-quant products to 8 bits by the family's own choice and where int8 is asked
    /// for, not with f16. A decode step, a verify window and a prompt's short tail never do, nor does the chunk that runs beside one of them. What a
    /// checkpoint of the prompt was computed with is in its name.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(null, true)]
    [InlineData(PromptProducts.Int8, true)]
    [InlineData(PromptProducts.F16, false)]
    public void PromptsRoundTheirRowsUnlessToldNotTo(PromptProducts? chosen, bool rounds)
    {
        using IDisposable flow = chosen is { } products ? PromptProductsConfig.ForCurrentFlowInTests(products) : null;
        string path = new NemoChonkSyntheticModelBuilder
        {
            Vocab = 128, Hidden = 256, HeadDim = 64, IndexerTopK = 64, ProductHeads = 4, DenseFf = 512, Latent = 512, ExpertFf = 512,
            WeightType = SyntheticGguf.GgmlType.Q4_K,
        }.Write(Path.Combine(_dir, "rounded.gguf"));
        using NemoChonkRuntimeModel model = Create(path, BackendType.GgmlMetal);
        Assert.EndsWith(rounds ? "|ggml|prompt=int8" : "|ggml|prompt=f16", model.CheckpointNamespace);
        long before = GgmlMetalStepKernels.Int8Products;
        _ = model.ForwardRefill(Text(40));
        long prompt = GgmlMetalStepKernels.Int8Products - before;
        _ = model.Forward(new[] { 5 });
        Assert.Equal((rounds, 0), (prompt > 0, GgmlMetalStepKernels.Int8Products - before - prompt));

        IBatchedSpeculativeTarget windows = model;
        foreach (string id in new[] { "a", "b", "c", "d" }) model.EnsureSequenceSlot(id, 256);
        Assert.Equal(prompt, Rounded(() => model.TryForwardUnified(["a"], [Text(40)], [0], new float[1][])));
        Assert.Equal(0, Rounded(() => windows.TryBatchedSpecVerify(["a"], [40], 12, Text(12), new int[12], null)));
        windows.CommitBatchedSpecVerify(["a"], [40], [3]);
        Assert.Equal(0, Rounded(() => model.TryForwardUnified(["a", "b"], [[7], Text(40)], [43, 0], new float[2][])));      // (TS_UNIFIED_MIXED_FORWARD=1)
        Assert.Equal(0, Rounded(() => model.TryForwardUnified(["c", "b"], [Text(16), Text(30)], [0, 40], new float[2][])));
        Assert.Equal(prompt, Rounded(() => model.TryForwardUnified(["c", "d"], [Text(17), Text(40)], [16, 0], new float[2][])));

        static int[] Text(int count) => [.. Enumerable.Range(1, count)];
        static long Rounded(Func<bool> step)
        {
            long at = GgmlMetalStepKernels.Int8Products;
            Assert.True(step());
            return GgmlMetalStepKernels.Int8Products - at;
        }
    }

    /// <summary>The same on ggml_cuda: experts as wide as tsg_routed_experts.h's kernels take, and a step's one or two rows by several matrices together
    /// (tsg_grouped_products.h). Every product rounds its rows to 8 bits there, ggml's as TensorSharp's, and what these random checkpoints make of a last bit
    /// that goes over such a step is a tenth of the logits: the streams are compared with row-invariant steps on (their logits:
    /// <see cref="GgmlVerifyWindowRowInvarianceTests"/>), where a window's rows are the decode steps' bit for bit.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(16, 12)]   // IQ2_XXS experts, Q4_K matrices
    [InlineData(39, 8)]    // MXFP4, Q8_0
    [InlineData(21, 14)]   // IQ3_S, Q6_K
    public void BlockQuantizedWeightsRunOnTheKernelsOfGgmlCuda(int experts, int matrices)
    {
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        string path = new NemoChonkSyntheticModelBuilder
        {
            Vocab = 128, Hidden = 256, HeadDim = 64, IndexerTopK = 64, ProductHeads = 4, DenseFf = 512, Latent = 512, ExpertFf = 512,
            ExpertType = (SyntheticGguf.GgmlType)experts, WeightType = (SyntheticGguf.GgmlType)matrices,
        }.Write(Path.Combine(_dir, "wide-blocks.gguf"));
        (long layers, long products) = (GgmlBasicOps.RoutedExpertNodes, GgmlBasicOps.GroupedRowProducts);
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => Create(path, BackendType.GgmlCuda), $"nemochonk of {experts} and {matrices}", tieTolerance: 0);
        Assert.True(GgmlBasicOps.RoutedExpertNodes > layers, "no expert layer ran as a node");
        Assert.True(GgmlBasicOps.GroupedRowProducts > products, "no products ran together");
    }

    /// <summary>A prompt's picks of the cells to attend on ggml_metal's own kernel (tsg_metal_prompt_picks.h), which takes an indexer as wide as the published
    /// model's.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void APromptsPicksRunOnTheirOwnKernel()
    {
        long before = GgmlMetalStepKernels.PromptPicksNodes;
        AssertMatchesReference(BackendType.GgmlMetal, 70, 2e-2, new NemoChonkSyntheticModelBuilder { IndexerDim = 128 });
        Assert.True(GgmlMetalStepKernels.PromptPicksNodes > before, "ggml's ops picked the cells");
    }

    /// <summary>Greedy speculation with scripted drafts, partly accepted: a verify window leaves every delta product's state where it was and
    /// the commit carries it over the accepted rows, on both sides of the indexer's top-k.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void SpeculativeDecodingMatchesPlainGreedy(string executor) => Speculates(Backend(executor));

    [MlxFact]
    public void SpeculativeDecodingMatchesPlainGreedyOnMlx() => Speculates(BackendType.Mlx);

    private void Speculates(BackendType backend, string path = null)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        path ??= ScriptFixture(everyPick: backend == BackendType.GgmlVulkan);
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => Create(path, backend), $"nemochonk {backend}", tieTolerance: Tie(backend));
    }

    /// <summary>The MTP block, from the checkpoint and as a GGUF of its own, is the draft layer: its steps are the reference's, chained over
    /// its own hidden rows, and greedy speculation with it emits plain greedy decoding's tokens.</summary>
    [Theory]
    [InlineData("managed", false)]
    [InlineData("managed", true)]
    [InlineData("ggml", false)]
    [InlineData("ggml", true)]
    public void TheMtpBlockDrafts(string executor, bool ownFile) => MtpDrafts(Backend(executor), ownFile);

    [MlxFact]
    public void TheMtpBlockDraftsOnMlx() => MtpDrafts(BackendType.Mlx, ownFile: true);

    /// <summary>A block without the norm that its experts read the block's input through: they read the normed feed-forward row.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void AnMtpBlockWithoutARoutedNormDrafts(string executor) => MtpDrafts(Backend(executor), ownFile: true, routedNorm: false);

    private void MtpDrafts(BackendType backend, bool ownFile, bool routedNorm = true)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        var builder = new NemoChonkSyntheticModelBuilder { Vocab = 128, Mtp = !ownFile, MtpRoutedNorm = routedNorm };
        string path = builder.Write(Path.Combine(_dir, "trunk.gguf")), head = ownFile ? builder.WriteHead(Path.Combine(_dir, "mtp.gguf")) : null;
        var reference = NemoChonkReference.Load(path, head);
        const int prompt = 13, chain = 3;
        int[] tokens = reference.DecisiveTokens(prompt + chain);
        // The block over the prompt (each token with the trunk's row before it, zeros before the first), then a chain of its own rows.
        var trunk = new NemoChonkReference.State();
        var block = new NemoChonkReference.State();
        double[] row = new double[builder.Hidden];
        var rows = new List<double[]>();
        for (int i = 0; i < prompt; i++)
        {
            reference.DraftStep(block, tokens[i], row);
            rows.Add(row);
            row = reference.Step(trunk, tokens[i]).Hidden;
        }

        using (NemoChonkRuntimeModel model = Create(path, backend, head))
        {
            Assert.Equal(DraftHeadKind.PerToken, ((ISpeculativeModel)model).DraftHeadKind);
            var speculative = (ISpeculativeModel)model;
            var hidden = new float[prompt * builder.Hidden];
            var logits = new float[builder.Vocab];
            speculative.SpecForward(tokens[..prompt], hidden, logits, allLogitsRows: false);
            Assert.True(RelL2(hidden[^builder.Hidden..], row) <= 3e-2, $"the trunk's row: relL2 {RelL2(hidden[^builder.Hidden..], row):E2}");
            speculative.DraftCatchUp(tokens[..prompt], rows.SelectMany(r => r).Select(v => (float)v).ToArray(), 0);
            float[] h = Array.ConvertAll(row, v => (float)v);
            double tolerance = backend is BackendType.Cpu ? 2e-5 : backend is BackendType.GgmlCpu ? 1e-4 : 3e-2;
            for (int i = prompt; i < prompt + chain; i++)
            {
                (double[] expected, double[] next) = reference.DraftStep(block, tokens[i], row);
                var chained = new float[builder.Hidden];
                speculative.DraftStep(tokens[i], h, i, logits, chained);
                double off = RelL2(logits, expected), rowOff = RelL2(chained, next);
                _output.WriteLine($"{backend} draft at {i}: relL2 {off:E1}, its row {rowOff:E1}");
                Assert.True(off <= tolerance && rowOff <= tolerance, $"draft at {i}: relL2 {off:E2}, its row {rowOff:E2}");
                (row, h) = (next, Array.ConvertAll(next, v => (float)v));
            }
        }
        SpeculativeRuntimeChecks.AssertDraftHeadMatchesPlainGreedy(() => Create(path, backend, head), $"nemochonk mtp {backend}", tieTolerance: Tie(backend));
    }

    /// <summary>The experts of an MTP block of its own file are in the device's memory once the model is loaded, as the trunk's are: they were left to the first
    /// draft, which copied them out of the file's mapping (0.7 s for the published block on an A40).</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void ABlockOfItsOwnFileIsOnTheDeviceAfterLoad_Cuda() => HeadIsOnTheDevice(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ABlockOfItsOwnFileIsOnTheDeviceAfterLoad_Vulkan() => HeadIsOnTheDevice(BackendType.GgmlVulkan);

    private void HeadIsOnTheDevice(BackendType backend)
    {
        var builder = new NemoChonkSyntheticModelBuilder { Vocab = 128, WeightType = SyntheticGguf.GgmlType.Q8_0, ExpertType = SyntheticGguf.GgmlType.MXFP4 };
        string path = builder.Write(Path.Combine(_dir, "trunk.gguf")), head = builder.WriteHead(Path.Combine(_dir, "mtp.gguf"));
        using NemoChonkRuntimeModel model = Create(path, backend, head);
        int trunk = Enumerable.Range(0, builder.Layers).First(l => builder.FeedForward(l) == 'm');
        foreach (int layer in new[] { trunk, builder.Layers })
        {
            (IntPtr Data, long Bytes)[] stacks = model.LayerExpertStacksForTests(layer);
            Assert.Equal(2, stacks.Length);     // up and down
            Assert.All(stacks, s => Assert.True(GgmlBasicOps.HasResidentDeviceCopy(s.Data, s.Bytes), $"layer {layer}'s experts are not on the device"));
        }
    }

    /// <summary>Several requests' slots in batched steps give each request's rows alone; on a GPU both runs take the experts the reference
    /// takes, as their rounding may split a near-tied route either way.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void SlotBatchesMatchEachSequenceAlone(string executor) => Batches(Backend(executor));

    [MlxFact]
    public void SlotBatchesMatchEachSequenceAloneOnMlx() => Batches(BackendType.Mlx);

    private void Batches(BackendType backend, string path = null, double tolerance = 2.5e-2)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        path ??= ScriptFixture();
        var reference = NemoChonkReference.Load(path);
        var routes = new Dictionary<(int Request, int Position, int Layer), int[]>();
        for (int s = 0; s < SlotParity.Prompts.Length; s++)
        {
            reference.RoutingLog = new();
            reference.Logits(SlotParity.Prompts[s].Concat(SlotParity.DecodeTokens[s]));
            foreach (NemoChonkReference.Routing r in reference.RoutingLog) routes[(s, r.Position, r.Layer)] = r.Selected;
        }
        int alone = -1;
        SlotParity.AssertBatchedSlotsMatchAlone(() =>
        {
            NemoChonkRuntimeModel model = Create(path, backend);
            if (backend != BackendType.Cpu)
                model.ForcedRoutesForTests = (layer, request, position) => routes[(request == null ? alone : Array.IndexOf(SlotParity.RequestIds, request), position, layer)];
            return model;
        }, backend == BackendType.Cpu ? 1e-5 : backend == BackendType.GgmlCpu ? 1e-4 : tolerance, $"nemochonk {backend}", s => alone = s);
    }

    /// <summary>A checkpoint of a request (attention rows, indexer keys, and every delta product's state and conv window), cloned or written to
    /// a file and read back, continues exactly as a fresh run; on a GGML backend also through the device's own copies.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void CheckpointsContinueExactly(string executor)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        BackendType backend = Backend(executor);
        string path = ScriptFixture();
        CheckpointChecks.AssertCheckpointsContinueExactly(() => Create(path, backend), backend == BackendType.GgmlCuda ? 1e-2 : 1e-5, $"nemochonk {backend}",
            deviceCopies: executor == "ggml");
    }

    /// <summary>Tensor-parallel ranks, whole-layer stages and stages of ranks (<see cref="NemoChonkPlacementTests"/> has the other backends').</summary>
    [Theory]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    [InlineData(1, 4)]
    [InlineData(2, 2)]
    public void PlacementMatchesOneDevice(int tp, int stages)
    {
        using var suite = new NemoChonkPlacementTests(_output);
        suite.PlacementMatchesTheReferenceForward(tp, stages);
    }

    /// <summary>Requests that the engine serves together, their prompts in chunks and their decode steps batched, reply as each does alone.</summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    public async Task ConcurrentRequestsAreBatched(int tp, int stages)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        const int maxNewTokens = 8;
        string path = ScriptFixture();
        NemoChonkRuntimeModel Placed() => new(path, BackendType.Cpu, tp, tp > 1 ? new SimulatedDeviceGroup(tp * stages) : null, stages);
        async Task<List<int>[]> Serve(int together)
        {
            using NemoChonkRuntimeModel model = Placed();
            var cfg = new SchedulerConfig
            {
                MaxNumBatchedTokens = 256, MaxNumRunningSequences = together, MaxPrefillChunkSize = 8, NumBlocks = 64, BlockSize = 16, EnablePrefixCaching = false,
                StopRepetition = false,
            };
            using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
            var requests = SlotParity.Prompts.Select((p, i) => new SequenceState($"r{i}", p.ToList(), maxNewTokens, cfg.BlockSize, SamplingConfig.Greedy)).ToArray();
            if (together > 1) await Task.WhenAll(requests.Select(r => engine.SubmitRequest(r).Completion)).WaitAsync(TimeSpan.FromMinutes(5));
            else
                foreach (SequenceState request in requests) await engine.SubmitRequest(request).Completion.WaitAsync(TimeSpan.FromMinutes(5));
            return requests.Select(r => r.OutputTokens.ToList()).ToArray();
        }
        List<int>[] alone = await Serve(1), together = await Serve(4);
        Assert.All(alone, reply => Assert.NotEmpty(reply));
        Assert.Equal(alone, together);
    }

    /// <summary>The engine serves several requests in batched steps, plain and speculating, as it serves each alone.</summary>
    [Theory]
    [InlineData("managed", SpeculatorRegistry.NGram)]
    [InlineData("managed", SpeculatorRegistry.DraftHead)]
    [InlineData("ggml", SpeculatorRegistry.NGram)]
    [InlineData("ggml", SpeculatorRegistry.DraftHead)]
    public async Task EngineSpeculationMatchesPlain(string executor, string speculator)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        BackendType backend = Backend(executor);
        string path = ScriptFixture(mtp: speculator == SpeculatorRegistry.DraftHead, everyPick: backend == BackendType.GgmlVulkan);
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = speculator, MaxDraftTokens = 3, MinDraftProb = 0 };
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() => Create(path, backend), options, $"nemochonk {speculator} {backend}",
            nearTie: Tie(backend), log: _output.WriteLine);
    }

    /// <summary>A prompt chunk, then decode steps, against the reference, over tokens that leave no choice of experts or of cells to the backend's
    /// rounding (<see cref="NemoChonkReference.DecisiveTokens"/>).</summary>
    private void AssertMatchesReference(BackendType backend, int promptLength, double tolerance, NemoChonkSyntheticModelBuilder builder = null,
        Action<NemoChonkRuntimeModel> inspect = null)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        builder ??= new NemoChonkSyntheticModelBuilder();
        string path = builder.Write(Path.Combine(_dir, "nemochonk.gguf"));
        var reference = NemoChonkReference.Load(path);
        const int decode = 8;
        int[] all = reference.DecisiveTokens(promptLength + decode);
        reference.RoutingLog = new();
        double[][] expected = reference.Logits(all);
        Assert.True(reference.LargestActivationInput > 8, $"the activation's bound is not felt: its largest input is {reference.LargestActivationInput:F1}");

        using NemoChonkRuntimeModel model = Create(path, backend);
        var routes = new Dictionary<(int Layer, int Position), int[]>();
        model.DeviceRoutesForTests = r =>
        {
            Assert.Single(r.Starts);
            for (int i = 0; i < r.Counts[0]; i++) routes[(r.Layer, r.Starts[0] + i)] = r.Ids[(i * builder.ExpertsUsed)..((i + 1) * builder.ExpertsUsed)];
        };
        _output.WriteLine($"graph refusal: {model.GraphRefusalForTests ?? "none"}");
        var actual = new List<(int Position, float[] Logits)> { (promptLength - 1, (float[])model.ForwardRefill(all[..promptLength]).Clone()) };
        for (int t = promptLength; t < all.Length; t++) actual.Add((t, (float[])model.Forward(new[] { all[t] }).Clone()));
        Assert.True(model.GraphRuns > 0, "no graph runs");
        inspect?.Invoke(model);

        double[] rel = actual.Select(a => RelL2(a.Logits, expected[a.Position])).ToArray();
        var flipped = reference.RoutingLog.Where(r => !r.Selected.ToHashSet().SetEquals(routes[(r.Layer, r.Position)])).ToList();
        _output.WriteLine($"{backend}, prompt {promptLength}: {flipped.Count} of {reference.RoutingLog.Count} routes differ"
            + string.Concat(flipped.Take(3).Select(r => $" (layer {r.Layer}, position {r.Position})"))
            + $"; relL2 per row {string.Join(" ", rel.Select(r => r.ToString("E1")))}");
        Assert.Empty(flipped);
        for (int i = 0; i < rel.Length; i++)
            Assert.True(rel[i] <= tolerance, $"row {actual[i].Position}: relL2 {rel[i]:E2} > {tolerance:E1}");
    }
}
