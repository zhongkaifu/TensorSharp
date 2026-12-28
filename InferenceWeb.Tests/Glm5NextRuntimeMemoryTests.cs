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
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's host memory on the GGML backends (stage S9 of docs/design/glm53flash-unified.md): the MLA layers' absorbed
/// per-head weights (<c>attn_k_b</c>, <c>attn_v_b</c>, F32 by decision D19) are made on their devices from the checkpoint's rows
/// (Glm5NextRuntimeModel.Absorbed.cs) instead of living as F32 host tensors beside their device copies (738 MB of anonymous
/// host memory on GLM-5.3 Flash). The values are the host dequantization's, so every output equals the host-tensor path's bit
/// for bit: one device, tensor-parallel ranks, the speculative rollback script and the NextN draft layer.
/// </summary>
[Collection(Glm5NextRuntimeTensorParallelTests.Serial)]
public sealed class Glm5NextRuntimeMemoryTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-mem-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private Glm5NextGoldens.Result Run(string caseName, BackendType backend, bool onDevice, int tp, out int absorbed)
    {
        Glm5NextGoldens.CaseSpec spec = Glm5NextGoldens.Cases.Single(c => c.Name == caseName);
        string path = Glm5NextGoldens.WriteFixture(spec.Fixture, _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));
        Glm5NextRuntimeModel.AbsorbedOnDeviceForTests.Value = onDevice;
        try
        {
            using var loopback = tp > 1 && backend is BackendType.GgmlMetal or BackendType.GgmlCpu
                ? new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(backend == BackendType.GgmlMetal ? GgmlBackendType.Metal : GgmlBackendType.Cpu, tp))
                : null;
            using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, backend, tp, loopback);
            var family = Assert.IsType<Glm5NextRuntimeModel>(model);
            absorbed = family.AbsorbedOnDeviceCountForTests;
            return spec.Script(model);
        }
        finally
        {
            Glm5NextRuntimeModel.AbsorbedOnDeviceForTests.Value = null;
        }
    }

    private void Compare(BackendType backend, string caseName, int tp)
    {
        Glm5NextGoldens.Result host = Run(caseName, backend, onDevice: false, tp, out int none);
        Glm5NextGoldens.Result device = Run(caseName, backend, onDevice: true, tp, out int made);
        Assert.Equal(0, none);
        Assert.Equal(2 * 2, made);   // the fixture's two MLA layers, k_b and v_b each
        Assert.Equal(host.Outputs.Count, device.Outputs.Count);
        for (int i = 0; i < host.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(host.Outputs[i]) == MuseGlimmerGoldens.Sha(device.Outputs[i]),
                $"{caseName} on {backend} tp {tp} output {i}: the device-made absorbed weights answer " +
                $"{MuseGlimmerGoldens.Distance(host.Outputs[i], device.Outputs[i]).RelL2:E3} from the host tensors'");
        if (host.Tokens != null) Assert.Equal(host.Tokens, device.Tokens);
        output.WriteLine($"{caseName} on {backend} tp {tp}: {made} absorbed weights made on the devices, {host.Outputs.Count} outputs bit-equal to the host tensors'");
    }

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n/sparse", 1)]
    [InlineData("g5n-f32/spec-rollback", 1)]
    [InlineData("g5n/decode", 2)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlCpu(string caseName, int tp) => Compare(BackendType.GgmlCpu, caseName, tp);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("g5n/sparse", 1)]
    [InlineData("g5n-f32/spec-rollback", 1)]
    [InlineData("g5n/decode", 2)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlMetal(string caseName, int tp) => Compare(BackendType.GgmlMetal, caseName, tp);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("g5n/sparse", 1)]
    [InlineData("g5n-f32/spec-rollback", 1)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlCuda(string caseName, int tp) => Compare(BackendType.GgmlCuda, caseName, tp);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("g5n/sparse", 1)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlVulkan(string caseName, int tp) => Compare(BackendType.GgmlVulkan, caseName, tp);

    /// <summary>
    /// With speculation on (D25: the NextN block loads as the draft layer) its routed experts go to their device from the model
    /// file at load, with the trunk's (the shared loader). Left to the first draft step's binding they were read through the
    /// mapping instead (GLM-5.3 Flash UD-Q3_K_XL, ggml_cuda --layer-split 4 --spec: 3.8 GiB of model pages in the process for
    /// its life, and the first request's page faults).
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TheDraftLayersExpertsAreResidentAtLoadOnGgmlCuda()
    {
        string path = Glm5NextRuntimeSpeculationTests.WriteFixture("g5n-mtp", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        using var model = new Glm5NextRuntimeModel(path, BackendType.GgmlCuda, speculation: Glm5NextRuntimeSpeculationTests.Drafting);
        int draft = model.Config.NumLayers;
        (IntPtr Data, long Bytes)[] stacks = model.LayerExpertStacksForTests(draft);
        Assert.True(stacks.Length > 0, "the fixture's NextN block has no routed experts");
        foreach (var (data, bytes) in stacks)
            Assert.True(GgmlBasicOps.HasResidentDeviceCopy(data, bytes), $"a draft-layer expert stack ({bytes} bytes) is not resident after the load");
        output.WriteLine($"draft layer {draft}: {stacks.Length} expert stacks resident at load");
    }

    /// <summary>
    /// A prompt's embedding rows are gathered on the rank that holds the step's rows and the load's copy of the table (rank 0),
    /// whatever rank the calling thread was left on: the per-op dispatch hook leaves a thread on the rank of the last op's result,
    /// and the gather (a direct native entry point) ran there, uploading the whole table to that rank from the model's mapping
    /// (GLM-5.3 Flash --tp 4 on glm-b: token_embd, 642 MiB of model pages in the process and as much of rank 3's memory, after the
    /// first prompt that followed an op on rank 3's tensors). The rows are the same either way.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void APromptsEmbeddingIsGatheredOnRankZeroOnGgmlCuda()
    {
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        using var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda, 2, null);
        (IntPtr key, long bytes) = model.QuantizedWeightKeyForTests("token_embd.weight");
        Assert.NotEqual(IntPtr.Zero, key);
        int[] prompt = Glm5NextGoldens.Tokens(48, 0x9E3779B9u);
        // The serving path (slots), whose prompt steps embed without selecting a device first.
        var logits = new float[1][];
        Assert.True(model.BindSequenceCache("a"), "a new request gets a fresh slot");
        Assert.True(model.TryForwardBatchedFusedPrefill(["a"], [prompt], [0], logits));
        float[] first = (float[])logits[0].Clone();
        Assert.True(model.BindSequenceCache("b"), "a new request gets a fresh slot");
        int previous = GgmlBasicOps.GetActiveRank();
        GgmlBasicOps.SetActiveRank(1);   // as an op on one of rank 1's tensors leaves the thread
        try
        {
            Assert.True(model.TryForwardBatchedFusedPrefill(["b"], [prompt], [0], logits));
        }
        finally
        {
            GgmlBasicOps.SetActiveRank(previous);
        }
        Assert.True(MuseGlimmerGoldens.Sha(first) == MuseGlimmerGoldens.Sha(logits[0]), "the prompt answers otherwise from a thread left on rank 1");
        Assert.NotNull(GgmlBasicOps.ReadRankDeviceCopy(0, key, bytes));
        Assert.Null(GgmlBasicOps.ReadRankDeviceCopy(1, key, bytes));
        output.WriteLine($"token_embd ({bytes} bytes): a device copy on rank 0 only after a prompt from a thread left on rank 1");
    }

    /// <summary>
    /// A draft layer on a later whole-layer stage (the NextN block under --spec with a layer split) takes the trunk's embedding
    /// rows gathered on the first stage, whose device holds the table (its file upload), instead of gathering on its own device,
    /// which put the whole table there from the model's mapping (GLM-5.3 Flash --layer-split 4 --spec on glm-b: token_embd, 642 MiB
    /// of model pages in the process and as much of the last device's memory, from the first drafted prompt). The draft layer
    /// answers as on one device, bit for bit.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void TheDraftLayersEmbeddingIsGatheredOnTheFirstStageOnGgmlCuda()
    {
        string path = Glm5NextRuntimeSpeculationTests.WriteFixture("g5n-mtp", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        (float[] Logits, float[] Next, bool FirstCopy, bool LastCopy) Run(int stages)
        {
            using var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda, 1, null, stages,
                Glm5NextRuntimeSpeculationTests.Drafting);
            int hidden = model.Config.HiddenSize, vocab = model.Config.VocabSize, p = 32;
            int[] tokens = Glm5NextGoldens.Tokens(p + 1, 0x9E3779B9u);
            var random = new Random(7);
            float[] rows = Enumerable.Range(0, (p + 1) * hidden).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            model.ResetKVCache();
            model.DraftCatchUp(tokens[..p], rows[..(p * hidden)], 0);   // p rows embedded at once: a device gather
            var logits = new float[vocab];
            var next = new float[hidden];
            model.DraftStep(tokens[p], rows[(p * hidden)..], p, logits, next);
            (IntPtr key, long bytes) = model.QuantizedWeightKeyForTests("token_embd.weight");
            return (logits, next, GgmlBasicOps.ReadRankDeviceCopy(0, key, bytes) != null,
                stages > 1 && GgmlBasicOps.ReadRankDeviceCopy(stages - 1, key, bytes) != null);
        }
        var one = Run(1);
        var split = Run(2);
        Assert.True(split.FirstCopy, "the first stage's device holds no copy of the embedding table");
        Assert.False(split.LastCopy, "the draft layer's stage gathered the embedding on its own device: the whole table went there");
        Assert.True(MuseGlimmerGoldens.Sha(one.Logits) == MuseGlimmerGoldens.Sha(split.Logits)
            && MuseGlimmerGoldens.Sha(one.Next) == MuseGlimmerGoldens.Sha(split.Next),
            $"the draft step over two stages answers {MuseGlimmerGoldens.Distance(one.Logits, split.Logits).RelL2:E3} from one device's");
        output.WriteLine("draft layer on stage 1 of 2: the embedding gathered on stage 0 (no copy of the table on device 1); the draft step bit for bit one device's");
    }

    /// <summary>
    /// A tensor-parallel prompt step's step-sized host buffers are reused from step to step (D57): the embedded rows and each
    /// rank's copy (kept by shape), the causal masks and the pooled selections' visibility (shared by the ranks, in buffers
    /// rented from the model and given back when the step has run, possibly longer than the next step's masks). A prompt after
    /// a longer one and after one of the same length answers as on a fresh model, bit for bit. ggml_cpu's ranks are loopback
    /// ranks and its masks host values; ggml_cuda's ranks are the devices, which make the causal masks themselves: no buffer is
    /// rented for one.
    /// </summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void ReusedPromptStepBuffersAnswerAsFreshOnesOnGgmlCpu() => ReusedPromptStepBuffers(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void ReusedPromptStepBuffersAnswerAsFreshOnesOnGgmlCuda() => ReusedPromptStepBuffers(BackendType.GgmlCuda);

    private void ReusedPromptStepBuffers(BackendType backend)
    {
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));
        int[] longer = Glm5NextGoldens.Tokens(56, 0x9E3779B9u), first = Glm5NextGoldens.Tokens(40, 0x85EBCA6Bu),
            second = Glm5NextGoldens.Tokens(40, 0xC2B2AE35u);
        Glm5NextRuntimeModel Create(out IDisposable group)
        {
            var loopback = backend == BackendType.GgmlCpu ? new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(GgmlBackendType.Cpu, 2)) : null;
            group = loopback;
            return (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, backend, 2, loopback);
        }
        float[] Fresh(int[] prompt)
        {
            Glm5NextRuntimeModel model = Create(out IDisposable group);
            try { return (float[])model.Forward(prompt).Clone(); }
            finally { model.Dispose(); group?.Dispose(); }
        }
        float[] afterLonger, afterSame;
        int rowBuffers, maskBuffers;
        bool deviceMasks;
        Glm5NextRuntimeModel reused = Create(out IDisposable reusedGroup);
        try
        {
            reused.Forward(longer);
            reused.ResetKVCache();
            afterLonger = (float[])reused.Forward(first).Clone();
            reused.ResetKVCache();
            afterSame = (float[])reused.Forward(second).Clone();
            rowBuffers = reused.StepRowBuffersForTests;
            maskBuffers = reused.StepMaskBuffersHeldForTests;
            deviceMasks = reused.GraphExecutorForTests.Capabilities.StructuralCausalMasks;
        }
        finally
        {
            reused.Dispose();
            reusedGroup?.Dispose();
        }
        Assert.True(rowBuffers > 0, "no prompt step kept a row buffer");
        Assert.Equal(backend == BackendType.GgmlCuda, deviceMasks);
        Assert.True(maskBuffers > 0 != deviceMasks, deviceMasks
            ? $"{maskBuffers} host buffers were rented for masks the device makes"
            : "no prompt step's mask buffer was given back for the next");
        Assert.True(MuseGlimmerGoldens.Sha(Fresh(first)) == MuseGlimmerGoldens.Sha(afterLonger), "a prompt after a longer one answers otherwise");
        Assert.True(MuseGlimmerGoldens.Sha(Fresh(second)) == MuseGlimmerGoldens.Sha(afterSame), "a prompt after one of its length answers otherwise");
        output.WriteLine($"{backend} tp 2: {rowBuffers} row buffers kept, {maskBuffers} mask buffers held; both prompts bit for bit a fresh model's");
    }

    /// <summary>
    /// A tensor-parallel mesh keeps <c>GraphCacheEntries x stages / ranks</c> ranked decode kinds for replay (D60): as many graphs
    /// as a layer split of as many devices, where each kind on every rank is a full-depth graph that ggml-cuda keeps a record and a
    /// CUDA graph instance for a segment (GLM-5.3 Flash --tp 4: 2,200-3,300 instances, 2.1-2.8 GiB of malloc'd memory in use).
    /// The cache holds at its budget while more kinds rotate through it (decode steps of one, two and three sequences with a budget
    /// of 2), and the evicted kinds' rebuilt graphs answer bit for bit as the kept ones do (the same steps with the mesh's budget).
    /// </summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void TheRankGraphCacheHoldsAtItsBudgetOnGgmlCpu() => RankGraphCacheBudget(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void TheRankGraphCacheHoldsAtItsBudgetOnGgmlCuda() => RankGraphCacheBudget(BackendType.GgmlCuda);

    private void RankGraphCacheBudget(BackendType backend)
    {
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));
        string[] ids = ["a", "b", "c"];
        (List<float[]> Logits, int MostKept, int Budget) Run(int? budget)
        {
            using var loopback = backend == BackendType.GgmlCpu ? new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(GgmlBackendType.Cpu, 2)) : null;
            using var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, backend, 2, loopback);
            model.RankGraphCacheEntriesForTests = budget;
            var logits = new List<float[]>();
            var prompts = new int[3][];
            for (int s = 0; s < ids.Length; s++)
            {
                prompts[s] = Glm5NextGoldens.Tokens(24 + s, 0x3000u + (uint)s);
                Assert.True(model.BindSequenceCache(ids[s]), "a new request gets a fresh slot");
                var one = new float[1][];
                Assert.True(model.TryForwardBatchedFusedPrefill([ids[s]], [prompts[s]], [0], one));
            }
            int[] lengths = prompts.Select(p => p.Length).ToArray();
            int mostKept = 0;
            for (int round = 0; round < 2; round++)
                for (int width = 1; width <= ids.Length; width++)   // three decode kinds a round
                {
                    var outLogits = new float[width][];
                    int[] tokens = Enumerable.Range(0, width).Select(s => 1 + (lengths[s] * 7 + s) % 50).ToArray();
                    Assert.True(model.TryForwardBatchedFusedDecode(ids[..width], tokens, lengths[..width], outLogits));
                    for (int s = 0; s < width; s++) { logits.Add((float[])outLogits[s].Clone()); lengths[s]++; }
                    mostKept = Math.Max(mostKept, model.RankGraphCacheCountForTests);
                }
            return (logits, mostKept, model.RankGraphCacheBudgetForTests);
        }
        var capped = Run(2);
        var mesh = Run(null);
        Assert.Equal(16, mesh.Budget);   // GraphCacheEntries 32 x one stage / 2 ranks
        Assert.True(capped.MostKept <= 2, $"the rank graph cache kept {capped.MostKept} kinds past its budget of 2");
        Assert.Equal(mesh.Logits.Count, capped.Logits.Count);
        for (int i = 0; i < mesh.Logits.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(mesh.Logits[i]) == MuseGlimmerGoldens.Sha(capped.Logits[i]),
                $"decode output {i}: a rebuilt (evicted) kind answers otherwise than the kept one");
        output.WriteLine($"{backend} tp 2: the mesh's budget {mesh.Budget} (kept {mesh.MostKept}); a budget of 2 kept at most {capped.MostKept} " +
            $"over {capped.Logits.Count} decode outputs of 3 kinds, bit for bit the mesh budget's");
    }

    /// <summary>
    /// A graph TensorSharp frees takes ggml-cuda's records of its runs with it (TSGgml_GraphFree: ggml-cuda keeps a record and a CUDA
    /// graph instance a run, keyed by the run's first node, an upstream detail at ggml bb877c0c, until 10 s after its last use; a
    /// rank graph is a run a segment). With the rank graph cache at a budget of 2 and three decode kinds rotating through it (an
    /// eviction a step), ggml-cuda's records do not outgrow the live graphs, and once the model is gone none of its records is left.
    /// Fails loudly if ggml-cuda keys its records otherwise.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void FreedGraphsTakeTheirCudaGraphRecordsOnGgmlCuda()
    {
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        long Records() => GgmlBasicOps.CudaGraphCensus() is { } c ? c.Records
            : throw new InvalidOperationException("no census of ggml-cuda's graph table (a library without the export)");
        long baseline = Records(), afterTwo, afterSix, during;
        string[] ids = ["a", "b", "c"];
        using (var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda, 2, null))
        {
            model.RankGraphCacheEntriesForTests = 2;
            var lengths = new int[ids.Length];
            for (int s = 0; s < ids.Length; s++)
            {
                int[] prompt = Glm5NextGoldens.Tokens(24 + s, 0x4000u + (uint)s);
                Assert.True(model.BindSequenceCache(ids[s]), "a new request gets a fresh slot");
                Assert.True(model.TryForwardBatchedFusedPrefill([ids[s]], [prompt], [0], new float[1][]));
                lengths[s] = prompt.Length;
            }
            void Rounds(int rounds)
            {
                for (int round = 0; round < rounds; round++)
                    for (int width = 1; width <= ids.Length; width++)
                    {
                        int[] tokens = Enumerable.Range(0, width).Select(s => 1 + (lengths[s] * 5 + s) % 50).ToArray();
                        Assert.True(model.TryForwardBatchedFusedDecode(ids[..width], tokens, lengths[..width], new float[width][]));
                        for (int s = 0; s < width; s++) lengths[s]++;
                    }
            }
            Rounds(2);
            afterTwo = Records();
            Rounds(4);
            afterSix = Records();
            during = afterSix - baseline;
        }
        long after = Records();
        output.WriteLine($"ggml-cuda records: {baseline} before the model, {afterTwo} after 2 rounds of 3 kinds, {afterSix} after 6 " +
            $"(a budget of 2: an eviction a step), {after} once the model is gone");
        Assert.True(during > 0, "the model's graphs left no ggml-cuda records to count: the census sees nothing");
        Assert.True(afterSix <= afterTwo, $"ggml-cuda's records grew from {afterTwo} to {afterSix} while kinds were evicted and rebuilt: " +
            "the records of freed graphs stay (ggml-cuda no longer keys them by a run's first node?): revisit TSGgml_GraphFree (D60)");
        Assert.True(after <= baseline, $"{after - baseline} ggml-cuda records outlived the model's graphs (TSGgml_GraphFree, D60)");
    }

    /// <summary>
    /// A reset of the KDA states (a slot taken again: the device copies authoritative, the host bytes never read) gives their host
    /// pages back on ggml_cuda (Linux) instead of writing zeros into them (RecurrentState.TryGiveBackHostPages): after a prompt and a
    /// reset no page of the states' host allocations holds memory of the process (pagemap: present and exclusively mapped; a page
    /// read again after it was given back maps the shared zero page, which mincore counts and RSS does not), where clearing them on
    /// the host made every page resident
    /// (GLM-5.3 Flash: 4 MiB a KDA layer a slot). The next request answers as the first, bit for bit, either way.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(true)]
    [InlineData(false)]
    public void AResetGivesTheKdaStatesHostPagesBackOnGgmlCuda(bool lazy)
    {
        Assert.True(OperatingSystem.IsLinux(), "the pages are given back on Linux only");
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        StandardDecoderModel.RecurrentState.HostPagesKeptForTests.Value = !lazy;
        try
        {
            using var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda);
            int[] prompt = Glm5NextGoldens.Tokens(48, 0x9E3779B9u);
            float[] first = (float[])model.Forward(prompt).Clone();
            model.ResetKVCache();
            (long resident, long pages) = ResidentPages(model.KdaStateHostTensorsForTests);
            float[] again = (float[])model.Forward(prompt).Clone();
            Assert.True(MuseGlimmerGoldens.Sha(first) == MuseGlimmerGoldens.Sha(again), "the request after the reset answers otherwise");
            output.WriteLine($"pages given back {lazy}: after a reset {resident} of the KDA states' {pages} host pages resident; the next request bit for bit the first");
            if (lazy) Assert.Equal(0, resident);
            else Assert.True(resident > 0, "clearing the states on the host made no page resident: the measure sees nothing");
        }
        finally
        {
            StandardDecoderModel.RecurrentState.HostPagesKeptForTests.Value = false;
        }
    }

    /// <summary>
    /// A slot's growth leaves its recurrent states where they are: a new request takes a finished request's pooled slot (its KDA
    /// states reset on the device, their host pages given back) and reserves past its cells, so the empty slot grows through the
    /// host. Its cache rows come to the host for the copy; the KDA states stay on the device, no page of their host allocations
    /// resident, where bringing them down too (the sync before, kept as the reference run) made every page resident (GLM-5.3
    /// Flash: 136 MiB a slot; 471 MiB at the serving bench's C = 4 peak on four A40s). Both runs answer bit for bit alike: the
    /// request in the grown slot, a growth of its own rows after the prompt, and the decode rows after it.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void ASlotsGrowthLeavesTheKdaStatesOnTheDeviceOnGgmlCuda()
    {
        Assert.True(OperatingSystem.IsLinux(), "the pages are given back on Linux only");
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        (List<float[]> rows, long resident, long pages, int pooled) reference = GrowRun(path, syncStates: true);
        (List<float[]> rows, long resident, long pages, int pooled) kept = GrowRun(path, syncStates: false);
        Assert.Equal(reference.rows.Count, kept.rows.Count);
        for (int i = 0; i < reference.rows.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(reference.rows[i]) == MuseGlimmerGoldens.Sha(kept.rows[i]), $"row {i} differs from the reference run's");
        output.WriteLine($"after an empty pooled slot of {kept.pooled} cells grew: {kept.resident} of the KDA states' {kept.pages} host pages " +
            $"resident (the states brought down too: {reference.resident}); {kept.rows.Count} rows bit for bit the reference's");
        Assert.True(kept.pages > 0, "the slot has no KDA state host pages to measure");
        Assert.True(reference.resident > 0, "bringing the states down made no page resident: the measure sees nothing");
        Assert.Equal(0, kept.resident);
    }

    /// <summary>
    /// The startup warm-up over ggml_cuda whole-layer stages runs the widest prompt that is still one step (one row short of
    /// <see cref="Glm5NextRuntimeModel.GgmlCudaPipelineFromRows"/>), so such a prompt after it grows no device's shared compute
    /// arenas; the default 2,048-token warm-up pipelined in 512-row chunks and left them sized for those (GLM-5.3 Flash over four
    /// A40s: "a 515-row step grew the shared arenas to 258 MiB" in each serving session's first 515-token prompt, its prompt rate
    /// 0.94-0.95x the legacy's). With <c>TS_PREFILL_WARMUP_LEN=2048</c> (an operator's explicit length: the old warm-up) this
    /// fails. The prompt goes the way the warm-up's does (a refill of the model's own cache); the fixture's context lets the
    /// old warm-up run its whole 2,048 tokens.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void TheWarmupLeavesTheArenasSizedForTheWidestOneStepPromptOverCudaStages()
    {
        // A context of 8,192: the warm-up is at most a quarter of it (ResolvePrefillWarmupInputLength), so the old 2,048 runs whole.
        Directory.CreateDirectory(_dir);
        string path = GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(Path.Combine(_dir, "g5n-8k.gguf"), 8192, Glm5NextGoldens.IndexerTopK);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        using var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda, layerSplitDegree: 2);
        Assert.Equal(2, model.Mesh.Stages);
        model.WarmUpKernels();
        long[] warmed = Arenas();
        int[] prompt = Glm5NextGoldens.Tokens(Glm5NextRuntimeModel.GgmlCudaPipelineFromRows - 1, 0x2545F491u);
        model.ForwardRefill(prompt);
        model.ResetKVCache();
        long[] after = Arenas();
        output.WriteLine($"shared arenas (prompt + MoE stream) by device after the warm-up {string.Join(" / ", warmed.Select(b => b >> 10))} KiB, " +
            $"after a {prompt.Length}-row prompt {string.Join(" / ", after.Select(b => b >> 10))} KiB");
        Assert.True(warmed.All(b => b > 0), "the warm-up grew no arena: the measure sees nothing");
        Assert.Equal(warmed, after);

        static long[] Arenas() => new[] { 0, 1 }.Select(rank =>
        {
            var a = GgmlBasicOps.SharedArenaBytes(rank);
            return a.Prompt + a.MoeStream;
        }).ToArray();
    }

    /// <summary>Request a's prompt and decode rows in a slot that goes back to the pool; request b in that pooled slot reserved
    /// past its cells (an empty slot's growth), its prompt, a growth of its rows past the cells it then holds, its decode rows.</summary>
    private static (List<float[]> Rows, long Resident, long Pages, int Pooled) GrowRun(string path, bool syncStates)
    {
        using var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda);
        model.GrowthSyncsRecurrentStatesForTests = syncStates;
        var unified = (IUnifiedBatchModel)model;
        int[] prompt = Glm5NextGoldens.Tokens(48, 0x9E3779B9u);
        int[] tail = Glm5NextGoldens.Tokens(6, 0x7F4A7C15u);
        var logits = new float[1][];
        var rows = new List<float[]>();
        unified.EnsureSequenceSlot("a", 64);
        Assert.True(unified.TryForwardUnified(new[] { "a" }, new[] { prompt }, new[] { 0 }, logits));
        rows.Add((float[])logits[0].Clone());
        for (int i = 0; i < tail.Length; i++)
        {
            Assert.True(unified.TryForwardUnified(new[] { "a" }, new[] { new[] { tail[i] } }, new[] { prompt.Length + i }, logits));
            rows.Add((float[])logits[0].Clone());
        }
        model.ReleaseSequenceState("a");
        int pooled = Assert.Single(model.PooledCapacitiesForTests);

        unified.EnsureSequenceSlot("b", pooled + 1);
        Assert.True(model.SlotCapacityForTests("b") > pooled, $"the pooled slot of {pooled} cells did not grow");
        (long resident, long pages) = ResidentPages(model.SlotRecurrentHostTensorsForTests("b"));
        Assert.True(unified.TryForwardUnified(new[] { "b" }, new[] { prompt }, new[] { 0 }, logits));
        rows.Add((float[])logits[0].Clone());
        int held = model.SlotCapacityForTests("b")!.Value;
        Assert.Equal(prompt.Length, unified.EnsureSequenceSlot("b", held + 1));
        for (int i = 0; i < tail.Length; i++)
        {
            Assert.True(unified.TryForwardUnified(new[] { "b" }, new[] { new[] { tail[i] } }, new[] { prompt.Length + i }, logits));
            rows.Add((float[])logits[0].Clone());
        }
        return (rows, resident, pages, pooled);
    }

    /// <summary>The tensors' host pages that hold memory of their own: present and mapped by this process alone
    /// (/proc/self/pagemap bits 63 and 56). A given-back page that is read again maps the shared zero page, which is present but
    /// holds no memory of the process (mincore counts it resident; RSS does not).</summary>
    private static (long Resident, long Pages) ResidentPages(System.Collections.Generic.IEnumerable<Tensor> tensors)
    {
        const long page = 4096;
        long resident = 0, pages = 0;
        using var map = new FileStream("/proc/self/pagemap", FileMode.Open, FileAccess.Read);
        var entry = new byte[8];
        foreach (Tensor t in tensors)
        {
            long start = (long)TensorComputePrimitives.GetStoragePointer(t), bytes = t.Storage.ByteLength;
            for (long p = start & ~(page - 1); p < start + bytes; p += page)
            {
                map.Position = p / page * 8;
                Assert.Equal(8, map.Read(entry, 0, 8));
                ulong bits = BitConverter.ToUInt64(entry, 0);
                pages++;
                if ((bits >> 63 & 1) != 0 && (bits >> 56 & 1) != 0) resident++;
            }
        }
        return (resident, pages);
    }

    /// <summary>The managed executor keeps its F32 host tensors (its device is host memory).</summary>
    [Fact]
    public void TheManagedBackendKeepsTheAbsorbedWeightsAsHostTensors()
    {
        Run("g5n/decode", BackendType.Cpu, onDevice: true, 1, out int made);
        Assert.Equal(0, made);
    }
}
