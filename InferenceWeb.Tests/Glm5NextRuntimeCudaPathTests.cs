// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash on direct CUDA (the CUDA graph executor; stage S6 of docs/design/glm53flash-unified.md): what the runtime family's
// steps run there, through the steps' census (StandardDecoderModel.Census) on the production-width synthetic fixture - prompts
// and decode steps in the dense regime and past the sparse budget run every product and op on the device (no host product, no
// element-by-element fallback: a selection's prompt rows had run their MLA attention on the host), the MLA rows take the latent
// kernel, and the quantized fixture's decode steps are recorded and replayed.
using System;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeCudaPathTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-cuda-paths-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [CudaTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void DirectCudaRunsEveryStepOnTheDeviceAndReplaysItsDecodeSteps(string fixture) => AssertDevicePaths(fixture, stages: 1);

    /// <summary>The same over two whole-layer stages on two devices (the real model's placement is a layer split).</summary>
    [MultiCudaTheory(2)]
    [InlineData("g5n")]
    public void DirectCudaLayerSplitRunsEveryStepOnTheDeviceAndReplaysItsDecodeSteps(string fixture) => AssertDevicePaths(fixture, stages: 2);

    /// <summary>The same over three stages (every MLA layer a stage boundary away from a KDA one).</summary>
    [MultiCudaTheory(3)]
    [InlineData("g5n")]
    public void DirectCudaThreeStagesRunEveryStepOnTheDeviceAndReplayTheirDecodeSteps(string fixture) => AssertDevicePaths(fixture, stages: 3);

    /// <summary>
    /// The pool keys of every selecting step on direct CUDA as one kernel (GraphFusion.SoftmaxGatedPoolKeys, stage S6b), every
    /// L2 norm (the KDA layers' q and k) as one kernel and every KDA decay as one (GraphFusion.KdaDecay), against their ops on the
    /// same executor: the kernels keep the ops' arithmetic on this executor, so every output of every frozen case - prompts in the
    /// dense regime and past the budget in one call and in uneven and aligned calls, the decode steps (recorded and replayed) and
    /// the speculative script's verify windows and rollbacks - is bit for bit the ops'.
    /// </summary>
    [CudaTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void PoolKeyNormAndDecayKernelsOnDirectCudaAnswerAsTheirOps(string fixture)
    {
        foreach (Glm5NextGoldens.CaseSpec spec in Glm5NextGoldens.Cases.Where(c => c.Fixture == fixture))
        {
            bool selects = !spec.Name.EndsWith("/decode") && !spec.Name.EndsWith("/greedy");
            long served = 0, opsServed = 0, norms = 0, opsNorms = 0, decays = 0, opsDecays = 0;
            var region = Glm5NextRuntimeGoldensTests.RunRuntime(fixture, BackendType.Cuda, _dir, spec.Script,
                inspect: m =>
                {
                    var x = Assert.IsType<CudaGraphExecutor>(m.GraphExecutorForTests);
                    (served, norms, decays) = (x.SoftmaxGatedPoolKeyRegions, x.L2NormKernels, x.KdaDecayRegions);
                }).Result;
            var ops = Glm5NextRuntimeGoldensTests.RunRuntime(fixture, BackendType.Cuda, _dir, spec.Script,
                prepare: m =>
                {
                    var family = (Glm5NextRuntimeModel)m;
                    family.PoolKeysRegionDisabledForTests = family.KdaDecayRegionDisabledForTests = true;
                    Assert.IsType<CudaGraphExecutor>(family.GraphExecutorForTests).L2NormKernelDisabledForTests = true;
                },
                inspect: m =>
                {
                    var x = Assert.IsType<CudaGraphExecutor>(m.GraphExecutorForTests);
                    (opsServed, opsNorms, opsDecays) = (x.SoftmaxGatedPoolKeyRegions, x.L2NormKernels, x.KdaDecayRegions);
                }).Result;
            output.WriteLine($"{spec.Name}: {region.Outputs.Count} outputs, {served} pool-key regions, {norms} L2 norm kernels and {decays} KDA " +
                $"decays (ops run: {opsServed}, {opsNorms}, {opsDecays})");
            Assert.True(!selects || served > 0, $"{spec.Name}: no selecting step ran its pool keys as the region");
            Assert.True(norms > 0, $"{spec.Name}: no L2 norm ran as the kernel");
            Assert.True(decays > 0, $"{spec.Name}: no KDA decay ran as the region");
            Assert.Equal(0, opsServed);
            Assert.Equal(0, opsNorms);
            Assert.Equal(0, opsDecays);
            Assert.Equal(ops.Outputs.Count, region.Outputs.Count);
            for (int i = 0; i < ops.Outputs.Count; i++)
            {
                int differ = 0;
                for (int j = 0; j < ops.Outputs[i].Length; j++)
                    if (BitConverter.SingleToInt32Bits(ops.Outputs[i][j]) != BitConverter.SingleToInt32Bits(region.Outputs[i][j])) differ++;
                Assert.True(differ == 0, $"{spec.Name} output {i}: {differ} of {ops.Outputs[i].Length} logits differ from the ops'");
            }
        }
    }

    private void AssertDevicePaths(string fixture, int stages)
    {
        // A 48-token prompt (dense), 60 decode steps across the 67-cell budget into the selecting regime, then a 200-token prompt
        // past the budget (a selection's prompt rows) and 20 decode steps over the selecting caches.
        Glm5NextRuntimeGoldensTests.RunRuntime(fixture, BackendType.Cuda, _dir, layerSplit: stages, script: model =>
        {
            var sdm = (StandardDecoderModel)model;
            var executor = Assert.IsType<CudaGraphExecutor>(sdm.GraphExecutorForTests);
            void Decode(float[] logits, int steps)
            {
                for (int i = 0; i < steps; i++) logits = model.Forward(new[] { Glm5NextGoldens.ArgMax(logits) });
            }
            model.ResetKVCache();
            Decode(model.Forward(Glm5NextGoldens.Tokens(48, 0x1B873593u)), 60);
            model.ResetKVCache();
            Decode(model.Forward(Glm5NextGoldens.Tokens(200, 0x2545F491u)), 20);
            GraphPathCounts paths = sdm.Census.Paths;
            StandardDecoderModel.StepCensus census = sdm.Census;
            output.WriteLine($"{fixture} on direct CUDA over {stages} stage(s): {sdm.Census.Runs} runs, {sdm.DecodeRecordings} decode recordings, {sdm.RecordedDecodeReplays} replays; " +
                $"products {paths.Products} ({paths.HostProducts} on the host), {paths.HostOpFallbacks} op fallbacks ({paths.LastFallback ?? "none"}); " +
                $"latent attentions {executor.LatentAttentions}; input leaves {census.InputLeaves} ({census.InputBytes} B), leaf uploads " +
                $"{census.LeafUploads} ({census.LeafUploadBytes} B), stage hand-offs {census.DeviceHandOffs} on the devices, {census.HostHandOffs} through the host");
            Assert.True(paths.HostProducts == 0 && paths.HostOpFallbacks == 0, $"host work on direct CUDA: {paths.LastFallback}");
            Assert.True(executor.LatentAttentions > 0, "no MLA rows took the latent kernel");
            // The quantized fixture (the published checkpoints' kind) records its decode steps. The F32 fixture (F32 experts and
            // matrices, a test fixture's only) is not recorded on direct CUDA (S6 measured 0 recordings): only its device paths
            // are asserted.
            if (fixture == "g5n")
                Assert.True(sdm.DecodeRecordings >= 1 && sdm.RecordedDecodeReplays >= 40,
                    $"{sdm.DecodeRecordings} decode recordings, {sdm.RecordedDecodeReplays} replays of 80 decode steps");
            return new Glm5NextGoldens.Result(new System.Collections.Generic.List<float[]>());
        });
    }
}
