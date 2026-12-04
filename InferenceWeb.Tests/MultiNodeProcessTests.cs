// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using TensorSharp;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Multi-node placements with every node in its own process over 127.0.0.1 (<see cref="MultiNodeHarness"/>: the driver, node 0,
/// in the test process; the other nodes <c>dotnet InferenceWeb.Tests.dll multinode-worker</c>), as nodes run: each its own native
/// state, the stage hand-offs and the control ops over TCP. On ggml-cpu (the GGML executor's graphs and its native state, which two
/// nodes cannot share in one process) and on the managed backend, the driver answers as one device of the same backend bit for
/// bit (DeepSeek V4.1's synthetic fixture).
/// </summary>
[Collection(DeepSeekRuntimeTensorParallelTests.Serial)]
public sealed class MultiNodeProcessTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-mn-proc-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private DeepSeekGoldens.Result OneDevice(DeepSeekGoldens.CaseSpec spec, MultiNodeHarness.Spec nodes, int[] forced)
    {
        using IDisposable flow = MultiNodeHarness.Settings(nodes);
        try
        {
            using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(nodes.Model, nodes.Backend);
            return forced != null ? DeepSeek4RuntimeGoldensTests.TeacherForcedGreedy(model, forced) : spec.Script(model);
        }
        finally { Reset(); }
    }

    private static void Reset()
    {
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null;
        StandardDecoderModel.ExactFloatProductsForTests.Value = false;
    }

    private void Compare(string caseName, MultiNodeHarness.Spec nodes)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        DeepSeekGoldens.Result one = OneDevice(spec, nodes, null);
        int[] forced = caseName.EndsWith("/greedy", StringComparison.Ordinal) ? one.Tokens : null;
        DeepSeekGoldens.Result placed;
        string log;
        try
        {
            placed = MultiNodeHarness.RunWithWorkerProcesses(nodes, _dir,
                driver => forced != null ? DeepSeek4RuntimeGoldensTests.TeacherForcedGreedy(driver, forced) : spec.Script(driver), out log);
        }
        finally { Reset(); }
        output.WriteLine(log);
        string label = $"{caseName}{(nodes.Yoco ? "@yoco" : "")} on {nodes.Backend}, {nodes.Mode} over {nodes.Peers.Length} processes " +
            $"(stages [{string.Join(",", nodes.Stages)}] x tp [{string.Join(",", nodes.Tp)}])";
        Assert.Equal(one.Outputs.Count, placed.Outputs.Count);
        for (int i = 0; i < one.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(placed.Outputs[i]),
                $"{label} output {i}: relL2 {MuseGlimmerGoldens.Distance(one.Outputs[i], placed.Outputs[i]).RelL2:E3} from one device");
        output.WriteLine($"{label}: {one.Outputs.Count} outputs bit-equal to one device");
    }

    private MultiNodeHarness.Spec LayerSplit(string caseName, BackendType backend, bool yoco, int nodes = 2)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        Directory.CreateDirectory(_dir);
        string path = DeepSeekGoldens.WriteFixture(spec.Fixture, _dir);
        var ones = new int[nodes];
        Array.Fill(ones, 1);
        return new MultiNodeHarness.Spec(path, backend, "ls", ones, (int[])ones.Clone(), MultiNodeHarness.LoopbackPeers(nodes),
            DeepSeekGoldens.CaseKvDtype, yoco);
    }

    /// <summary>A multi-node layer split of single-stage nodes, each node its own process, on ggml-cpu: the GGML executor's stage
    /// graphs with the stream, carry and stage extra crossing the processes.</summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v41-f32/decode", false)]
    [InlineData("v41/decode", false)]
    [InlineData("v41/greedy", false)]
    [InlineData("v41/decode", true)]
    public void LayerSplitProcessesMatchOneDeviceOnGgmlCpu(string caseName, bool yoco)
        => Compare(caseName, LayerSplit(caseName, BackendType.GgmlCpu, yoco));

    /// <summary>The same on the managed backend, each node its own process.</summary>
    [Theory]
    [InlineData("v41/decode", true)]
    [InlineData("v41/greedy", false)]
    public void LayerSplitProcessesMatchOneDeviceOnTheManagedBackend(string caseName, bool yoco)
        => Compare(caseName, LayerSplit(caseName, BackendType.Cpu, yoco));
}
