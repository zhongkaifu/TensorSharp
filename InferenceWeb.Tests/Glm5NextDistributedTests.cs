// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Net;
using System.Net.Sockets;
using TensorSharp;
using TensorSharp.Distributed;
using TensorSharp.Models;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>Real TCP between two nodes in this process: GLM-5.3 Flash's multi-node load on the shared decoder runtime's family
/// (Glm5NextRuntimeModel; ported from the legacy native executor's distributed checks at stage S11 of
/// docs/design/glm53flash-unified.md) refuses nodes that disagree before any weight loads, and a node that fails releases its
/// file and aborts its waiting peer. The nodes' outputs against one process are Glm5NextRuntimeTensorParallelTests'
/// TwoNodesMatchOneProcessOnTheManagedBackend and MultiNodeProcessTests'.</summary>
public sealed class Glm5NextDistributedTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _directory = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), $"glm-distributed-{Guid.NewGuid():N}")).FullName;
    public void Dispose() { try { Directory.Delete(_directory, recursive: true); } catch (IOException) { } }

    private string Fixture(string name, int heads = 8) =>
        GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture(Path.Combine(_directory, name + ".gguf"),
            heads, quantizeAttentionOutput: true, numLayers: 6, mixedAttention: true,
            routedExperts: true, quantizeExperts: true);

    private static EnvScope EnvironmentForFixture()
    {
        var environment = new EnvScope();
        environment.ClearSpeculationVars();
        environment.Set("MAX_CONTEXT", "256");
        return environment;
    }

    private static ModelBase Load(string path, ITensorParallelGroup group, int stages = 1)
        => GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 1, group, stages);

    [Fact]
    public async Task DifferentModelMetadataAbortsBothNodesBeforeWeightsLoad()
    {
        using var environment = EnvironmentForFixture();
        string[] paths = [Fixture("first", heads: 8), Fixture("second", heads: 12)];
        var endpoints = Endpoints(2);
        var outcomes = await Task.WhenAll(Enumerable.Range(0, 2).Select(node => Task.Run(() =>
        {
            using var group = new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0);
            return Record.Exception(() => { using ModelBase model = Load(paths[node], group); });
        }))).WaitAsync(TimeSpan.FromSeconds(60));
        foreach (Exception error in outcomes) output.WriteLine(error == null ? "(none)" : $"{error.GetType().Name}: {error.Message}");
        Assert.All(outcomes, error => Assert.Contains("different model metadata", Assert.IsType<InvalidOperationException>(error).Message));
    }

    [Fact]
    public async Task MalformedMetadataReleasesTheFileAndAbortsTheWaitingPeer()
    {
        using var environment = EnvironmentForFixture();
        string invalid = Path.Combine(_directory, "invalid.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(invalid); // structurally valid GGUF, no model dimensions
        string[] paths = [invalid, Fixture("valid")];
        var endpoints = Endpoints(2);
        var groups = await Task.WhenAll(Enumerable.Range(0, 2).Select(node => Task.Run(() =>
            new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0)))).WaitAsync(TimeSpan.FromSeconds(20));
        try
        {
            var outcomes = await Task.WhenAll(Enumerable.Range(0, 2).Select(node => Task.Run(() =>
                Record.Exception(() => { using ModelBase model = Load(paths[node], groups[node]); }))))
                .WaitAsync(TimeSpan.FromSeconds(60));
            foreach (Exception error in outcomes) output.WriteLine(error == null ? "(none)" : $"{error.GetType().Name}: {error.Message}");
            Assert.All(outcomes, Assert.NotNull);
            // A failed constructor must release its GGUF mapping, not rely on GC.
            using var exclusive = new FileStream(invalid, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        }
        finally { foreach (var group in groups) group.Dispose(); }
    }

    private static IPEndPoint[] Endpoints(int count)
    {
        var listeners = Enumerable.Range(0, count).Select(_ => new TcpListener(IPAddress.Loopback, 0)).ToArray();
        try
        {
            foreach (var listener in listeners) listener.Start();
            return listeners.Select(listener => (IPEndPoint)listener.LocalEndpoint).ToArray();
        }
        finally { foreach (var listener in listeners) listener.Stop(); }
    }
}
