// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Distributed;
using TensorSharp.GGML;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>
/// The multi-node test harness (D12): one node of a multi-node placement, built alike by the test (the driver, node 0, in the
/// test process) and by a worker in its own process (<c>dotnet InferenceWeb.Tests.dll multinode-worker SPEC.json NODE</c>,
/// <see cref="TestHostProgram"/>). The GGML backends keep process-global native state (a process's ggml context, its
/// tensor-parallel ranks), so two GGML nodes cannot share one process: each node runs in its own over 127.0.0.1, as nodes do.
/// The spec carries every setting the nodes must agree on (the startup digest refuses a node that differs).
/// </summary>
internal static class MultiNodeHarness
{
    public const string WorkerVerb = "multinode-worker";

    /// <summary>One placement over the nodes. <see cref="Mode"/>: "ls" (a multi-node layer split, <see cref="Stages"/> x
    /// <see cref="Tp"/> per node) or "tp" (multi-node tensor parallelism, <see cref="Tp"/> ranks per node).
    /// <see cref="Draft"/>: a drafter (<c>--draft-model</c>) the driver attaches; the workers are given none (the nodes agree
    /// on its targets before the layer plan). <see cref="PromptChunk"/>: every node's prompt chunk rows (PromptChunkTokensForTests;
    /// 0: the family's), so a short prompt pipelines over the nodes in chunks. <see cref="Glm"/>: the GLM-5.3 Flash runtime family
    /// (<see cref="GlmDsaArchitecture"/>'s runtime model) instead of
    /// DeepSeek V4.1's.</summary>
    internal sealed record Spec(string Model, BackendType Backend, string Mode, int[] Stages, int[] Tp, string[] Peers,
        KvCacheDtype KvDtype, bool Yoco, bool ExactRows = false, bool? EngramOnHost = null, string Draft = null, int PromptChunk = 0,
        bool Glm = false);

    /// <summary>The flow's settings of a node (and of the one-device reference): KV dtype, YOCO, Engram placement, exact rows.</summary>
    public static IDisposable Settings(Spec spec)
    {
        IDisposable flow = KvCacheDtypeConfig.ForCurrentFlowInTests(spec.KvDtype);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = spec.Yoco ? null : 0;
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = spec.EngramOnHost;
        StandardDecoderModel.ExactFloatProductsForTests.Value = spec.ExactRows;
        return flow;
    }

    /// <summary>Node <paramref name="node"/>'s model (its group connects to every other node first).</summary>
    public static ModelBase CreateNode(Spec spec, int node)
    {
        IPEndPoint[] endpoints = spec.Peers.Select(IPEndPoint.Parse).ToArray();
        ITensorParallelGroup group = spec.Mode switch
        {
            "ls" => new DistributedLayerSplitGroup(LocalStageDevices(spec.Backend, spec.Stages[node], spec.Tp[node]), node, endpoints,
                spec.Tp[node], 0),
            "tp" => new DistributedTensorParallelGroup(LocalRanks(spec.Backend, spec.Tp[node]), node, endpoints),
            _ => throw new ArgumentException($"Unknown multi-node mode '{spec.Mode}'."),
        };
        try
        {
            ModelBase model = spec.Glm
                ? GlmDsaArchitecture.CreateRuntimeModel(spec.Model, spec.Backend, spec.Mode == "tp" ? spec.Tp[node] : 1, group)
                : DeepSeek41Architecture.CreateRuntimeModel(spec.Model, spec.Backend, spec.Mode == "tp" ? spec.Tp[node] : 1, group,
                    draftModelPath: node == 0 ? spec.Draft : null);
            if (spec.PromptChunk > 0) ((StandardDecoderModel)model).PromptChunkTokensForTests = spec.PromptChunk;
            return model;
        }
        catch
        {
            group.Dispose();
            throw;
        }
    }

    /// <summary>A layer-split node's devices: simulated host devices on the managed backend, ggml-cpu's one device, a node's
    /// first ggml-cuda GPUs (one a stage; every process of a test sees the same GPUs, so its nodes share them).</summary>
    private static ITensorParallelGroup LocalStageDevices(BackendType backend, int stages, int tp) => backend switch
    {
        BackendType.Cpu => new SimulatedDeviceGroup(stages * tp),
        BackendType.GgmlCpu when stages * tp == 1 => ModelBase.CreateGgmlLocalLayerSplitGroup(BackendType.GgmlCpu, 1),
        BackendType.GgmlCuda when tp == 1 => ModelBase.CreateGgmlLocalLayerSplitGroup(BackendType.GgmlCuda, stages),
        _ => throw new NotSupportedException($"The harness has no {stages} x {tp} node devices on {backend}."),
    };

    /// <summary>A tensor-parallel node's ranks: simulated host devices on the managed backend, loopback ranks on ggml-cpu.</summary>
    private static ITensorParallelGroup LocalRanks(BackendType backend, int ranks) => backend switch
    {
        BackendType.Cpu => new SimulatedDeviceGroup(ranks),
        BackendType.GgmlCpu => new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(GgmlBackendType.Cpu, ranks)),
        _ => throw new NotSupportedException($"The harness has no {ranks} ranks on {backend}."),
    };

    /// <summary>The worker process: node <c>args[1]</c> of the spec in <c>args[0]</c>, until the driver shuts it down.</summary>
    public static int RunWorker(string[] args)
    {
        if (args.Length != 2) { Console.Error.WriteLine("usage: multinode-worker SPEC.json NODE"); return 2; }
        Spec spec = JsonSerializer.Deserialize<Spec>(File.ReadAllText(args[0])) ?? throw new ArgumentException("An empty spec.");
        int node = int.Parse(args[1], System.Globalization.CultureInfo.InvariantCulture);
        try
        {
            using IDisposable flow = Settings(spec);
            using ModelBase model = CreateNode(spec, node);
            Console.WriteLine($"[multinode-worker] node {node} loaded; mirroring the driver.");
            model.RunDistributedWorkerLoop();
            Console.WriteLine($"[multinode-worker] node {node} shut down.");
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"[multinode-worker] node {node} failed: {e}");
            return 1;
        }
    }

    /// <summary>
    /// <paramref name="script"/> on the driver (node 0, in this process) of the spec's nodes, nodes 1.. each a worker process.
    /// The workers' output is returned beside the result for the test's log.
    /// </summary>
    public static T RunWithWorkerProcesses<T>(Spec spec, string dir, Func<ModelBase, T> script, out string workerLog,
        TimeSpan? deadline = null)
    {
        var log = new StringBuilder();
        var workers = new List<Process>();
        ModelBase driver = null;
        try
        {
            TimeSpan limit = deadline ?? TimeSpan.FromMinutes(10);
            T result = Task.Run(() =>
            {
                using IDisposable flow = Settings(spec);
                driver = StartProcessNodes(spec, dir, workers, log);
                return script(driver);
            }).WaitAsync(limit).GetAwaiter().GetResult();
            driver.Dispose();   // the shutdown control releases the workers
            driver = null;
            EndWorkerProcesses(workers);
            lock (log) workerLog = log.ToString();
            return result;
        }
        catch (Exception e)
        {
            foreach (Process p in workers)
                try { p.WaitForExit(2000); } catch (InvalidOperationException) { }
            lock (log) throw new InvalidOperationException($"The multi-node run failed: {e.Message}\nworkers:\n{log}", e);
        }
        finally
        {
            driver?.Dispose();
            KillWorkerProcesses(workers);
        }
    }

    /// <summary>
    /// The spec's nodes 1.. as worker processes (added to <paramref name="workers"/>, their output to <paramref name="log"/>), then
    /// the driver (node 0) in this process under the caller's flow settings, its control started: disposing the driver shuts the
    /// workers down (<see cref="EndWorkerProcesses"/> waits for them).
    /// </summary>
    public static ModelBase StartProcessNodes(Spec spec, string dir, List<Process> workers, StringBuilder log)
    {
        int nodes = spec.Peers.Length;
        Directory.CreateDirectory(dir);
        string specPath = Path.Combine(dir, $"multinode-spec-{Guid.NewGuid():N}.json");
        File.WriteAllText(specPath, JsonSerializer.Serialize(spec));
        for (int node = 1; node < nodes; node++)
        {
            var start = new ProcessStartInfo
            {
                FileName = DotnetHost(), RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false,
                CreateNoWindow = true, WorkingDirectory = dir,
            };
            foreach (string arg in new[] { typeof(MultiNodeHarness).Assembly.Location, WorkerVerb, specPath,
                         node.ToString(System.Globalization.CultureInfo.InvariantCulture) })
                start.ArgumentList.Add(arg);
            // The worker reads no placement from the environment: the spec is the whole configuration.
            foreach (string name in new[] { "TENSORSHARP_TP_DEGREE", "TENSORSHARP_LAYER_SPLIT_DEGREE", "TENSORSHARP_TP_NODE_ID",
                         "TENSORSHARP_TP_PEERS", LayerSplitPlan.DriverStageVariable, "KV_CACHE_DTYPE", "TS_DSV41_YOCO_KEEP" })
                start.Environment.Remove(name);
            var process = new Process { StartInfo = start };
            int id = node;
            process.OutputDataReceived += (_, e) => { if (e.Data != null) lock (log) log.AppendLine($"[node {id}] {e.Data}"); };
            process.ErrorDataReceived += (_, e) => { if (e.Data != null) lock (log) log.AppendLine($"[node {id} err] {e.Data}"); };
            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            lock (workers) workers.Add(process);
        }
        ModelBase driver = CreateNode(spec, 0);
        try
        {
            driver.BeginDistributedDriver();
            return driver;
        }
        catch
        {
            driver.Dispose();
            throw;
        }
    }

    /// <summary>The workers end after their driver's shutdown control (each within a minute, exit code 0); they are removed.</summary>
    public static void EndWorkerProcesses(List<Process> workers)
    {
        Process[] ended;
        lock (workers) ended = workers.ToArray();
        foreach (Process p in ended)
        {
            if (!p.WaitForExit((int)TimeSpan.FromSeconds(60).TotalMilliseconds))
                throw new TimeoutException("A worker node did not exit after the driver's shutdown.");
            p.WaitForExit();
            if (p.ExitCode != 0) throw new InvalidOperationException($"A worker node exited with {p.ExitCode}.");
            lock (workers) workers.Remove(p);
            p.Dispose();
        }
    }

    /// <summary>Any worker still running is killed (a failed run).</summary>
    public static void KillWorkerProcesses(List<Process> workers)
    {
        Process[] left;
        lock (workers) { left = workers.ToArray(); workers.Clear(); }
        foreach (Process p in left)
        {
            try { if (!p.HasExited) p.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            p.Dispose();
        }
    }

    /// <summary>Free 127.0.0.1 endpoints, one a node.</summary>
    public static string[] LoopbackPeers(int count)
    {
        var listeners = Enumerable.Range(0, count).Select(_ => new TcpListener(IPAddress.Loopback, 0)).ToArray();
        try
        {
            foreach (var listener in listeners) listener.Start();
            return listeners.Select(listener => ((IPEndPoint)listener.LocalEndpoint).ToString()).ToArray();
        }
        finally { foreach (var listener in listeners) listener.Stop(); }
    }

    /// <summary>The dotnet host running this process (the test host's own), else "dotnet" on the PATH.</summary>
    private static string DotnetHost()
    {
        string path = Environment.ProcessPath;
        return path != null && Path.GetFileNameWithoutExtension(path).Equals("dotnet", StringComparison.OrdinalIgnoreCase) ? path : "dotnet";
    }
}

/// <summary>The test assembly's entry point: <c>dotnet InferenceWeb.Tests.dll multinode-worker ...</c> runs a worker node of
/// <see cref="MultiNodeHarness"/>, <c>mcp-fixture-server</c> the MCP server of <see cref="McpFixtureServer"/>, and
/// <c>starts-and-ends</c> the host of <see cref="EndingHostFixture"/>; the test runner never calls it.</summary>
internal static class TestHostProgram
{
    public static int Main(string[] args) => args.Length == 0 ? 0 : args[0] switch
    {
        MultiNodeHarness.WorkerVerb => MultiNodeHarness.RunWorker(args[1..]),
        McpFixtureServer.Verb => McpFixtureServer.Run(args[1..]),
        EndingHostFixture.Verb => EndingHostFixture.Run(),
        _ => 0,
    };
}
