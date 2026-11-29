// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.Models.Direct;
using TensorSharp.Models.WanVideo;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;
using Frozen = InferenceWeb.Tests.MiniMaxH3ImageGoldens.Frozen;

namespace InferenceWeb.Tests;

/// <summary>
/// Freezes the retired Wan DiT's steps (<see cref="WanDenoiserGoldens"/>) before it is deleted: opt in with TS_WAN_FREEZE_DIR=&lt;dir&gt;
/// and TS_WAN_FREEZE_BACKENDS=ggml,cpu[,cuda] (ggml: the GGML backend the process pins, TS_TEST_GGML_BACKEND). One lane file a
/// backend is written into the directory.
/// </summary>
public sealed class WanLegacyFreezeTests
{
    private readonly ITestOutputHelper _output;
    public WanLegacyFreezeTests(ITestOutputHelper output) => _output = output;

    [ModelFact("TS_WAN_FREEZE_DIR")]
    public void FreezeTheLegacyDitSteps()
    {
        string dir = Environment.GetEnvironmentVariable("TS_WAN_FREEZE_DIR");
        string backends = Environment.GetEnvironmentVariable("TS_WAN_FREEZE_BACKENDS") ?? "ggml,cpu";
        string work = Path.Combine(Path.GetTempPath(), "tensorsharp-wan-freeze-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(work);
        try
        {
            var paths = new Dictionary<string, string>();
            foreach (WanDenoiserGoldens.Fixture f in WanDenoiserGoldens.Fixtures)
            {
                string path = Path.Combine(work, f.Name + ".gguf");
                f.Write(path);
                paths[f.Name] = path;
            }
            foreach (string b in backends.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                BackendType backend = b switch
                {
                    "ggml" => TestGates.PinnedGgmlBackend,
                    "cpu" => BackendType.Cpu,
                    "cuda" => BackendType.Cuda,
                    _ => throw new ArgumentException("TS_WAN_FREEZE_BACKENDS lists ggml, cpu or cuda."),
                };
                string lane = WanDenoiserGoldens.LaneKey(backend);
                var cases = new Dictionary<string, WanDenoiserGoldens.Case>(StringComparer.Ordinal);
                IAllocator allocator = backend switch
                {
                    BackendType.Cpu => new CpuAllocator(BlasEnum.DotNet),
                    BackendType.Cuda => new CudaAllocator(),
                    _ => null,
                };
                using var ctx = allocator != null ? new DirectContext(allocator) : null;
                foreach (WanDenoiserGoldens.StepCase c in WanDenoiserGoldens.Cases)
                {
                    string path = paths[c.FixtureName];
                    using var gguf = new GgufFile(path);
                    using IWanDit dit = ctx != null ? new WanDirectDiT(ctx, gguf) : new WanDiT(gguf);
                    var rope = WanRope.Build(WanDenoiserGoldens.StepCase.LatentFrames, WanDenoiserGoldens.StepCase.HLen,
                        WanDenoiserGoldens.StepCase.WLen);
                    float[] v = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, WanDenoiserGoldens.StepCase.Seq, c.Seq0, c.Timestep0);
                    Assert.Equal((long)c.OutTok * WanDenoiserGoldens.StepCase.Seq, v.LongLength);
                    foreach (float x in v) Assert.True(float.IsFinite(x), $"{c.Name}: a non-finite velocity");
                    cases[c.Name] = new WanDenoiserGoldens.Case(lane, MiniMaxH3ImageGoldens.FileSha(path), false, Frozen.Of(v));
                    _output.WriteLine($"[wan-freeze] {lane} {c.Name}: {cases[c.Name].Velocity.Sha256} l2 {cases[c.Name].Velocity.L2:G6}");
                }
                (allocator as IDisposable)?.Dispose();
                string implementation = backend is BackendType.Cpu or BackendType.Cuda
                    ? "the retired direct Wan DiT (WanDirectDiT.Predict)"
                    : "the retired native Wan DiT (WanDiT.Predict, TSGgml_WanDitForward)";
                string file = Path.Combine(dir, lane.Replace('|', '.').Replace(' ', '.').Replace('(', '.').Replace(')', '.') + ".json");
                File.WriteAllText(file, WanDenoiserGoldens.ToJson(lane, implementation, cases));
                _output.WriteLine($"[wan-freeze] wrote {file}");
            }
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }
}
