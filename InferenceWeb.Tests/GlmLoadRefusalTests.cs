// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The load refusals stage S11 of docs/design/glm53flash-unified.md added when it deleted GLM-5.3 Flash's legacy (D101, D102):
// glm-dsa's two implementations (GlmDsaModel and the native whole-model executor) refuse a GLM-5.3 Flash file and a NoPE-only
// glm-dsa file, and the runtime family refuses KDA heads ggml-metal's gated delta-net cannot run, each as a load refusal (one line,
// exit 2 in the hosts), not a process abort or a run on deleted code.
using System;
using System.IO;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GlmLoadRefusalTests : IDisposable
{
    private readonly string _dir = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "ts-glm-refusal-" + Guid.NewGuid().ToString("N"))).FullName;
    private readonly EnvScope _env = new();

    public GlmLoadRefusalTests()
    {
        _env.ClearSpeculationVars();
        _env.Set("MAX_CONTEXT", "256");
        _env.Set("TS_GLM_NATIVE", null);
    }

    public void Dispose()
    {
        _env.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private string Flash(int kdaHeadDim = 16) => GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture(
        Path.Combine(_dir, $"flash-{kdaHeadDim}.gguf"), numHeads: 4, quantizeAttentionOutput: false, numLayers: 2, kdaHeadDim: kdaHeadDim);

    [Fact]
    public void GlmDsaModel_RefusesAGlm5NextFile()
    {
        var ex = Assert.Throws<NotSupportedException>(() => { using var model = new GlmDsaModel(Flash(), BackendType.Cpu); });
        Assert.Contains("runs on the shared decoder runtime", ex.Message);
        Assert.True(ModelLoadRefusal.IsRefusal(ex));
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void TheNativeGlmExecutor_RefusesAGlm5NextFile()
    {
        IntPtr handle = GgmlGlmNative.LoadModel(Flash(), 1, 256, 16, 2, backendName: "CPU", ctxIsHardLimit: true);
        try
        {
            Assert.Equal(IntPtr.Zero, handle);
            Assert.Contains("runs on the shared decoder runtime", GgmlBasicOps.LastNativeError(""));
        }
        finally
        {
            if (handle != IntPtr.Zero) GgmlGlmNative.Free(handle);
        }
    }

    [Fact]
    public void GlmDsaModel_RefusesANoPeOnlyFile_OnTheManagedPath()
    {
        string path = GlmDsaSyntheticModelBuilder.WriteWithoutRope(Path.Combine(_dir, "nope.gguf"));
        var ex = Assert.ThrowsAny<InvalidOperationException>(() => { using var model = new GlmDsaModel(path, BackendType.Cpu); });
        Assert.Contains("rope.dimension_count must be positive", ex.Message);
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void TheNativeGlmExecutor_RefusesANoPeOnlyFile()
    {
        string path = GlmDsaSyntheticModelBuilder.WriteWithoutRope(Path.Combine(_dir, "nope.gguf"));
        var ex = Assert.Throws<ModelLoadRefusedException>(() => { using var model = ModelBase.Create(path, BackendType.GgmlCpu); });
        Assert.Contains("rope.dimension_count", ex.Message);
    }

    /// <summary>ggml-metal's GATED_DELTA_NET takes heads of a multiple of 32 and aborted the process on the 16-wide fixture's first
    /// graph: the runtime family refuses the load instead, and takes the 32-wide variant.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TheRuntimeOnGgmlMetal_RefusesKdaHeadsNotAMultipleOf32()
    {
        var ex = Assert.Throws<NotSupportedException>(() =>
        {
            using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(Flash(16), BackendType.GgmlMetal);
        });
        Assert.Contains("multiple of 32", ex.Message);
        Assert.True(ModelLoadRefusal.IsRefusal(ex));

        using ModelBase wide = GlmDsaArchitecture.CreateRuntimeModel(Flash(32), BackendType.GgmlMetal);
        float[] logits = wide.ForwardRefill(new[] { 65, 66, 67 });
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));
    }
}
