// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp.Models;
using TensorSharp.Models.Architecture;

namespace InferenceWeb.Tests;

/// <summary>
/// The <c>deepseek41</c> descriptor: the registry builds the shared decoder runtime's family (<see cref="DeepSeek41RuntimeModel"/>)
/// with the shared runtime's serving contract on every backend, and refuses a block-quantized KV cache at load with the family's
/// own reason. DeepSeek V4 (<c>deepseek4</c>) is refused as removed.
/// </summary>
public sealed class DeepSeek41ArchitectureTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv41-arch-" + Guid.NewGuid().ToString("N"));

    public DeepSeek41ArchitectureTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>
    /// DeepSeek V4 (<c>deepseek4</c>) support was removed on 2026-12-04 (docs/design/deepseek-unified.md D16): no descriptor
    /// claims the name, and a GGUF that declares it is refused at load with one reason that names the removal and the supported
    /// DeepSeek V4.1, never as an unknown architecture and never by falling back to V4.1's descriptor.
    /// </summary>
    [Fact]
    public void DeepSeekV4IsRefusedAtLoadAsRemoved()
    {
        Assert.False(ModelArchitectureRegistry.TryGet("deepseek4", out _));
        Assert.DoesNotContain(BuiltInArchitectures.Descriptors,
            d => d.Aliases.Contains("deepseek4", StringComparer.OrdinalIgnoreCase));
        string dir = Path.Combine(Path.GetTempPath(), "ts-dsv4-removed-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "DeepSeek-V4-Flash-UD-Q2_K_XL-00001-of-00003.gguf");
            SyntheticGguf.Write(path,
                new List<SyntheticGguf.Kv> { new SyntheticGguf.Str { Key = "general.architecture", V = "deepseek4" } },
                new List<SyntheticGguf.Tensor> { SyntheticGguf.Gen("token_embd.weight", 1f, 8, 4) });
            var error = Assert.Throws<NotSupportedException>(() => ModelBase.Create(path, BackendType.Cpu));
            Assert.Equal(ModelArchitectureRegistry.RemovedArchitectures["deepseek4"], error.Message);
            Assert.StartsWith("DeepSeek V4 support was removed on 2026-12-04", error.Message);
            Assert.Contains("DeepSeek V4.1 Flash (general.architecture 'deepseek41'", error.Message);
            Assert.DoesNotContain("Unsupported architecture", error.Message);
            Assert.True(ModelLoadRefusal.TryDescribe(error, out string reason), "the removal must be a load refusal (exit 2)");
            Assert.DoesNotContain('\n', reason);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }

    [Fact]
    public void TheDescriptorCarriesTheSharedRuntimesContractOnEveryBackend()
    {
        Assert.True(ModelArchitectureRegistry.TryGet("deepseek41", out var v41));
        Assert.Same(DeepSeek41Architecture.Descriptor, v41);
        v41.Validate();
        Assert.Equal(ServingImplementation.SharedRuntime, v41.Serving.Implementation);
        Assert.True(v41.Serving.HasRoutedExperts);
        Assert.Equal(ServingContract.AllBackends, v41.Serving.Backends);
        foreach (BackendType backend in ServingContract.AllBackends)
        {
            Assert.True(v41.Serving.ContinuousBatching.IsSupportedOn(backend), $"continuous batching on {backend}");
            Assert.True(v41.Serving.ExpertOffload.IsSupportedOn(backend), $"expert offload on {backend}");
        }
        foreach (BackendType backend in ServingContract.MultiDeviceBackends)
        {
            Assert.True(v41.Serving.TensorParallel.IsSupportedOn(backend), $"--tp on {backend}");
            Assert.True(v41.Serving.LayerSplit.IsSupportedOn(backend), $"--layer-split on {backend}");
            Assert.True(v41.Serving.HybridParallel.IsSupportedOn(backend), $"the hybrid on {backend}");
        }
        // No load hook: the runtime family checks its own checkpoint, drafter and KV cache dtype when it is built.
        Assert.Null(v41.ApplyNativeTunables);
        Assert.Equal(new[] { "deepseek41.vision.gguf" }, v41.ProjectorFileHints);
    }

    /// <summary>The registry's factory builds the runtime family on the synthetic V4.1 fixture.</summary>
    [Fact]
    public void TheRegistryBuildsTheRuntimeFamily()
    {
        string path = DeepSeekGoldens.WriteFixture("v41", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        using ModelBase model = ModelBase.Create(path, BackendType.Cpu);
        Assert.IsType<DeepSeek41RuntimeModel>(model);
        Assert.Equal("deepseek41", model.Config.Architecture);
        Assert.Equal(KvCacheDtype.F16, model.KvCacheDtype);
    }

    /// <summary>A q8_0 / q4_0 KV cache is refused at load with the family's reason (design D7): the caches are F16 on every
    /// executor; an F32 request loads with F16 caches.</summary>
    [Theory]
    [InlineData(KvCacheDtype.Q8_0)]
    [InlineData(KvCacheDtype.Q4_0)]
    [InlineData(KvCacheDtype.F32)]
    public void BlockQuantizedKvCacheIsRefusedAndF32NarrowsToF16(KvCacheDtype dtype)
    {
        string path = DeepSeekGoldens.WriteFixture("v41", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(dtype);
        if (!dtype.IsBlockQuantized())
        {
            using ModelBase model = ModelBase.Create(path, BackendType.Cpu);
            Assert.Equal(KvCacheDtype.F16, model.KvCacheDtype);
            return;
        }
        var error = Assert.Throws<NotSupportedException>(() => ModelBase.Create(path, BackendType.Cpu));
        Assert.Equal(DeepSeek4Architecture.BlockQuantizedKvCacheError("DeepSeek V4.1", dtype, v41: true), error.Message);
        Assert.StartsWith($"KV_CACHE_DTYPE={dtype.ToShortString()} is not supported by DeepSeek V4.1", error.Message);
    }

    [Fact]
    public void TensorParallelismOnGgmlCudaCreatesNoManagedCollectives()
    {
        TensorSharp.ITensorParallelGroup group = null;
        Assert.Equal(4, ModelBase.ResolveTensorParallelSupport(DeepSeek41Architecture.Descriptor,
            BackendType.GgmlCuda, 4, ref group, out int split));
        Assert.Equal(1, split);
        Assert.Null(group);
    }
}
