using Xunit.Sdk;

namespace InferenceWeb.Tests;

[TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
public sealed class GlmNativeCudaFactAttribute : FactAttribute, ITraitAttribute
{
    public string RequiresValue => "Cuda";

    public GlmNativeCudaFactAttribute(int minimumGpuCount = 1)
    {
        Skip = Environment.GetEnvironmentVariable("TS_TEST_GLM_CUDA") != "1"
            ? "Requires TS_TEST_GLM_CUDA=1 for the native GLM CUDA fixture."
            : TestGates.CudaSkip;
        if (Skip == null && minimumGpuCount > 1)
        {
            // GLM owns its CUDA backends independently of the process-global
            // GGML backend (which the test initializer normally pins to CPU).
            int available = TensorSharp.Cuda.CudaDevice.GetDeviceCount();
            if (available < minimumGpuCount)
                Skip = $"Requires {minimumGpuCount} visible CUDA devices; found {available}.";
        }
    }
}

[TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
public sealed class GlmNativeHooksFactAttribute : FactAttribute, ITraitAttribute
{
    public string RequiresValue => "NativeTestHooks";

    public GlmNativeHooksFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("TS_TEST_GLM_NATIVE_HOOKS") != "1")
            Skip = "Requires TS_TEST_GLM_NATIVE_HOOKS=1 and a native library built with test hooks.";
    }
}

[TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
public sealed class GlmNativeHooksCudaFactAttribute : FactAttribute, ITraitAttribute
{
    public string RequiresValue => "Cuda";

    public GlmNativeHooksCudaFactAttribute(int minimumGpuCount = 1)
    {
        Skip = Environment.GetEnvironmentVariable("TS_TEST_GLM_NATIVE_HOOKS") != "1"
            ? "Requires TS_TEST_GLM_NATIVE_HOOKS=1 and a native library built with test hooks."
            : new GlmNativeCudaFactAttribute(minimumGpuCount).Skip;
    }
}

/// <summary>
/// [Fact] that runs GLM-5.3 Flash's 16-wide-KDA-head synthetic fixtures (GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture) on
/// the pinned GGML backend: skips on ggml_metal, whose GATED_DELTA_NET kernel takes heads of a multiple of 32 (ggml bb877c0c,
/// ggml-metal-device.m), and in a lane whose pinned backend is not usable (<see cref="TestGates.GgmlPinSkip"/>). ggml_cpu,
/// ggml_cuda and ggml_vulkan run them.
/// </summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class PinnedGgmlNarrowKdaFactAttribute : FactAttribute
{
    public PinnedGgmlNarrowKdaFactAttribute()
    {
        Skip = PinnedGgmlNarrowKda.Skip;
    }
}

/// <summary>[Theory] variant of <see cref="PinnedGgmlNarrowKdaFactAttribute"/>.</summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class PinnedGgmlNarrowKdaTheoryAttribute : TheoryAttribute
{
    public PinnedGgmlNarrowKdaTheoryAttribute()
    {
        Skip = PinnedGgmlNarrowKda.Skip;
    }
}

internal static class PinnedGgmlNarrowKda
{
    internal static string Skip => TestGates.PinnedGgmlBackend == TensorSharp.Runtime.BackendType.GgmlMetal
        ? "ggml-metal's GATED_DELTA_NET takes KDA heads of a multiple of 32; this fixture's are 16 wide (ggml_cpu, ggml_cuda and ggml_vulkan run it)."
        : TestGates.GgmlPinSkip(TestGates.PinnedGgmlBackend);
}
