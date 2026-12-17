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
/// The KDA head width of the GLM-5.3 Flash tensor-parallel synthetic fixtures (GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture) a
/// lane's tests write: 16 (two heads to a Q8_0 block), and 32 in the lane that pins ggml_metal, whose gated delta-net takes heads of a
/// multiple of 32 (ggml bb877c0c): the runtime refuses narrower ones there at load (Glm5NextDescriptorSwitchTests).
/// </summary>
internal static class Glm5NextTpFixtureLane
{
    internal static int KdaHeadDim => TestGates.PinnedGgmlBackend == TensorSharp.Runtime.BackendType.GgmlMetal ? 32 : 16;
}
