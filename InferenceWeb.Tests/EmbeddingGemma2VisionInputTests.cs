using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

public sealed class EmbeddingGemma2VisionInputTests
{
    /// <summary>EmbeddingGemma 2's raw [0, 1] pixels (the tower recenters them) give what SigLIP-normalized pixels give the
    /// two-argument constructor, which takes them as they are.</summary>
    [ModelFact("TENSORSHARP_EMBEDDINGGEMMA2_MMPROJ", GgmlBackend = BackendType.GgmlMetal)]
    public void RawImagePixelsMatchExplicitSiglipNormalizationAndTheTwoArgumentConstructorContract()
    {
        string path = Environment.GetEnvironmentVariable("TENSORSHARP_EMBEDDINGGEMMA2_MMPROJ")!;
        if (Directory.Exists(path)) path = TestGates.FindGguf(path, "mmproj")!;
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Metal), 0);
        const int width = 96, height = 96;
        float[] raw = Enumerable.Range(0, width * height * 3).Select(i => (i % 251) / 250f).ToArray();
        float[] normalized = raw.Select(value => 2 * value - 1).ToArray();
        using var rawTower = new Gemma4VisionTower(path, allocator, inputPixelsInZeroToOneRange: true);
        Assert.False(rawTower.IsUnified);
        using var rawOutput = rawTower.Encode(raw, width, height);
        float[] actual = rawOutput.GetElementsAsFloat((int)rawOutput.ElementCount());
        using var plainTower = new Gemma4VisionTower(path, allocator);
        using var expectedOutput = plainTower.Encode(normalized, width, height);
        float[] expected = expectedOutput.GetElementsAsFloat((int)expectedOutput.ElementCount());
        Assert.Equal(expectedOutput.Sizes.ToArray(), rawOutput.Sizes.ToArray());
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; ++i)
        {
            Assert.True(float.IsFinite(actual[i]));
            Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 2e-5f);
        }
        // The two-argument contract consumes already normalized pixels. A missing recenter must show on this nonuniform
        // input rather than pass by accident.
        using var unnormalizedOutput = plainTower.Encode(raw, width, height);
        float[] unnormalized = unnormalizedOutput.GetElementsAsFloat(expected.Length);
        Assert.True(unnormalized.Zip(expected, (a, b) => Math.Abs(a - b)).Max() > .01f);
    }
}
