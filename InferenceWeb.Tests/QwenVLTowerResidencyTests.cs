// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Reflection;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>
/// The Qwen-VL tower's GGML bindings beside a language model that serves experts from the host
/// (<see cref="Qwen35VisionEncoder.WarmUp"/>): the warm-up binds nothing, a request's encodes bind the weights and the
/// release after them drops every binding, the next encode binds them again and answers the same, and the tower's
/// disposal drops what it bound. Beside a model that fits its device the warm-up binds the weights and the bindings stay.
/// A binding is a device copy or, on Metal, a zero-copy wrap whose pages the GPU keeps wired
/// (<see cref="GgmlBasicOps.CachedBufferBytes"/> counts both). Synthetic one-block projector
/// (<see cref="QwenVLSyntheticMmprojBuilder"/>) on the pinned GGML GPU backend. The GGML ops keep resident only tensors
/// of at least 4 KB: on Metal the synthetic tower's patch embedding is one; on CUDA its linears run as F16 copies of a
/// few hundred bytes and none is, so there the test holds the release and the re-encode, not that something was bound.
/// </summary>
public sealed class QwenVLTowerResidencyTests : IDisposable
{
    private const int Side = 64;
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "qwenvl-residency-" + Guid.NewGuid().ToString("N"));
    private readonly string _mmproj;

    public QwenVLTowerResidencyTests()
    {
        Directory.CreateDirectory(_directory);
        _mmproj = QwenVLSyntheticMmprojBuilder.Write(Path.Combine(_directory, "mmproj.gguf"));
    }

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, true);
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void TheTowerKeepsNoBindingsBesideAModelServingExpertsFromTheHostOnMetal() => AssertResidency(GgmlBackendType.Metal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void TheTowerKeepsNoBindingsBesideAModelServingExpertsFromTheHostOnCuda() => AssertResidency(GgmlBackendType.Cuda);

    private void AssertResidency(GgmlBackendType backend)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], backend), 0);

        // Beside a model that fits its device the warm-up binds the tower (what the first request would otherwise pay),
        // and the disposal drops the bindings.
        IntPtr[] keys;
        bool bindsSyntheticTower = backend == GgmlBackendType.Metal;
        using (var fits = new Qwen35VisionEncoder(_mmproj, allocator) { ServesExpertsFromHostForTests = false })
        {
            fits.WarmUp();
            keys = TowerKeys(fits);
            if (bindsSyntheticTower) Assert.True(Bound(keys) > 0, "the warm-up bound none of the tower's tensors");
        }
        Assert.Equal(0, Bound(keys));

        using var tight = new Qwen35VisionEncoder(_mmproj, allocator) { ServesExpertsFromHostForTests = true };
        tight.WarmUp();
        Assert.Equal(0, Bound(TowerKeys(tight)));

        float[] pixels = Pixels(3);
        tight.BeginMediaPreparation();
        tight.BeginMediaPreparation();
        using Tensor first = tight.Encode(pixels, Side, Side);
        keys = TowerKeys(tight);
        long bound = Bound(keys);
        if (bindsSyntheticTower) Assert.True(bound > 0, "the encode bound none of the tower's tensors");
        tight.EndMediaPreparation();
        Assert.Equal(bound, Bound(keys));
        tight.EndMediaPreparation();
        Assert.Equal(0, Bound(keys));

        using Tensor second = tight.Encode(pixels, Side, Side);
        Assert.Equal(Values(first), Values(second));
        Assert.Equal(bound, Bound(keys));

        // Beside a model that fits, the release after a request keeps them.
        tight.ServesExpertsFromHostForTests = false;
        tight.ReleaseDeviceCopiesWhenHostServesExperts();
        Assert.Equal(bound, Bound(keys));
    }

    /// <summary>The host addresses the GGML ops bind the tower's tensors under (what
    /// <see cref="Qwen35VisionEncoder.ReleaseDeviceCopies"/> releases): its weights, their F16 and transposed copies, the
    /// position and rotary tables.</summary>
    private static IntPtr[] TowerKeys(Qwen35VisionEncoder encoder)
    {
        object Field(string name) => typeof(Qwen35VisionEncoder).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(encoder)!;
        var tensors = new List<Tensor>();
        tensors.AddRange(((Dictionary<string, Tensor>)Field("_weights")).Values);
        tensors.AddRange(((Dictionary<Tensor, Tensor>)Field("_f16Linears")).Values);
        tensors.AddRange(((Dictionary<string, Tensor>)Field("_transposedWeights")).Values);
        tensors.AddRange(((Dictionary<long, Tensor>)Field("_positionEmbeddingCache")).Values);
        foreach (var (cos, sin) in ((Dictionary<long, (Tensor Cos, Tensor Sin)>)Field("_ropeDeviceCache")).Values)
            tensors.AddRange(new[] { cos, sin });
        return tensors.Select(TensorComputePrimitives.GetStoragePointer).ToArray();
    }

    /// <summary>Host bytes bound under <paramref name="keys"/>: device copies and zero-copy wraps alike.</summary>
    private static long Bound(IntPtr[] keys) => keys.Sum(k => Math.Abs(GgmlBasicOps.CachedBufferBytes(k)));

    private static float[] Pixels(int seed)
    {
        var data = new float[3 * Side * Side];
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)Math.Sin((i + 1) * 0.013 * seed + seed);
        return data;
    }

    private static float[] Values(Tensor t)
    {
        using var contiguous = t.IsContiguous() ? null : Ops.NewContiguous(t);
        return (contiguous ?? t).GetElementsAsFloat((int)t.ElementCount());
    }
}
