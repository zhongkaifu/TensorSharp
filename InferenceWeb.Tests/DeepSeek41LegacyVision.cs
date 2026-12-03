// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Reflection;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The legacy V4.1 model's vision for the frozen vision cases (<see cref="DeepSeekGoldens"/>, stage S7 of
/// docs/design/deepseek-unified.md): the companion attached through <see cref="DeepSeek41Model.LoadVisionEncoder"/>, and a
/// second handle of the same native encoder (<c>TSGgml_Dsv41VisionLoad</c>, the same file on the same backend) that encodes the
/// cases' patch grids directly (the model's own handle encodes from an image file only). Goes with the legacy code.
/// <para>On ggml_metal the legacy names the companion's backend "Metal" (<c>DeepSeek41Model.ResolveVisionBackendName</c>), which
/// matches no ggml registry ("MTL"), so <c>LoadVisionEncoder</c> fails there (a legacy defect, recorded, not fixed: D13); the
/// Metal lane then loads the native encoder under the registry's name and attaches it as LoadVisionEncoder would.</para>
/// </summary>
internal sealed class LegacyVision : IDisposable
{
    private IntPtr _encoder;
    private readonly CpuAllocator _allocator = new(BlasEnum.DotNet);

    private LegacyVision(IntPtr encoder) => _encoder = encoder;

    /// <summary>The ggml registry name of a backend's device (what the native encoder matches).</summary>
    internal static string RegistryName(BackendType backend) => backend switch
    {
        BackendType.GgmlCpu => "CPU",
        BackendType.GgmlCuda => "CUDA",
        BackendType.GgmlVulkan => "Vulkan",
        BackendType.GgmlMetal => "MTL",
        _ => throw new NotSupportedException($"legacy V4.1 vision has no ggml backend for {backend}"),
    };

    internal static LegacyVision Attach(DeepSeek41Model model, string companion, BackendType backend)
    {
        try
        {
            model.LoadVisionEncoder(companion);
        }
        catch (InvalidDataException e) when (backend == BackendType.GgmlMetal)
        {
            Console.WriteLine($"[legacy vision] LoadVisionEncoder refused ggml_metal ({e.Message}); attaching the encoder under the registry name MTL");
            AttachUnderRegistryName(model, companion);
        }
        IntPtr encoder = GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionLoad(companion, RegistryName(backend), 0, Math.Min(Environment.ProcessorCount, 32));
        Assert.True(encoder != IntPtr.Zero, $"the legacy native vision encoder did not load {companion} on {backend}");
        var vision = new LegacyVision(encoder);
        int hidden = model.Config.HiddenSize;
        DeepSeekGoldens.RegisterVision(model, new DeepSeekGoldens.VisionAccess(
            (patches, rows, columns) => vision.Encode(patches, rows, columns, hidden),
            (values, rows, offset) =>
            {
                var tensor = new Tensor(vision._allocator, DType.Float32, rows, hidden);
                tensor.SetElementsAsFloat(values);
                model.SetVisionEmbeddings(tensor, offset);   // takes ownership
            }));
        return vision;
    }

    /// <summary>LoadVisionEncoder's work with the Metal registry's name: load the native encoder, attach it to the text
    /// executor, and set the model's companion state (the fields LoadVisionEncoder sets).</summary>
    private static void AttachUnderRegistryName(DeepSeek41Model model, string companion)
    {
        IntPtr vision = GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionLoad(companion, "MTL", 0, Math.Min(Environment.ProcessorCount, 32));
        Assert.True(vision != IntPtr.Zero, $"the legacy native vision encoder did not load {companion} on Metal");
        int[] info = GgmlDeepSeek41VisionNative.Info(vision);
        Assert.Equal(0, GgmlDeepSeek41VisionNative.TSGgml_Dsv41AttachVision(model.NativeHandle, vision));
        const BindingFlags any = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        typeof(DeepSeek41Model).GetField("_vision", any)!.SetValue(model, vision);
        typeof(DeepSeek41Model).GetProperty("ImageTokenId", any)!.SetValue(model, info[6]);
        typeof(DeepSeek41Model).GetProperty("ImageProcessor", any)!.SetValue(model,
            new DeepSeek41ImageProcessor(info[0], info[1], info[4], info[3], info[5]));
    }

    private float[] Encode(float[] patches, int rows, int columns, int hidden)
    {
        int span = Dsv41VisionFixture.SpanRows(rows, columns);
        var output = new float[(long)span * hidden];
        int got = GgmlDeepSeek41VisionNative.Encode(_encoder, patches, rows, columns, output);
        Assert.True(got == span, $"the legacy encoder returned {got} rows for a {rows} x {columns} patch grid, expected {span}" +
            (got < 0 ? ": " + GgmlBasicOps.LastNativeError() : ""));
        return output;
    }

    public void Dispose()
    {
        if (_encoder != IntPtr.Zero) GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionFree(_encoder);
        _encoder = IntPtr.Zero;
    }
}
