// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using TensorSharp.Models.Media;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.SharedDiffusion;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class TransparentImageEditTests
{
    private static RgbImage Gray(params float[] values) =>
        new(values.Length, 1, values.SelectMany(x => new[] { x, x, x }).ToArray());

    [Fact]
    public void ForegroundMatte_BlendsPremultipliedAndPreservesHiddenRgbOutsideMask()
    {
        var red = new RgbImage(4, 1, [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], [0, 0, 1, 1]);
        var blue = new RgbImage(4, 1, [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
        var mask = EditMask.Create(new EditMaskOptions
        {
            Mask = Gray(0, .5f, 1, 1), ForegroundMatte = Gray(1, 1, 0, .25f),
        }, red);
        var result = mask.Composite(blue);
        Assert.Equal(new[] { 0f, .5f, 0f, .25f }, result.Alpha);
        Assert.Equal(new float[] { 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1 }, result.Pixels);
        byte[] rgba = MediaCodecs.Image.DecodeRgba(ImageIO.EncodePng(result), out _, out _);
        Assert.Equal(new byte[] { 255, 0, 0, 0, 0, 0, 255, 128, 255, 0, 0, 0, 0, 0, 255, 64 }, rgba);
    }

    [Fact]
    public void PreserveMode_RetainsExactAlphaIncludingSemiTransparentEdges()
    {
        var red = new RgbImage(3, 1, [1, 0, 0, 1, 0, 0, 1, 0, 0], [0, .25f, 1]);
        var blue = new RgbImage(3, 1, [0, 0, 1, 0, 0, 1, 0, 0, 1]);
        var mask = EditMask.Create(new EditMaskOptions { Mask = Gray(1, .5f, 1), PreserveSourceAlpha = true }, red);
        var result = mask.Composite(blue);
        Assert.Equal(red.Alpha, result.Alpha);
        Assert.Equal(new float[] { 1, 0, 0, .5f, 0, .5f, 0, 0, 1 }, result.Pixels);
        Assert.Equal(new float[] { 1, (.25f + 1) / 2, 1 }, EditMask.Create(new EditMaskOptions
            { Mask = Gray(1, .5f, 1) }, red).Composite(blue).Alpha);
    }

    [Fact]
    public void Crop_KeepsMatteInSourceCoordinates()
    {
        var source = new RgbImage(4, 1, new float[12]);
        var mask = EditMask.Create(new EditMaskOptions
            { Mask = Gray(0, 0, 1, 0), ForegroundMatte = Gray(1, 0, .125f, 0) }, source).CropToSelection(0);
        Assert.Equal((2, 1), (mask.X, mask.Width));
        Assert.Equal(new[] { 1f, 1f, .125f, 1f }, mask.Composite(Gray(1)).Alpha);
    }

    [Fact]
    public void Conditioning_DoesNotSeeHiddenRgbAndDoesNotModifySource()
    {
        var black = new RgbImage(2, 1, [0, 0, 0, 1, 0, 0], [0, .5f]);
        var white = new RgbImage(2, 1, [1, 1, 1, 1, 0, 0], [0, .5f]);
        var mask = EditMask.Create(new EditMaskOptions { Mask = Gray(0, 1), PreserveSourceAlpha = true }, black);
        var a = mask.ForConditioning(black);
        var b = mask.ForConditioning(white);
        Assert.Equal(new[] { .5f, .5f, .5f, .75f, .25f, .25f }, a.Pixels);
        Assert.Equal(a.Pixels, b.Pixels);
        Assert.Null(a.Alpha);
        Assert.Equal(0f, mask.Source.Pixels[0]);
        var legacy = EditMask.Create(new EditMaskOptions { Mask = Gray(0, 1) }, black);
        Assert.Same(black, legacy.ForConditioning(black));
    }

    [Fact]
    public void ChangesRequireMaskAndValidIndependentMatte()
    {
        var source = Gray(0, 0);
        Assert.Throws<ArgumentException>(() => EditMask.Create(new EditMaskOptions { PreserveSourceAlpha = true }, source));
        Assert.Throws<ArgumentException>(() => EditMask.Create(new EditMaskOptions { Mask = source, ForegroundMatte = Gray(1) }, source));
        Assert.Throws<ArgumentException>(() => EditMask.Create(new EditMaskOptions
            { Mask = source, ForegroundMatte = Gray(0, 1), PreserveSourceAlpha = true }, source));
        Assert.Throws<ArgumentException>(() => EditMask.Create(new EditMaskOptions
            { Mask = source, ForegroundMatte = new RgbImage(2, 1, [1, 0, 0, 0, 0, 0]) }, source));
    }
}
