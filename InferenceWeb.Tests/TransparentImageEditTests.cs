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
        // An RGB decode replaces color in proportion to visibility: weight .5 at alpha .25 edits an eighth.
        Assert.Equal(new float[] { 1, 0, 0, .875f, 0, .125f, 0, 0, 1 }, result.Pixels);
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
        var a = mask.ForConditioning(black, keepAlpha: false);
        var b = mask.ForConditioning(white, keepAlpha: false);
        Assert.Equal(new[] { .5f, .5f, .5f, .75f, .25f, .25f }, a.Pixels);
        Assert.Equal(a.Pixels, b.Pixels);
        Assert.Null(a.Alpha);
        Assert.Equal(0f, mask.Source.Pixels[0]);
        var legacy = EditMask.Create(new EditMaskOptions { Mask = Gray(0, 1) }, black);
        Assert.Same(black, legacy.ForConditioning(black, keepAlpha: false));
        Assert.Same(black, legacy.ForConditioning(black, keepAlpha: true));
    }

    [Fact]
    public void Conditioning_ForAnRgbaVaeKeepsAlphaAndStraightColorButNotHiddenRgb()
    {
        var black = new RgbImage(3, 1, [0, 0, 0, 1, 0, 0, 0, 1, 0], [0, .5f, 1]);
        var white = new RgbImage(3, 1, [1, 1, 1, 1, 0, 0, 0, 1, 0], [0, .5f, 1]);
        var mask = EditMask.Create(new EditMaskOptions { Mask = Gray(0, 1, 1), PreserveSourceAlpha = true }, black);
        var a = mask.ForConditioning(black, keepAlpha: true);
        var b = mask.ForConditioning(white, keepAlpha: true);
        Assert.Equal(new float[] { .5f, .5f, .5f, 1, 0, 0, 0, 1, 0 }, a.Pixels);
        Assert.Equal(a.Pixels, b.Pixels);
        Assert.Same(black.Alpha, a.Alpha);
        Assert.Equal(0f, black.Pixels[0]);
        // Nothing fully transparent: the RGBA picture is presented as it is.
        var translucent = new RgbImage(2, 1, [1, 0, 0, 0, 1, 0], [.25f, 1]);
        var matte = EditMask.Create(new EditMaskOptions { Mask = Gray(1, 1), ForegroundMatte = Gray(1, 1) }, translucent);
        Assert.Same(translucent, matte.ForConditioning(translucent, keepAlpha: true));
        Assert.Null(matte.ForConditioning(translucent, keepAlpha: false).Alpha);
    }

    [Fact]
    public void Sampled_CropsAPresentedCanvasLikeTheSource()
    {
        var source = new RgbImage(4, 1, [0, 0, 0, .25f, .25f, .25f, .5f, .5f, .5f, 1, 1, 1], [0, 1, 1, 0]);
        var mask = EditMask.Create(new EditMaskOptions { Mask = Gray(0, 1, 1, 0), PreserveSourceAlpha = true }, source)
            .CropToSelection(0);
        Assert.Same(mask.Reference, mask.Sampled(source));
        RgbImage presented = mask.ForConditioning(source, keepAlpha: true);
        RgbImage sampled = mask.Sampled(presented);
        Assert.Equal((2, 1), (sampled.Width, sampled.Height));
        Assert.Equal(new[] { .25f, .25f, .25f, .5f, .5f, .5f }, sampled.Pixels);
        Assert.Equal(new[] { 1f, 1f }, sampled.Alpha);
        Assert.Throws<ArgumentException>(() => mask.Sampled(Gray(0, 0)));
    }

    [Fact]
    public void RgbaDecode_PreserveDrawsStraightColorAndFillsMissingCoverageFromTheSource()
    {
        var red = new RgbImage(3, 1, [1, 0, 0, 1, 0, 0, 1, 0, 0], [.25f, 1, 1]);
        // Straight blue at the source's coverage, at half of it, and at full coverage.
        var blue = new RgbImage(3, 1, [0, 0, 1, 0, 0, 1, 0, 0, 1], [.25f, .5f, 1]);
        var mask = EditMask.Create(new EditMaskOptions { Mask = Gray(1, 1, .5f), PreserveSourceAlpha = true }, red);
        var result = mask.Composite(blue);
        Assert.Equal(red.Alpha, result.Alpha);
        // Pixel 0: the RGBA decode's straight color is not scaled by the source alpha. Pixel 1: half the kept coverage is
        // the decode's blue, the rest the source's red. Pixel 2: a plain half blend.
        Assert.Equal(new float[] { 0, 0, 1, .5f, 0, .5f, .5f, 0, .5f }, result.Pixels);
    }

    [Fact]
    public void RgbaDecode_MatteFillsMissingCoverageWithTheNeutralGray()
    {
        var hidden = new RgbImage(2, 1, [0, 1, 0, 0, 1, 0], [0, 0]);
        var blue = new RgbImage(2, 1, [0, 0, 1, 0, 0, 1], [.5f, 1]);
        var mask = EditMask.Create(new EditMaskOptions { Mask = Gray(1, 1), ForegroundMatte = Gray(1, .25f) }, hidden);
        var result = mask.Composite(blue);
        Assert.Equal(new[] { 1f, .25f }, result.Alpha);
        Assert.Equal(new float[] { .25f, .25f, .75f, 0, 0, 1 }, result.Pixels);
    }

    [Fact]
    public void PreserveMode_OnAnOpaqueSourceIsTheDefaultComposite()
    {
        var source = new RgbImage(3, 1, [1, 0, 0, .2f, .4f, .6f, 0, 1, 0]);
        var generated = new RgbImage(3, 1, [0, 0, 1, .7f, .1f, .3f, .9f, .9f, .9f]);
        var weights = Gray(.3f, .55f, 1);
        var plain = EditMask.Create(new EditMaskOptions { Mask = weights }, source).Composite(generated);
        var preserved = EditMask.Create(new EditMaskOptions { Mask = weights, PreserveSourceAlpha = true }, source).Composite(generated);
        Assert.Equal(plain.Pixels, preserved.Pixels);
        Assert.Null(preserved.Alpha);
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
