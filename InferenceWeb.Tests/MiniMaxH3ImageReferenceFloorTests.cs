// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source
// tree.
//
// MiniMax-H3-Image's opt-in reference floor (DiffusionRequest.ReferenceFloor; --reference-floor, referenceFloor): the short
// side below which a reference's copies are scaled up. Unset, both copies are diffusers' (the golden sizes of
// MiniMaxH3ImageEditTests); set, a smaller picture keeps its own size down to the floor, and every host refuses it where
// it cannot apply.
using System.Text.Json;
using TensorSharp.Chat;
using TensorSharp.Cli;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.SharedDiffusion;

namespace InferenceWeb.Tests;

public sealed class MiniMaxH3ImageReferenceFloorTests
{
    private static RgbImage Picture(int width, int height) => new(width, height, new float[width * height * 3]);

    private static IReferencePolicy Policy() => new MiniMaxH3ImageFamily(MiniMaxH3ImageSampling.ReleaseSigmas).References;

    [Theory]
    // a picture below the floor grows to the floor; one between the floor and 1024 keeps its size; larger ones are diffusers'
    [InlineData(384, 384, 512, 512, 512, 512, 512)]
    [InlineData(448, 448, 512, 512, 512, 512, 512)]
    [InlineData(700, 500, 512, 704, 512, 704, 512)]
    [InlineData(640, 768, 512, 640, 768, 640, 768)]
    [InlineData(300, 300, 256, 300, 300, 288, 288)]
    [InlineData(1254, 1254, 512, 1254, 1254, 1024, 1024)]
    [InlineData(3000, 1500, 512, 3000, 1500, 2048, 1024)]
    public void AFloorKeepsSmallerPicturesNearTheirOwnSize(int w, int h, int floor, int vaeW, int vaeH, int visionW, int visionH)
    {
        Assert.Equal((vaeW, vaeH), MiniMaxH3ImageReferences.VaeCopySize(w, h, floor));
        Assert.Equal((visionW, visionH), MiniMaxH3ImageReferences.VisionCopySize(w, h, floor));
    }

    [Theory]
    [InlineData(384, 384)]
    [InlineData(1254, 1254)]
    [InlineData(700, 500)]
    public void TheDefaultFloorIsDiffusersBound(int w, int h)
    {
        Assert.Equal(MiniMaxH3ImageReferences.BoundShortEdge(w, h, 1024, 2048), MiniMaxH3ImageReferences.VaeCopySize(w, h));
        Assert.Equal(MiniMaxH3ImageReferences.VaeCopySize(w, h), MiniMaxH3ImageReferences.VaeCopySize(w, h, 1024));
        Assert.Equal(MiniMaxH3ImageReferences.VisionCopySize(w, h), MiniMaxH3ImageReferences.VisionCopySize(w, h, 1024));
    }

    [Fact]
    public void ThePolicyReadsTheRequestsFloor()
    {
        IReferencePolicy policy = Policy();
        RgbImage small = Picture(384, 384);
        DiffusionCanvas canvas = DiffusionCanvas.Of(1024, 1024);
        var asked = new DiffusionRequest { ReferenceFloor = 512 };
        Assert.Equal((512, 512), Size(policy.ForVision(small, 0, canvas, asked).Image));
        Assert.Equal((512, 512), Size(policy.ForVae(small, 0, canvas, asked)));
        // No floor asked for: the model's own copies, as the two-argument policy makes them.
        var plain = new DiffusionRequest();
        Assert.Equal((1024, 1024), Size(policy.ForVision(small, 0, canvas, plain).Image));
        Assert.Equal((1024, 1024), Size(policy.ForVae(small, 0, canvas, plain)));
        Assert.Equal(Size(policy.ForVae(small, 0)), Size(policy.ForVae(small, 0, canvas, plain)));

        static (int, int) Size(RgbImage image) => (image.Width, image.Height);
    }

    [Fact]
    public void TheFamilyDeclaresItsRange()
    {
        IDiffusionFamily family = new MiniMaxH3ImageFamily(MiniMaxH3ImageSampling.ReleaseSigmas);
        Assert.Equal((256, 1024), family.ReferenceFloorRange);
    }

    // ---- the CLI

    [Fact]
    public void TheUsagePageDocumentsTheFlag()
    {
        var page = new StringWriter();
        CliUsage.PrintUsage(page);
        Assert.Contains("--reference-floor", page.ToString(), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("512", 512)]
    [InlineData("1024", 1024)]
    public void TheFlagTakesAWholeNumberOfPixels(string value, int floor) =>
        Assert.Equal(floor, TensorSharp.Cli.Program.ParseReferenceFloor(value));

    [Theory]
    [InlineData("half")]
    [InlineData("512.5")]
    [InlineData("-512")]
    [InlineData("")]
    public void AnythingElseIsRefused(string value)
    {
        var error = Assert.Throws<ArgumentException>(() => TensorSharp.Cli.Program.ParseReferenceFloor(value));
        Assert.Contains("--reference-floor", error.Message, StringComparison.Ordinal);
    }

    private sealed class FakeImageModel((int Min, int Max)? range) : IImageGenerationModel
    {
        public string ImageModelFamily => range == null ? "qwen_image" : "minimax-h3-image";
        public bool SupportsImageEdit => true;
        public (int Min, int Max)? ReferenceFloorRange => range;
        public RgbImage GenerateImage(string prompt, QwenImageParams p = null) => throw new NotSupportedException();
        public RgbImage EditImage(string prompt, IReadOnlyList<RgbImage> inputs, QwenImageParams p) => throw new NotSupportedException();
    }

    [Fact]
    public void TheModelDecidesWhetherAndWhichFloorsApply()
    {
        TensorSharp.Cli.Program.ValidateReferenceFloor(null, new FakeImageModel(null));
        TensorSharp.Cli.Program.ValidateReferenceFloor(512, new FakeImageModel((256, 1024)));
        var other = Assert.Throws<ArgumentException>(() => TensorSharp.Cli.Program.ValidateReferenceFloor(512, new FakeImageModel(null)));
        Assert.Contains("qwen_image", other.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => TensorSharp.Cli.Program.ValidateReferenceFloor(512, null));
        var low = Assert.Throws<ArgumentException>(() => TensorSharp.Cli.Program.ValidateReferenceFloor(128, new FakeImageModel((256, 1024))));
        Assert.Contains("between 256 and 1024", low.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => TensorSharp.Cli.Program.ValidateReferenceFloor(2048, new FakeImageModel((256, 1024))));
    }

    // ---- the server

    private static JsonElement Json(string text) => JsonDocument.Parse(text).RootElement.Clone();

    [Fact]
    public void TheServerReadsTheFieldAndLeavesItUnsetByDefault()
    {
        Assert.Null(WebUiChatService.ParseImageParameters(Json("{}")).ReferenceFloor);
        Assert.Null(WebUiChatService.ParseImageParameters(Json("{\"referenceFloor\":null}")).ReferenceFloor);
        Assert.Equal(512, WebUiChatService.ParseImageParameters(Json("{\"referenceFloor\":512}")).ReferenceFloor);
        var error = Assert.Throws<WebUiRequestRejectedException>(() =>
            WebUiChatService.ParseImageParameters(Json("{\"referenceFloor\":\"512\"}")));
        Assert.Equal(400, error.StatusCode);
    }

    [Fact]
    public void ItIsAnEditOption()
    {
        var error = Assert.Throws<WebUiRequestRejectedException>(() =>
            WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"referenceFloor\":512}"), generate: true));
        Assert.Equal(400, error.StatusCode);
        Assert.Contains("/api/image-edit", error.Message, StringComparison.Ordinal);
        Assert.Equal("cat", WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"referenceFloor\":512}"), generate: false));
    }
}
