// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// MiniMax-H3-Image's opt-in reference key/value reuse as hosts take it (DiffusionRequest.ReuseReferenceKv; CLI
// --reuse-reference-kv, request field reuseReferenceKv): the family and the model declare it, the CLI documents and validates
// it, the server reads it for edits and refuses it on the generate route. The denoiser's side is
// MiniMaxH3ImageReferenceKvTests'.
using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using TensorSharp.Chat;
using TensorSharp.Cli;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.SharedDiffusion;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class MiniMaxH3ImageReferenceKvSurfaceTests
{
    [Fact]
    public void TheFamilyDeclaresIt()
    {
        IDiffusionFamily family = new MiniMaxH3ImageFamily(MiniMaxH3ImageSampling.ReleaseSigmas);
        Assert.True(family.ReusesReferenceKv);
        Assert.False(new DiffusionRequest().ReuseReferenceKv);
        Assert.False(new QwenImageParams().ReuseReferenceKv);
    }

    // ---- the CLI

    [Fact]
    public void TheUsagePageDocumentsTheFlag()
    {
        var page = new StringWriter();
        CliUsage.PrintUsage(page);
        Assert.Contains("--reuse-reference-kv", page.ToString(), StringComparison.Ordinal);
    }

    private sealed class FakeImageModel(bool reuses) : IImageGenerationModel
    {
        public string ImageModelFamily => reuses ? "minimax-h3-image" : "qwen_image";
        public bool SupportsImageEdit => true;
        public bool ReusesReferenceKv => reuses;
        public RgbImage GenerateImage(string prompt, QwenImageParams p = null) => throw new NotSupportedException();
        public RgbImage EditImage(string prompt, IReadOnlyList<RgbImage> inputs, QwenImageParams p) => throw new NotSupportedException();
    }

    [Fact]
    public void TheModelDecidesWhetherItApplies()
    {
        TensorSharp.Cli.Program.ValidateReuseReferenceKv(false, new FakeImageModel(false));
        TensorSharp.Cli.Program.ValidateReuseReferenceKv(false, null);
        TensorSharp.Cli.Program.ValidateReuseReferenceKv(true, new FakeImageModel(true));
        var other = Assert.Throws<ArgumentException>(() => TensorSharp.Cli.Program.ValidateReuseReferenceKv(true, new FakeImageModel(false)));
        Assert.Contains("--reuse-reference-kv", other.Message, StringComparison.Ordinal);
        Assert.Contains("qwen_image", other.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => TensorSharp.Cli.Program.ValidateReuseReferenceKv(true, null));
    }

    /// <summary>The other direction of the documented flag: MainCore (one long method with no seam) reads it, validates it
    /// against the model and hands it to the edit, and the multipart edit route reads the field.</summary>
    [Fact]
    public void TheCliAndTheMultipartRouteAcceptIt()
    {
        string root = FindRepoRoot();
        string program = File.ReadAllText(Path.Combine(root, "TensorSharp.Cli", "Program.cs"));
        Assert.Contains("case \"--reuse-reference-kv\": reuseReferenceKv = true; break;", program, StringComparison.Ordinal);
        Assert.Contains("ValidateReuseReferenceKv(reuseReferenceKv, model as", program, StringComparison.Ordinal);
        Assert.Contains("ReuseReferenceKv = reuseReferenceKv,", program, StringComparison.Ordinal);
        string adapter = File.ReadAllText(Path.Combine(root, "TensorSharp.Server", "ProtocolAdapters", "WebUiAdapter.cs"));
        Assert.Contains("\"reuseReferenceKv\"", adapter, StringComparison.Ordinal);
    }

    private static string FindRepoRoot()
    {
        var here = new DirectoryInfo(AppContext.BaseDirectory);
        while (here != null && !Directory.Exists(Path.Combine(here.FullName, "TensorSharp.Runtime")))
            here = here.Parent;
        return here?.FullName ?? throw new DirectoryNotFoundException("no repository root above " + AppContext.BaseDirectory);
    }

    // ---- the server

    private static JsonElement Json(string text) => JsonDocument.Parse(text).RootElement.Clone();

    [Fact]
    public void TheServerReadsTheFieldAndLeavesItOffByDefault()
    {
        Assert.False(WebUiChatService.ParseImageParameters(Json("{}")).ReuseReferenceKv);
        Assert.False(WebUiChatService.ParseImageParameters(Json("{\"reuseReferenceKv\":null}")).ReuseReferenceKv);
        Assert.False(WebUiChatService.ParseImageParameters(Json("{\"reuseReferenceKv\":false}")).ReuseReferenceKv);
        Assert.True(WebUiChatService.ParseImageParameters(Json("{\"reuseReferenceKv\":true}")).ReuseReferenceKv);
        var error = Assert.Throws<WebUiRequestRejectedException>(() =>
            WebUiChatService.ParseImageParameters(Json("{\"reuseReferenceKv\":\"yes\"}")));
        Assert.Equal(400, error.StatusCode);
    }

    [Fact]
    public void ItIsAnEditOption()
    {
        var error = Assert.Throws<WebUiRequestRejectedException>(() =>
            WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"reuseReferenceKv\":true}"), generate: true));
        Assert.Equal(400, error.StatusCode);
        Assert.Contains("/api/image-edit", error.Message, StringComparison.Ordinal);
        Assert.Equal("cat", WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"reuseReferenceKv\":false}"), generate: true));
        Assert.Equal("cat", WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"reuseReferenceKv\":true}"), generate: false));
    }
}
