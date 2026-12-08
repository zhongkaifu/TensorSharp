// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// MiniMax-H3-Image's opt-in text-encoder key/value reuse as hosts take it (DiffusionRequest.ReuseTextEncoderKv; request field
// reuseTextEncoderKv): the family and the model declare it, the server reads it for edits (JSON and multipart) and refuses
// it on the generate route, and the API page documents the field. A request field only: an image model's CLI run is one
// edit a process, which has no earlier edit's rows to reuse, so the CLI has no flag (and its usage page names none). The
// conditioner's side is MiniMaxH3ImageTextPrefixTests'.
using System;
using System.IO;
using System.Text.Json;
using TensorSharp.Chat;
using TensorSharp.Cli;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.SharedDiffusion;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class MiniMaxH3ImageTextEncoderKvSurfaceTests
{
    [Fact]
    public void TheFamilyDeclaresItAndItIsOffByDefault()
    {
        IDiffusionFamily family = new MiniMaxH3ImageFamily(MiniMaxH3ImageSampling.ReleaseSigmas);
        Assert.True(family.ReusesTextEncoderKv);
        Assert.False(new DiffusionRequest().ReuseTextEncoderKv);
        Assert.False(new QwenImageParams().ReuseTextEncoderKv);
    }

    private static JsonElement Json(string text) => JsonDocument.Parse(text).RootElement.Clone();

    [Fact]
    public void TheServerReadsTheFieldAndLeavesItOffByDefault()
    {
        Assert.False(WebUiChatService.ParseImageParameters(Json("{}")).ReuseTextEncoderKv);
        Assert.False(WebUiChatService.ParseImageParameters(Json("{\"reuseTextEncoderKv\":null}")).ReuseTextEncoderKv);
        Assert.False(WebUiChatService.ParseImageParameters(Json("{\"reuseTextEncoderKv\":false}")).ReuseTextEncoderKv);
        Assert.True(WebUiChatService.ParseImageParameters(Json("{\"reuseTextEncoderKv\":true}")).ReuseTextEncoderKv);
        var error = Assert.Throws<WebUiRequestRejectedException>(() =>
            WebUiChatService.ParseImageParameters(Json("{\"reuseTextEncoderKv\":\"yes\"}")));
        Assert.Equal(400, error.StatusCode);
    }

    [Fact]
    public void ItIsAnEditOption()
    {
        var error = Assert.Throws<WebUiRequestRejectedException>(() =>
            WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"reuseTextEncoderKv\":true}"), generate: true));
        Assert.Equal(400, error.StatusCode);
        Assert.Contains("/api/image-edit", error.Message, StringComparison.Ordinal);
        Assert.Equal("cat", WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"reuseTextEncoderKv\":false}"), generate: true));
        Assert.Equal("cat", WebUiChatService.ParseImagePrompt(Json("{\"prompt\":\"cat\",\"reuseTextEncoderKv\":true}"), generate: false));
    }

    /// <summary>Both directions of the field: the multipart edit route and /api/models carry what the JSON route reads, and
    /// the API pages document it; the CLI's usage page has no flag for it.</summary>
    [Fact]
    public void TheFieldIsDocumentedWhereItIsAcceptedAndNowhereElse()
    {
        string root = FindRepoRoot();
        string adapter = File.ReadAllText(Path.Combine(root, "TensorSharp.Server", "ProtocolAdapters", "WebUiAdapter.cs"));
        Assert.Contains("\"reuseTextEncoderKv\"", adapter, StringComparison.Ordinal);
        string service = File.ReadAllText(Path.Combine(root, "TensorSharp.Chat", "WebUiChatService.cs"));
        Assert.Contains("reuseTextEncoderKv = imageModel.ReusesTextEncoderKv,", service, StringComparison.Ordinal);
        foreach (string page in new[] { "API_EXAMPLES.md", "API_EXAMPLES_zh-cn.md" })
            Assert.Contains("`reuseTextEncoderKv`", File.ReadAllText(Path.Combine(root, "TensorSharp.Server.Host", page)), StringComparison.Ordinal);
        var usage = new StringWriter();
        CliUsage.PrintUsage(usage);
        Assert.DoesNotContain("text-encoder-kv", usage.ToString(), StringComparison.Ordinal);
    }

    private static string FindRepoRoot()
    {
        var here = new DirectoryInfo(AppContext.BaseDirectory);
        while (here != null && !Directory.Exists(Path.Combine(here.FullName, "TensorSharp.Runtime")))
            here = here.Parent;
        return here?.FullName ?? throw new DirectoryNotFoundException("no repository root above " + AppContext.BaseDirectory);
    }
}
