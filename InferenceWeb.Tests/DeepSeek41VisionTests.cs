// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Security.Cryptography;
using System.Text.Json;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

public sealed class DeepSeek41VisionTests
{
    [Theory]
    [InlineData("wide")]
    [InlineData("tall")]
    [InlineData("alpha_ignored")]
    [InlineData("downsample")]
    [InlineData("non_square")]
    [InlineData("one_pixel")]
    public void Preprocess_MatchesEveryBf16PatchValueFromOfficialPillowOracle(string name)
    {
        string root = FindFixtureDirectory();
        using var manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "manifest.json")));
        var expected = manifest.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == name);
        var (patches, grid) = new DeepSeek41ImageProcessor().ProcessImage(
            Path.Combine(root, expected.GetProperty("image").GetString()!));
        Assert.Equal(expected.GetProperty("resized_width").GetInt32(), grid.Width);
        Assert.Equal(expected.GetProperty("resized_height").GetInt32(), grid.Height);
        Assert.Equal(expected.GetProperty("patch_grid")[0].GetInt32(), grid.PatchRows);
        Assert.Equal(expected.GetProperty("patch_grid")[1].GetInt32(), grid.PatchColumns);
        Assert.Equal(expected.GetProperty("llm_grid")[0].GetInt32(), grid.ImageRows);
        Assert.Equal(expected.GetProperty("llm_grid")[1].GetInt32(), grid.ImageColumns);
        Assert.Equal(expected.GetProperty("token_count").GetInt32(), grid.TokenCount);
        byte[] bytes = new byte[patches.Length * sizeof(float)];
        Buffer.BlockCopy(patches, 0, bytes, 0, bytes.Length);
        if (!BitConverter.IsLittleEndian)
            for (int i = 0; i < bytes.Length; i += 4) Array.Reverse(bytes, i, 4);
        Assert.Equal(expected.GetProperty("patch_bytes").GetInt32(), bytes.Length);
        Assert.Equal(expected.GetProperty("patch_sha256").GetString(), Convert.ToHexStringLower(SHA256.HashData(bytes)));
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 0)]
    [InlineData(-1, 5)]
    public void Plan_RejectsEmptyImage(int width, int height)
        => Assert.Throws<ArgumentOutOfRangeException>(() => new DeepSeek41ImageProcessor().Plan(width, height));

    [Theory]
    [InlineData(1, 100000)]
    [InlineData(100000, 1)]
    [InlineData(4096, 2160)]
    [InlineData(2160, 4096)]
    public void Plan_ExtremeAspectsStayWithinImageBudget(int width, int height)
    {
        var grid = new DeepSeek41ImageProcessor().Plan(width, height);
        Assert.InRange(grid.TokenCount, 4, 1024);
        Assert.Equal(0, grid.Width % 14);
        Assert.Equal(0, grid.Height % 14);
    }

    [Fact]
    public void Render_MultipleImagesAndHistoryUseOnePlaceholderEachWithoutMutatingHistory()
    {
        var history = new List<ChatMessage>
        {
            new() { Role = "user", Content = "Compare these.", ImagePaths = new() { "a.png", "b.png" } },
            new() { Role = "assistant", Content = "Different colors." },
            new() { Role = "user", Content = "And this?", ImagePaths = new() { "c.png" } },
        };
        string rendered = ChatTemplate.RenderDeepSeek41(history);
        string image = ChatTemplate.DeepSeek41ImagePlaceholder;
        Assert.Contains("<｜User｜>" + image + image + "Compare these.", rendered);
        Assert.Contains("<｜User｜>" + image + "And this?", rendered);
        Assert.Equal(3, rendered.Split(image).Length - 1);
        Assert.Equal("Compare these.", history[0].Content);
        Assert.Equal(rendered, ChatTemplate.RenderDeepSeek41(history));
    }

    [Fact]
    public void Render_VideoFramesUseOrderedImageSpans()
    {
        var history = new List<ChatMessage> { new() { Role = "user", Content = "Frames at 0s and 1s. Describe the change.",
            IsVideo = true, ImagePaths = new() { "frame0.png", "frame1.png" } } };
        string rendered = ChatTemplate.RenderDeepSeek41(history);
        Assert.Contains(string.Concat(Enumerable.Repeat(ChatTemplate.DeepSeek41ImagePlaceholder, 2)), rendered);
        Assert.DoesNotContain("<video>", rendered);
    }

    [Fact]
    public void VisionInterface_IsSpecificToV41AndCompanionDiscoveryIsExact()
    {
        Assert.True(typeof(IVisionCapableModel).IsAssignableFrom(typeof(DeepSeek41RuntimeModel)));
        Assert.False(typeof(IVisionCapableModel).IsAssignableFrom(typeof(DeepSeek4RuntimeModel)));
        Assert.Equal(new[] { "deepseek41.vision.gguf" }, DeepSeek41Architecture.Descriptor.ProjectorFileHints);
    }

    private static string FindFixtureDirectory()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null)
        {
            string candidate = Path.Combine(dir.FullName, "InferenceWeb.Tests", "Fixtures", "DeepSeek41Vision");
            if (Directory.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException("Cannot locate committed DeepSeek41Vision fixtures.");
    }
}
