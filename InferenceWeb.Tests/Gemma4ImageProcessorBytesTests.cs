// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp.Models;
using TensorSharp.Models.Embeddings;
using TensorSharp.Models.Media;

namespace InferenceWeb.Tests;

/// <summary>
/// Proves the in-memory image path added for the EmbeddingGemma 2 data-URI flow is
/// byte-identical to the file path, and that <c>IsDataUri</c> classifies inputs the
/// same way <c>MediaSource</c> does.
/// </summary>
public sealed class Gemma4ImageProcessorBytesTests : IDisposable
{
    // A 2x2 red PNG — same fixture as JevImageInputTests / MediaSourceTests.
    private const string Png =
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGM8ISfHwMDAxAAGAA0EAQijE05aAAAAAElFTkSuQmCC";

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "ts-gemma4-bytes-" + Guid.NewGuid().ToString("N"));

    public Gemma4ImageProcessorBytesTests() => Directory.CreateDirectory(_directory);
    public void Dispose()
    {
        try { Directory.Delete(_directory, recursive: true); } catch { /* best effort */ }
    }

    [Fact]
    public void ProcessImageBytesIsIdenticalToProcessImageFromFile()
    {
        var processor = new Gemma4ImageProcessor(referenceSizing: true);
        byte[] bytes = Convert.FromBase64String(Png);

        string path = Path.Combine(_directory, "test.png");
        File.WriteAllBytes(path, bytes);

        var (filePixels, fileW, fileH) = processor.ProcessImage(path);
        var (bytesPixels, bytesW, bytesH) = processor.ProcessImageBytes(bytes);

        Assert.Equal(fileW, bytesW);
        Assert.Equal(fileH, bytesH);
        Assert.Equal(filePixels, bytesPixels);
    }

    [Fact]
    public void ProcessImageBytesDecodesDataUriPayloadIdentically()
    {
        var processor = new Gemma4ImageProcessor(referenceSizing: true);
        string dataUri = "data:image/png;base64," + Png;

        // The exact call the EmbeddingGemma 2 encoder makes for a data-URI image part.
        var (uriPixels, uriW, uriH) = processor.ProcessImageBytes(MediaSource.DecodeBase64(dataUri));

        byte[] raw = Convert.FromBase64String(Png);
        var (rawPixels, rawW, rawH) = processor.ProcessImageBytes(raw);

        Assert.Equal(rawW, uriW);
        Assert.Equal(rawH, uriH);
        Assert.Equal(rawPixels, uriPixels);
    }

    [Theory]
    [InlineData("data:image/png;base64,iVBORw0KGgo", true)]
    [InlineData("DATA:IMAGE/PNG;BASE64,iVBORw0KGgo", true)]
    [InlineData("data:image/png,iVBORw0KGgo", false)]       // missing ;base64
    [InlineData("data:image/png;base64", false)]            // missing comma
    [InlineData("/var/data/receipt.png", false)]            // file path
    [InlineData("https://example.com/receipt.png", false)]  // URL
    [InlineData("plain base64 without a data uri", false)]  // bare base64
    public void IsDataUriMatchesMediaSourceClassification(string value, bool expected)
        => Assert.Equal(expected, MediaSource.IsBase64DataURI(value));
}
