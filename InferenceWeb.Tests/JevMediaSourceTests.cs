// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using TensorSharp.Models.Media;
using TensorSharp.Runtime;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Jev;
using TensorSharp.Server.RequestParsers;

namespace InferenceWeb.Tests;

/// <summary>
/// Tests the Jev image path now that <c>JevImageInput.Decode</c> routes through
/// <c>MediaSource</c>. Proves byte-identity between the legacy decode and the
/// MediaSource decode, content-addressed path identity, and format-sniffing parity.
/// </summary>
public sealed class JevMediaSourceTests : IDisposable
{
    // A 2x2 red PNG — same fixture as JevImageInputTests / MediaSourceTests.
    private const string Png =
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGM8ISfHwMDAxAAGAA0EAQijE05aAAAAAElFTkSuQmCC";

    // A minimal 1x1 JPEG (SOI + APP0 + EOI).
    private static readonly byte[] Jpeg = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xD9];

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "ts-jev-ms-" + Guid.NewGuid().ToString("N"));

    public JevMediaSourceTests() => Directory.CreateDirectory(_directory);
    public void Dispose()
    {
        try { Directory.Delete(_directory, recursive: true); } catch { /* best effort */ }
    }

    private static JevImage DecodeFromJson(string entry)
    {
        using var doc = JsonDocument.Parse("[\"" + entry + "\"]");
        return JevImageInput.Decode(doc.RootElement[0], 0);
    }

    // ── Byte-identity: JevImageInput.Decode vs MediaSource ──────────────────────

    [Theory]
    [InlineData(Png)]
    [InlineData("data:image/png;base64," + Png)]
    [InlineData("DATA:IMAGE/PNG;BASE64," + Png)]
    public void DecodeProducesByteIdenticalBytesToMediaSource(string entry)
    {
        var image = DecodeFromJson(entry);
        byte[] viaMediaSource = MediaSource.DecodeBase64(
            entry.StartsWith("data:", StringComparison.OrdinalIgnoreCase) ? entry : "data:image/png;base64," + entry);

        Assert.Equal(viaMediaSource, image.Bytes);
    }

    [Fact]
    public void DecodeProducesByteIdenticalBytesToLegacyConvert()
    {
        var image = DecodeFromJson(Png);
        Assert.Equal(Convert.FromBase64String(Png), image.Bytes);
    }

    [Fact]
    public void DecodeOfDataUriProducesByteIdenticalBytesToLegacyConvert()
    {
        var image = DecodeFromJson("data:image/png;base64," + Png);
        Assert.Equal(Convert.FromBase64String(Png), image.Bytes);
    }

    // ── Format sniffing parity ──────────────────────────────────────────────────

    [Fact]
    public void DecodeFormatMatchesMediaSourceFormat()
    {
        var image = DecodeFromJson(Png);
        var source = new MediaSource("data:image/png;base64," + Png);

        Assert.Equal(source.GetMediaFormat(), image.Format);
        Assert.Equal(MediaFormat.Png, image.Format);
    }

    [Fact]
    public void DecodeFormatMatchesForJpeg()
    {
        string b64 = Convert.ToBase64String(Jpeg);
        var image = DecodeFromJson("data:image/jpeg;base64," + b64);
        var source = new MediaSource("data:image/jpeg;base64," + b64);

        Assert.Equal(source.GetMediaFormat(), image.Format);
        Assert.Equal(MediaFormat.Jpeg, image.Format);
    }

    // ── MediaContentId identity ─────────────────────────────────────────────────

    [Fact]
    public void DecodeContentIdMatchesMediaSourceContentId()
    {
        var image = DecodeFromJson(Png);
        var source = new MediaSource("data:image/png;base64," + Png);

        Assert.Equal(source.GetMediaContentId(), MediaContentId.OfBytes(image.Bytes));
    }

    [Fact]
    public void DecodeContentIdMatchesDirectSha256()
    {
        var image = DecodeFromJson(Png);
        string expected = Convert.ToHexString(SHA256.HashData(image.Bytes)).ToLowerInvariant();

        Assert.Equal(expected, MediaContentId.OfBytes(image.Bytes));
    }

    // ── Materialize: JevImage[] vs MediaSource[] ────────────────────────────────

    [Fact]
    public void MaterializeJevImagesAndMediaSourcesProduceIdenticalPaths()
    {
        var storage = new UploadStoragePolicy(_directory);
        byte[] pngBytes = Convert.FromBase64String(Png);

        // Legacy path: JevImage[]
        string[] legacyPaths = JevImageInput.Materialize(
            [new JevImage(pngBytes, MediaFormat.Png)], storage);

        // New path: MediaSource[]
        var source = new MediaSource("data:image/png;base64," + Png);
        string[] newPaths = JevImageInput.Materialize(
            [source], storage);

        Assert.Equal(legacyPaths, newPaths);
        Assert.EndsWith(".png", newPaths[0]);
        Assert.Equal(pngBytes, File.ReadAllBytes(newPaths[0]));
    }

    [Fact]
    public void MaterializeMediaSourcesIsContentAddressed()
    {
        var storage = new UploadStoragePolicy(_directory);
        byte[] pngBytes = Convert.FromBase64String(Png);
        byte[] otherBytes = (byte[])pngBytes.Clone();
        otherBytes[^1] ^= 0xFF;

        var source1 = new MediaSource("data:image/png;base64," + Png);
        var source2 = new MediaSource("data:image/png;base64," + Convert.ToBase64String(otherBytes));
        var source3 = new MediaSource("data:image/png;base64," + Png); // same as source1

        string[] paths = JevImageInput.Materialize([source1, source2, source3], storage);

        Assert.Equal(paths[0], paths[2]);
        Assert.NotEqual(paths[0], paths[1]);
        Assert.Equal(2, Directory.GetFiles(_directory).Length);
    }

    [Fact]
    public void MaterializeMediaSourceWritesCorrectBytes()
    {
        var storage = new UploadStoragePolicy(_directory);
        byte[] pngBytes = Convert.FromBase64String(Png);

        var source = new MediaSource("data:image/png;base64," + Png);
        string[] paths = JevImageInput.Materialize([source], storage);

        Assert.Equal(pngBytes, File.ReadAllBytes(paths[0]));
    }

    // ── WriteContentAddressed: byte[] vs MediaSource overloads ─────────────────

    [Fact]
    public void WriteContentAddressedByteAndMediaSourceOverloadsProduceSamePath()
    {
        var storage = new UploadStoragePolicy(_directory);
        byte[] pngBytes = Convert.FromBase64String(Png);

        string bytePath = ChatMessageParser.WriteContentAddressed(pngBytes, ".png", storage);
        var source = new MediaSource("data:image/png;base64," + Png);
        string sourcePath = ChatMessageParser.WriteContentAddressed(source, ".png", storage);

        Assert.Equal(bytePath, sourcePath);
    }

    // ── GetContentLength without decoding ───────────────────────────────────────

    [Fact]
    public void GetContentLengthMatchesDecodedLengthWithoutDecoding()
    {
        byte[] pngBytes = Convert.FromBase64String(Png);
        var source = new MediaSource("data:image/png;base64," + Png);

        // GetContentLength must return the correct value before GetContent is called.
        long length = source.GetContentLength();
        Assert.Equal(pngBytes.Length, length);

        // And it must still match after decoding.
        Assert.Equal(pngBytes.Length, source.GetContent().Length);
    }

    [Fact]
    public void GetBase64ContentLengthForBareBase64ReturnsActualLength()
    {
        // Bare base64 has no comma, so GetBase64ContentLength trims the whole input and returns the actual length.
        long expectedLength = (Png.Length * 3) / 4; // No padding in the test PNG
        Assert.Equal(expectedLength, MediaSource.GetBase64ContentLength(Png));
    }

    // ── IsDataUri classification on Jev inputs ──────────────────────────────────

    [Theory]
    [InlineData(Png, false)]                                    // bare base64
    [InlineData("data:image/png;base64," + Png, true)]           // data URI
    [InlineData("DATA:IMAGE/PNG;BASE64," + Png, true)]           // uppercase
    [InlineData("data:image/png," + Png, false)]                 // missing ;base64
    [InlineData("https://example.com/img.png", false)]           // URL
    [InlineData("/var/data/img.png", false)]                     // file path
    public void IsDataUriClassifiesJevInputsCorrectly(string input, bool expected)
        => Assert.Equal(expected, MediaSource.IsBase64DataURI(input));

    // ── Trim behavior through the Jev path ──────────────────────────────────────

    [Fact]
    public void DecodeTrimsWhitespaceAroundBase64()
    {
        var image = DecodeFromJson("  " + Png + "  ");
        Assert.Equal(Convert.FromBase64String(Png), image.Bytes);
    }

    [Fact]
    public void DecodeTrimsWhitespaceAroundDataUri()
    {
        var image = DecodeFromJson("  data:image/png;base64," + Png + "  ");
        Assert.Equal(Convert.FromBase64String(Png), image.Bytes);
    }

    // ── Error messages preserved through MediaSource ────────────────────────────

    [Theory]
    [InlineData("", "must not be empty")]
    [InlineData("file:///etc/passwd", "file paths")]
    [InlineData("/var/data/receipt.png", "file paths")]
    [InlineData("https://example.com/receipt.png", "URLs are not read")]
    [InlineData("data:image/png,notbase64", "malformed data: URL")]
    [InlineData("data:image/png;base64", "malformed data: URL")]
    [InlineData("!!!not base64!!!", "valid base64")]
    public void DecodePreservesOriginalErrorMessages(string entry, string expectedSubstring)
    {
        var ex = Assert.Throws<JevValidationException>(() => DecodeFromJson(entry));
        Assert.Contains(expectedSubstring, ex.Message);
    }
}
