// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text.Json;
using TensorSharp.Models.Media;
using TensorSharp.Runtime;
using TensorSharp.Server.Jev;

namespace InferenceWeb.Tests;

/// <summary>
/// Proves the <c>MediaSource</c> base64→byte[] path is byte-identical to the legacy
/// <c>Convert.FromBase64String</c> path, that <c>MediaContentId</c> is stable across both,
/// and that <c>GetBase64ContentLength</c> matches the actual decoded length without decoding.
/// </summary>
public sealed class MediaSourceTests
{
    // A 2x2 red PNG — same fixture as JevImageInputTests.
    private const string Png =
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGM8ISfHwMDAxAAGAA0EAQijE05aAAAAAElFTkSuQmCC";

    // ------------------------------------------------------------------
    //  Legacy decode: the logic that lived in JevImageInput.Decode
    //  before the MediaSource consolidation.
    // ------------------------------------------------------------------
    private static byte[] OldDecode(string text)
    {
        text = (text ?? string.Empty).Trim();
        int commaIndex = text.IndexOf(',');
        string base64 = commaIndex >= 0 ? text[(commaIndex + 1)..] : text;
        return Convert.FromBase64String(base64);
    }

    // ==================================================================
    //  Byte-identity: old Convert.FromBase64String vs MediaSource
    // ==================================================================

    [Theory]
    [InlineData(Png)]
    [InlineData("data:image/png;base64," + Png)]
    [InlineData("DATA:IMAGE/PNG;BASE64," + Png)]
    public void MediaSourceDecodesByteIdenticalToLegacyConvertFromBase64String(string input)
    {
        byte[] oldBytes = OldDecode(input);

        // Path 1: static helper (the core decode)
        byte[] newBytes = MediaSource.DecodeBase64(input);
        Assert.Equal(oldBytes, newBytes);

        // Path 2: full MediaSource instance (what JevImageInput.Decode now uses)
        var source = new MediaSource(input);
        Assert.Equal(MediaPathType.Base64, source.PathType);
        Assert.Equal(oldBytes, source.GetContent());
    }

    [Fact]
    public void MediaSourceDecodesByteIdenticalForJpegPayload()
    {
        byte[] jpegBytes = [0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3, 4, 5, 6, 7, 8];
        string base64 = Convert.ToBase64String(jpegBytes);
        string dataUrl = "data:image/jpeg;base64," + base64;

        Assert.Equal(jpegBytes, OldDecode(dataUrl));
        Assert.Equal(jpegBytes, MediaSource.DecodeBase64(dataUrl));
        Assert.Equal(jpegBytes, new MediaSource(dataUrl).GetContent());
    }

    [Fact]
    public void MediaSourceDecodesByteIdenticalForGifPayload()
    {
        byte[] gifBytes = "GIF89a"u8.ToArray();
        string base64 = Convert.ToBase64String(gifBytes);

        Assert.Equal(gifBytes, OldDecode(base64));
        Assert.Equal(gifBytes, MediaSource.DecodeBase64("data:image/gif;base64," + base64));
    }

    [Fact]
    public void MediaSourceDecodesByteIdenticalForSingleBytePayload()
    {
        // 1 byte → 2 base64 chars + 2 padding '='
        byte[] one = [0x42];
        string base64 = Convert.ToBase64String(one); // "Qg=="
        Assert.Equal("Qg==", base64);

        Assert.Equal(one, OldDecode(base64));
        Assert.Equal(one, MediaSource.DecodeBase64("data:application/octet-stream;base64," + base64));
    }

    [Fact]
    public void MediaSourceDecodesByteIdenticalForTwoBytePayload()
    {
        // 2 bytes → 3 base64 chars + 1 padding '='
        byte[] two = [0x42, 0x43];
        string base64 = Convert.ToBase64String(two); // "QkM="
        Assert.Equal("QkM=", base64);

        Assert.Equal(two, OldDecode(base64));
        Assert.Equal(two, MediaSource.DecodeBase64("data:application/octet-stream;base64," + base64));
    }

    [Fact]
    public void MediaSourceDecodesByteIdenticalForLargePayload()
    {
        // 10000 bytes — exercises the buffer-sizing path in ConvertContentFromBase64
        byte[] large = new byte[10_000];
        for (int i = 0; i < large.Length; i++) large[i] = (byte)(i & 0xFF);
        string base64 = Convert.ToBase64String(large);

        Assert.Equal(large, OldDecode(base64));
        Assert.Equal(large, MediaSource.DecodeBase64("data:application/octet-stream;base64," + base64));
    }

    // ==================================================================
    //  Trim: whitespace-padded base64 decodes identically
    // ==================================================================

    [Fact]
    public void TrimmedBase64DecodesByteIdentical()
    {
        byte[] expected = Convert.FromBase64String(Png);
        string padded = "  \t" + Png + " \n";

        // Old path trims explicitly
        Assert.Equal(expected, OldDecode(padded));

        // New path trims inside ConvertContentFromBase64
        Assert.Equal(expected, MediaSource.DecodeBase64("data:image/png;base64," + padded));
    }

    [Fact]
    public void TrimmedDataUrlDecodesByteIdentical()
    {
        byte[] expected = Convert.FromBase64String(Png);
        string padded = "  data:image/png;base64," + Png + "  ";

        Assert.Equal(expected, OldDecode(padded));
        Assert.Equal(expected, new MediaSource(padded).GetContent());
    }

    // ==================================================================
    //  MediaContentId identity: old decode vs MediaSource
    // ==================================================================

    [Theory]
    [InlineData(Png)]
    [InlineData("data:image/png;base64," + Png)]
    public void MediaContentIdIsIdenticalAcrossDecodePaths(string input)
    {
        byte[] oldBytes = OldDecode(input);
        string oldId = MediaContentId.OfBytes(oldBytes);

        var source = new MediaSource(input);
        string newId = source.GetMediaContentId();

        Assert.Equal(oldId, newId);
        // Also verify it's a valid lowercase hex SHA-256 (64 chars)
        Assert.Equal(64, newId.Length);
        Assert.Equal(newId.ToLowerInvariant(), newId);
    }

    [Fact]
    public void MediaContentIdMatchesDirectSha256OfDecodedBytes()
    {
        byte[] bytes = Convert.FromBase64String(Png);
        string expected = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes)).ToLowerInvariant();

        var source = new MediaSource("data:image/png;base64," + Png);
        Assert.Equal(expected, source.GetMediaContentId());
    }

    [Fact]
    public void MediaContentIdIsStableAcrossRepeatedCalls()
    {
        var source = new MediaSource("data:image/png;base64," + Png);
        string first = source.GetMediaContentId();
        string second = source.GetMediaContentId();
        Assert.Equal(first, second);
    }

    // ==================================================================
    //  GetBase64ContentLength: no-decode length matches actual decoded length
    // ==================================================================

    [Theory]
    [InlineData(Png)]
    [InlineData("data:image/png;base64," + Png)]
    public void GetBase64ContentLengthMatchesActualDecodedLength(string input)
    {
        byte[] decoded = OldDecode(input);
        long expected = decoded.Length;

        long actual = MediaSource.GetBase64ContentLength(input);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void GetBase64ContentLengthForNoPadding()
    {
        // 3 bytes → 4 base64 chars, no padding
        byte[] three = [0x01, 0x02, 0x03];
        string base64 = Convert.ToBase64String(three); // "AQID"
        Assert.Equal(4, base64.Length);
        Assert.Equal(0, base64.Count(c => c == '='));

        string dataUrl = "data:application/octet-stream;base64," + base64;
        Assert.Equal(3, MediaSource.GetBase64ContentLength(dataUrl));
    }

    [Fact]
    public void GetBase64ContentLengthForOnePadding()
    {
        // 2 bytes → 3 base64 chars + 1 '='
        byte[] two = [0x01, 0x02];
        string base64 = Convert.ToBase64String(two); // "AQI="
        Assert.Equal(1, base64.Count(c => c == '='));

        string dataUrl = "data:application/octet-stream;base64," + base64;
        Assert.Equal(2, MediaSource.GetBase64ContentLength(dataUrl));
    }

    [Fact]
    public void GetBase64ContentLengthForTwoPadding()
    {
        // 1 byte → 2 base64 chars + 2 '='
        byte[] one = [0x01];
        string base64 = Convert.ToBase64String(one); // "AQ=="
        Assert.Equal(2, base64.Count(c => c == '='));

        string dataUrl = "data:application/octet-stream;base64," + base64;
        Assert.Equal(1, MediaSource.GetBase64ContentLength(dataUrl));
    }

    [Fact]
    public void GetBase64ContentLengthForLargePayload()
    {
        byte[] large = new byte[10_000];
        for (int i = 0; i < large.Length; i++) large[i] = (byte)(i & 0xFF);
        string base64 = Convert.ToBase64String(large);
        string dataUrl = "data:application/octet-stream;base64," + base64;

        Assert.Equal(10_000, MediaSource.GetBase64ContentLength(dataUrl));
    }

    [Fact]
    public void GetContentLengthUsesBase64LengthWithoutDecoding()
    {
        var source = new MediaSource("data:image/png;base64," + Png);
        // GetContentLength should return the same value as the decoded length
        // without having called GetContent() first
        long length = source.GetContentLength();
        Assert.Equal(Convert.FromBase64String(Png).Length, length);
    }

    // ==================================================================
    //  JevImageInput.Decode end-to-end: full request path produces
    //  byte-identical bytes to the legacy decode
    // ==================================================================

    [Theory]
    [InlineData(Png)]
    [InlineData("data:image/png;base64," + Png)]
    [InlineData("DATA:IMAGE/PNG;BASE64," + Png)]
    public void JevImageInputDecodeProducesByteIdenticalBytes(string entry)
    {
        byte[] expected = OldDecode(entry);

        using var document = JsonDocument.Parse(
            "{\"state\":\"test\",\"images\":[\"" + entry + "\"]," +
            "\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"x\"}}}");
        var request = JevRequest.Parse(document.RootElement);

        var image = Assert.Single(request.Images);
        Assert.Equal(expected, image.Bytes);
        Assert.Equal(MediaFormat.Png, image.Format);
    }

    [Fact]
    public void JevImageInputDecodeContentIdMatchesLegacy()
    {
        byte[] expected = Convert.FromBase64String(Png);
        string expectedId = MediaContentId.OfBytes(expected);

        using var document = JsonDocument.Parse(
            "{\"state\":\"test\",\"images\":[\"" + Png + "\"]," +
            "\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"x\"}}}");
        var request = JevRequest.Parse(document.RootElement);
        var image = Assert.Single(request.Images);

        // The JevImage bytes must hash to the same content ID
        Assert.Equal(expectedId, MediaContentId.OfBytes(image.Bytes));
    }
}
