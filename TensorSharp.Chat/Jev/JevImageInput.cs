// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Text.Json;
using TensorSharp.Models.Media;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.RequestParsers;
using static System.Net.Mime.MediaTypeNames;

namespace TensorSharp.Server.Jev;

/// <summary>
/// Decodes the inline images of a <c>/v1/systemone</c> request and materializes them for the
/// vision tower.
///
/// <para>Pixels must arrive IN the request body, as a <c>data:</c> URL or bare base64. A remote
/// URL is never fetched and a filesystem path is never read: an endpoint that took either would
/// let any client of the inference server read the host's files or reach its network, and the
/// chat endpoints refuse both for the same reason.</para>
///
/// <para>Decoded bytes are written content-addressed into the same upload storage the chat
/// endpoints use, so the operator's quota and TTL apply, resending the same picture stores one
/// file, and the vision-embedding cache (keyed by content) encodes it once.</para>
/// </summary>
internal static class JevImageInput
{
    /// <summary>Largest decoded image accepted. The request-body cap bounds the base64 form
    /// already; this bounds what one entry may expand to.</summary>
    internal const int MaxImageBytes = 16 * 1024 * 1024;

    /// <summary>Decode one <c>images</c> entry. Format is sniffed from the leading bytes, never
    /// taken from the declared media type, because clients routinely mislabel (a phone's
    /// ".jpg" is often HEIC).</summary>
    internal static JevImage Decode(JsonElement value, int index)
    {
        if (value.ValueKind != JsonValueKind.String)
            throw Error(index, "must be a base64 string or a data: URL");

        string text = (value.GetString() ?? string.Empty).Trim();
        if (text.Length == 0) throw Error(index, "must not be empty");

        // file:// URLs are classified as URL by MediaSource, but the original contract
        // names them as file paths so the client knows the distinction.
        if (text.StartsWith("file://", StringComparison.OrdinalIgnoreCase))
            throw Error(index, "file paths are not read; send the image as base64 or a data: URL");

        MediaSource mediaSource;
        try
        {
            mediaSource = new MediaSource(text);
        }
        catch (FormatException)
        {
            // Empty or unrecognised input: map back to the original contract messages.
            if (text.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
                throw Error(index, "malformed data: URL");
            throw Error(index, "is not valid base64");
        }

        switch (mediaSource.PathType)
        {
            case MediaPathType.Base64:
                break;
            case MediaPathType.URL:
                throw Error(index, "URLs are not read; send the image as base64 or a data: URL");
            case MediaPathType.File:
                throw Error(index, "file paths are not read; send the image as base64 or a data: URL");
            default:
                throw Error(index, "malformed data: URL");
        }

        byte[] bytes;
        try
        {
            bytes = mediaSource.GetContent();
        }
        catch (FormatException)
        {
            throw Error(index, "is not valid base64");
        }

        if (bytes.Length == 0) throw Error(index, "decodes to an empty image");
        if (bytes.Length > MaxImageBytes)
            throw Error(index, $"decodes to {bytes.Length} bytes; the limit is {MaxImageBytes}");

        if (!IsValidImageFormat(mediaSource.GetMediaFormat()))
            throw Error(index, "is not a recognized image; PNG, JPEG, GIF, BMP, WebP, TIFF and HEIC are accepted");

        return new JevImage(bytes, mediaSource.GetMediaFormat());
    }

    /// <summary>Write each decoded image into <paramref name="storage"/> and return the paths in
    /// request order, which is the order their soft tokens occupy in the prompt.</summary>
    internal static string[] Materialize(IReadOnlyList<JevImage> images, UploadStoragePolicy storage)
    {
        ArgumentNullException.ThrowIfNull(storage);
        if (images.Count == 0) return Array.Empty<string>();
        var paths = new string[images.Count];
        for (int i = 0; i < images.Count; i++)
            paths[i] = ChatMessageParser.WriteContentAddressed(images[i].Bytes, "." + images[i].Format.ToExtension(), storage);
        return paths;
    }

    internal static string[] Materialize(IReadOnlyList<MediaSource> sources, UploadStoragePolicy storage)
    {
        ArgumentNullException.ThrowIfNull(storage);
        if (sources.Count == 0) return Array.Empty<string>();
        var paths = new string[sources.Count];
        for (int i = 0; i < sources.Count; i++)
            paths[i] = ChatMessageParser.WriteContentAddressed(sources[i], "." + sources[i].GetMediaFormat().ToExtension(), storage);
        return paths;
    }

    internal static bool IsValidImageFormat(MediaFormat format) => format switch
    {
        MediaFormat.Png or
        MediaFormat.Jpeg or
        MediaFormat.Heic or
        MediaFormat.Gif or
        MediaFormat.WebP or
        MediaFormat.Tiff or
        MediaFormat.Bmp 
            => true,

        _ => false
    };
    

    /// <summary>ISOBMFF container ("ftyp" box) whose major or compatible brand is a HEIF one,
    /// the same test <c>ImageFormatSniffer.IsHeic</c> applies before handing the bytes to the
    /// platform image provider.</summary>
    private static bool IsHeif(ReadOnlySpan<byte> d)
    {
        if (d.Length < 12 || d[4] != (byte)'f' || d[5] != (byte)'t' || d[6] != (byte)'y' || d[7] != (byte)'p')
            return false;
        int boxSize = (d[0] << 24) | (d[1] << 16) | (d[2] << 8) | d[3];
        if (boxSize <= 0 || boxSize > d.Length) boxSize = d.Length;
        if (IsHeifBrand(d, 8)) return true;
        for (int offset = 16; offset + 4 <= boxSize; offset += 4)
            if (IsHeifBrand(d, offset)) return true;
        return false;
    }

    private static bool IsHeifBrand(ReadOnlySpan<byte> d, int offset)
    {
        if (offset < 0 || offset + 4 > d.Length) return false;
        return System.Text.Encoding.ASCII.GetString(d.Slice(offset, 4)) switch
        {
            "heic" or "heix" or "heim" or "heis" or
            "hevc" or "hevx" or "hevm" or "hevs" or
            "mif1" or "msf1" or "heif" => true,
            _ => false,
        };
    }

    private static bool LooksLikePath(string text)
        => text.Length <= 4096 && text.IndexOfAny([' ', '\t', '\n']) < 0 &&
           (text.Contains('/', StringComparison.Ordinal) || text.Contains('\\', StringComparison.Ordinal)) &&
           text.Contains('.', StringComparison.Ordinal);

    private static JevValidationException Error(int index, string message)
        => new($"images[{index}]: {message}");
}
