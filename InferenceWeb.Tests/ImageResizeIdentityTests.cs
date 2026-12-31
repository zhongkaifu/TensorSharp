using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using TensorSharp.Models;
using TensorSharp.Models.Media;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The Qwen image processor resizes to a multiple of the patch factor; a
/// screenshot that is already that size takes a direct composite-and-normalize
/// path. These tests pin it bit-for-bit to the bilinear formula it replaces
/// (every weight is exactly 0 or 1 there), keep the general path covered, and
/// hold any other picture to what the processor of the model's own project makes of it.
/// </summary>
public class ImageResizeIdentityTests
{
    private static byte[] RandomRgba(int width, int height, int seed)
    {
        var rgba = new byte[width * height * 4];
        new Random(seed).NextBytes(rgba);
        // Include fully opaque and fully transparent pixels.
        for (int i = 3; i < rgba.Length; i += 16) rgba[i] = 255;
        for (int i = 7; i < rgba.Length; i += 32) rgba[i] = 0;
        return rgba;
    }

    // The original per-sample formula, kept independent of the code under test.
    private static float[] BilinearReference(byte[] rgba, int srcW, int srcH, int dstW, int dstH)
    {
        static float Channel(byte[] px, int pixelBase, int channel)
        {
            float alpha = px[pixelBase + 3] / 255f;
            float composited = px[pixelBase + channel] * alpha + 255f * (1f - alpha);
            return composited / 255f * 2f - 1f;
        }

        int pixels = dstW * dstH;
        var result = new float[3 * pixels];
        double xRatio = (double)srcW / dstW, yRatio = (double)srcH / dstH;
        for (int dy = 0; dy < dstH; dy++)
        {
            double srcY = (dy + 0.5) * yRatio - 0.5;
            int y0 = Math.Max(0, (int)srcY), y1 = Math.Min(srcH - 1, y0 + 1);
            double fy = srcY - y0;
            for (int dx = 0; dx < dstW; dx++)
            {
                double srcX = (dx + 0.5) * xRatio - 0.5;
                int x0 = Math.Max(0, (int)srcX), x1 = Math.Min(srcW - 1, x0 + 1);
                double fx = srcX - x0;
                for (int c = 0; c < 3; c++)
                {
                    float v00 = Channel(rgba, (y0 * srcW + x0) * 4, c);
                    float v01 = Channel(rgba, (y0 * srcW + x1) * 4, c);
                    float v10 = Channel(rgba, (y1 * srcW + x0) * 4, c);
                    float v11 = Channel(rgba, (y1 * srcW + x1) * 4, c);
                    double v = v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) + v10 * (1 - fx) * fy + v11 * fx * fy;
                    result[c * pixels + dy * dstW + dx] = Math.Clamp((float)v, -1f, 1f);
                }
            }
        }
        return result;
    }

    [Theory]
    [InlineData(64, 32)]
    [InlineData(96, 64)]
    [InlineData(33, 17)]
    public void SameSize_MatchesBilinearReferenceExactly(int width, int height)
    {
        byte[] rgba = RandomRgba(width, height, width * 31 + height);
        float[] expected = BilinearReference(rgba, width, height, width, height);
        float[] actual = ImageProcessorUtils.ResizeRgbaToChannelFirstNormalized(rgba, width, height, width, height);
        Assert.Equal(expected, actual);
    }

    [Theory]
    [InlineData(64, 32, 32, 32)]
    [InlineData(40, 30, 64, 48)]
    public void DifferentSize_StillMatchesBilinearReference(int srcW, int srcH, int dstW, int dstH)
    {
        byte[] rgba = RandomRgba(srcW, srcH, srcW + dstH);
        float[] expected = BilinearReference(rgba, srcW, srcH, dstW, dstH);
        float[] actual = ImageProcessorUtils.ResizeRgbaToChannelFirstNormalized(rgba, srcW, srcH, dstW, dstH);
        Assert.Equal(expected, actual);
    }

    /// <summary>transformers' Qwen2VLImageProcessorFast resizes with torchvision's antialiased bicubic, in 8 bits: the bytes are torchvision
    /// 0.29.2's for this 70x45 picture (<c>F.resize(…, BICUBIC, antialias=True)</c>), smaller and larger.</summary>
    [Theory]
    [InlineData(48, 72, "AE54B824E9519678", "0,7,14,19,26,33,40,47,53,60,66,74,82,88,94,101")]
    [InlineData(24, 40, "E70982C2A1DE7834", "11,30,54,70,89,113,96,100,124,144,159,186,187,174,201,198")]
    public void QwensPicturesAreResizedAsItsOwnProcessorDoes(int height, int width, string hash, string first)
    {
        const int W = 70, H = 45;
        var rgb = new byte[W * H * 3];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int c = 0; c < 3; c++) rgb[(y * W + x) * 3 + c] = (byte)(x * 7 + y * 13 + c * 29 + x * y % 11 * 9);
        string path = Path.Combine(Path.GetTempPath(), $"qwen-resize-{Guid.NewGuid():N}.png");
        try
        {
            File.WriteAllBytes(path, MediaCodecs.Image.EncodePng(rgb, W, H, 3));
            byte[] seen = new Qwen35ImageProcessor(patchSize: 4, mergeSize: 2).ProcessImage(path, height, width).Select(v => (byte)MathF.Round((v + 1f) * 127.5f)).ToArray();
            Assert.Equal(first, string.Join(",", seen.Take(16)));
            Assert.Equal(hash, Convert.ToHexString(SHA256.HashData(seen))[..16]);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
