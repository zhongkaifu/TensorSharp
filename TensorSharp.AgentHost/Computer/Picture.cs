// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Buffers.Binary;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>A picture of the screen: three bytes a pixel (red, green, blue), rows from the top without gaps.</summary>
    internal sealed record Picture(int Width, int Height, byte[] Rgb)
    {
        /// <summary>This picture scaled down until it has at most this many pixels and no side longer than that; itself when it already does.</summary>
        public Picture Fit(int maxPixels, int maxSide)
        {
            double scale = Math.Min(Math.Sqrt((double)maxPixels / ((long)Width * Height)), (double)maxSide / Math.Max(Width, Height));
            if (scale >= 1)
                return this;
            int width = Math.Max(1, (int)(Width * scale)), height = Math.Max(1, (int)(Height * scale));
            var scaled = new byte[width * height * 3];
            // Each pixel is the mean of the ones it covers, so small text stays as readable as it can.
            for (int y = 0; y < height; y++)
            {
                int top = (int)((long)y * Height / height), bottom = Math.Max(top + 1, (int)((long)(y + 1) * Height / height));
                for (int x = 0; x < width; x++)
                {
                    int left = (int)((long)x * Width / width), right = Math.Max(left + 1, (int)((long)(x + 1) * Width / width));
                    int r = 0, g = 0, b = 0, n = (bottom - top) * (right - left);
                    for (int row = top; row < bottom; row++)
                        for (int at = (row * Width + left) * 3, end = (row * Width + right) * 3; at < end; at += 3)
                        {
                            r += Rgb[at];
                            g += Rgb[at + 1];
                            b += Rgb[at + 2];
                        }
                    int to = (y * width + x) * 3;
                    scaled[to] = (byte)((r + n / 2) / n);
                    scaled[to + 1] = (byte)((g + n / 2) / n);
                    scaled[to + 2] = (byte)((b + n / 2) / n);
                }
            }
            return new Picture(width, height, scaled);
        }

        /// <summary>Make a part of it black.</summary>
        /// <param name="part">In the coordinates of <paramref name="area"/>, the rectangle the picture shows.</param>
        public void Cover(ScreenRect part, ScreenRect area)
        {
            part = part.Intersect(area);
            if (part.IsEmpty)
                return;
            // Outwards: a pixel of the picture may show some of the part and some of what is beside it.
            int left = (int)((long)(part.X - area.X) * Width / area.Width), right = (int)Math.Min(Width, ((long)(part.Right - area.X) * Width + area.Width - 1) / area.Width);
            int top = (int)((long)(part.Y - area.Y) * Height / area.Height), bottom = (int)Math.Min(Height, ((long)(part.Bottom - area.Y) * Height + area.Height - 1) / area.Height);
            for (int y = top; y < bottom; y++)
                Array.Clear(Rgb, (y * Width + left) * 3, (right - left) * 3);
        }

        public byte[] ToPng()
        {
            using var png = new MemoryStream();
            png.Write([0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A]);
            var header = new byte[13];
            BinaryPrimitives.WriteInt32BigEndian(header, Width);
            BinaryPrimitives.WriteInt32BigEndian(header.AsSpan(4), Height);
            header[8] = 8;  // bits per sample
            header[9] = 2;  // RGB
            Chunk(png, "IHDR", header);
            using (var data = new MemoryStream())
            {
                using (var zlib = new ZLibStream(data, CompressionLevel.Fastest, leaveOpen: true))
                    for (int y = 0; y < Height; y++)
                    {
                        zlib.WriteByte(0);  // no filter: a screen is flat areas and sharp edges
                        zlib.Write(Rgb, y * Width * 3, Width * 3);
                    }
                Chunk(png, "IDAT", data.ToArray());
            }
            Chunk(png, "IEND", []);
            return png.ToArray();
        }

        private static void Chunk(Stream png, string type, byte[] data)
        {
            Span<byte> number = stackalloc byte[4];
            BinaryPrimitives.WriteInt32BigEndian(number, data.Length);
            png.Write(number);
            byte[] name = Encoding.ASCII.GetBytes(type);
            png.Write(name);
            png.Write(data);
            BinaryPrimitives.WriteUInt32BigEndian(number, ~Crc(Crc(uint.MaxValue, name), data));
            png.Write(number);
        }

        private static readonly uint[] CrcTable = Enumerable.Range(0, 256).Select(i =>
        {
            uint value = (uint)i;
            for (int bit = 0; bit < 8; bit++)
                value = (value & 1) != 0 ? 0xEDB88320 ^ (value >> 1) : value >> 1;
            return value;
        }).ToArray();

        private static uint Crc(uint crc, byte[] bytes)
        {
            foreach (byte b in bytes)
                crc = CrcTable[(crc ^ b) & 0xFF] ^ (crc >> 8);
            return crc;
        }
    }
}
