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
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost;
using TensorSharp.Models.Media;

namespace TensorSharp.Server
{
    /// <summary>
    /// The pictures that tools return to a model that sees (<see cref="TensorSharp.AgentHost.Skills.SkillToolContext.KeepPicture"/>):
    /// files for its image encoder, in a folder that no command of a chat can open and that goes with the host, and how many of
    /// them a prompt shows.
    /// </summary>
    internal sealed class ToolPictures : IDisposable
    {
        /// <summary>A larger picture is scaled down to this many pixels: some 1,300 tokens in most families, and a screen's text
        /// is still legible.</summary>
        internal const int MostPixels = 1280 * 1024;

        // One picture for so much of the window: together they take about a quarter of it.
        private const int WindowTokensPerPicture = 5000, MostShown = 16;

        // What the families' image processors take, and what is worth decoding.
        private const int LeastSide = 32, MostAspect = 50;
        private const long MostPixelsRead = 64L << 20;

        private const string AllFolders = "tool-pictures", FolderPrefix = "tensorsharp-tool-pictures-";

        private readonly ILogger _logger;
        private readonly long _mostBytes;
        // The files by the time they were last returned, the oldest first.
        private readonly OrderedDictionary<string, long> _files = new(StringComparer.Ordinal);
        private long _bytes;
        private string? _folder;
        private (string? Template, string? Architecture, bool Shown) _asked;

        /// <param name="mostBytes">What the folder may hold. The oldest files go first; a prompt then says that they are gone.</param>
        public ToolPictures(ILogger logger, long mostBytes = 256L << 20)
        {
            _logger = logger ?? throw new ArgumentNullException(nameof(logger));
            _mostBytes = mostBytes;
            PrivateStorage.Sweep(AllFolders);
        }

        /// <summary>
        /// The file that shows <paramref name="picture"/> in the result of the tool that returned it, or null when
        /// <paramref name="model"/> cannot see it there: it has no image encoder loaded, its prompt has no place for a picture in a
        /// tool's result, its window is too small for one, or the file is not a picture that an encoder takes.
        /// </summary>
        public string? Keep(byte[] picture, ModelBase? model, int contextTokens)
        {
            if (model == null || MostIn(contextTokens) == 0 || !model.HasVisionEncoder()
                || !ShowsPictures(model.Config.ChatTemplate, model.Config.Architecture))
                return null;
            try
            {
                return Store(Fitted(picture));
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                _logger.LogWarning(LogEventIds.RequestContentDropped,
                    "A picture of {Bytes} bytes that a tool returned is not shown to the model: {Reason}", picture.Length, error.Message);
                return null;
            }
        }

        /// <summary>How many pictures of tools a prompt shows in a window of <paramref name="contextTokens"/>.</summary>
        internal static int MostIn(int contextTokens) => Math.Clamp(contextTokens / WindowTokensPerPicture, 0, MostShown);

        /// <summary>
        /// The history with at most <paramref name="most"/> pictures of tools in it: an older one, or one whose file is gone,
        /// becomes a note in its message. The older ones go several at a time, because the model has to read the prompt again from
        /// the first message that changed. Pictures that a client sent in a tool's result are the request's own and stay.
        /// </summary>
        internal static List<ChatMessage> Hold(List<ChatMessage> history, int most)
        {
            List<int>? pictured = null;
            for (int i = 0; i < (history?.Count ?? 0); i++)
                if (history![i] is { Role: "tool", ImagePaths: [var path] } && IsOwn(path))
                    (pictured ??= []).Add(i);
            if (pictured == null)
                return history!;

            int atOnce = Math.Max(1, (most + 1) / 2), excess = Math.Max(0, pictured.Count - most);
            int noted = Math.Min(pictured.Count, (excess + atOnce - 1) / atOnce * atOnce);
            List<ChatMessage>? held = null;
            for (int k = 0; k < pictured.Count; k++)
            {
                ChatMessage message = history![pictured[k]];
                if (k < noted || !File.Exists(message.ImagePaths![0]))
                    (held ??= [.. history])[pictured[k]] = ChatHistoryPreparer.WithMediaReplacedByNote(message, images: 1, audio: 0);
            }
            return held ?? history!;
        }

        private static bool IsOwn(string path) =>
            Path.GetFileName(Path.GetDirectoryName(path))?.StartsWith(FolderPrefix, StringComparison.Ordinal) == true;

        private bool ShowsPictures(string? template, string? architecture)
        {
            lock (_files)
            {
                if (!ReferenceEquals(_asked.Template, template) || _asked.Architecture != architecture)
                    _asked = (template, architecture, ChatTemplate.ShowsToolResultPictures(template, architecture));
                return _asked.Shown;
            }
        }

        private static byte[] Fitted(byte[] picture)
        {
            (int width, int height) = MediaCodecs.Image.ReadDimensions(picture);
            int shortSide = Math.Min(width, height), longSide = Math.Max(width, height);
            if (shortSide < LeastSide || longSide / shortSide > MostAspect || (long)width * height > MostPixelsRead)
                throw new InvalidDataException($"{width} x {height} pixels");

            // Decoded even when it stays as it is: a broken file would fail the turn when its prompt is prepared.
            byte[] rgba = MediaCodecs.Image.DecodeRgba(picture, out width, out height);
            double scale = Math.Sqrt((double)MostPixels / ((long)width * height));
            if (scale >= 1)
                return picture;

            var rgb = new byte[width * height * 3];
            for (int from = 0, to = 0; from < rgba.Length; from += 4)
            {
                int alpha = rgba[from + 3];
                for (int channel = 0; channel < 3; channel++)
                    rgb[to++] = (byte)((rgba[from + channel] * alpha + 255 * (255 - alpha) + 127) / 255);
            }
            int fittedWidth = (int)(width * scale), fittedHeight = (int)(height * scale);
            return MediaCodecs.Image.EncodePng(MediaCodecs.Image.ResizeRgb8(rgb, width, height, fittedWidth, fittedHeight, ResizeFilter.Lanczos),
                fittedWidth, fittedHeight, channels: 3);
        }

        private string Store(byte[] picture)
        {
            string name = Convert.ToHexStringLower(SHA256.HashData(picture).AsSpan(0, 16));
            lock (_files)
            {
                if (_folder == null || !Directory.Exists(_folder))
                {
                    _folder = PrivateStorage.CreateOwn(AllFolders, FolderPrefix);
                    _files.Clear();
                    _bytes = 0;
                }
                string path = Path.Combine(_folder, name);
                if (!File.Exists(path))
                    File.WriteAllBytes(path, picture);
                if (_files.Remove(path, out long bytes))
                    _bytes -= bytes;
                _files.Add(path, picture.Length);
                _bytes += picture.Length;
                while (_bytes > _mostBytes && _files.Count > 1)
                {
                    (string oldest, bytes) = _files.GetAt(0);
                    _files.RemoveAt(0);
                    _bytes -= bytes;
                    File.Delete(oldest);
                }
                return path;
            }
        }

        public void Dispose()
        {
            lock (_files)
            {
                try
                {
                    if (_folder != null)
                        Directory.Delete(_folder, recursive: true);
                }
                catch (Exception error) when (error is IOException or UnauthorizedAccessException)
                {
                    // The next host deletes it.
                }
                _folder = null;
            }
        }
    }
}
