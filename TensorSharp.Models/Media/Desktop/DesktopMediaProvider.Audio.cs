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
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models.Video;

namespace TensorSharp.Models.Media.Desktop
{
    /// <summary>
    /// Audio decode on desktop hosts through ffmpeg (on PATH, or <c>TS_FFMPEG</c>): the formats the managed WAV / MP3 / Ogg
    /// readers do not cover (.flac, .m4a / .aac, .opus / .webm, .aiff, ...) and the soundtrack of a video (.mp4, .mov, .mkv,
    /// .webm: its first audio stream), which is what LFM3-Omni hears beside a video's frames. As the
    /// <see cref="IAudioDecoder"/> contract requires, the PCM keeps the stream's own rate and channels (ffmpeg converts the
    /// sample format to F32 only); each model resamples with its own code.
    /// </summary>
    public sealed partial class DesktopMediaProvider : IAudioDecoder
    {
        /// <summary>The longest decode ffmpeg gets (an hour of audio decodes in seconds).</summary>
        internal static readonly TimeSpan AudioDecodeTimeout = TimeSpan.FromMinutes(5);

        /// <summary>
        /// The demuxers ffmpeg may open a request's file with: audio files (WAV and Wave64, MP3, Ogg, FLAC, raw AAC, AIFF,
        /// Core Audio, WavPack, Sun AU) and the video containers whose soundtrack a model hears (QuickTime / MP4 / M4A,
        /// Matroska / WebM, AVI, MPEG-TS). No playlist or script demuxer (hls, concat, ffconcat, dash, image sequences):
        /// those open further files or URLs named inside the upload. Read with <c>-protocol_whitelist file,pipe</c>, so
        /// nothing but the file itself is opened in any case (TensorSharp.Studio reads uploads the same way).
        /// </summary>
        internal const string AudioFormats = "wav,w64,mp3,ogg,flac,aac,aiff,caf,wv,au,mov,matroska,avi,mpegts";

        public DecodedAudio Decode(string path) => Decode(path, AudioDecodeTimeout);

        public DecodedAudio Decode(string path, double mostSeconds) => Decode(path, AudioDecodeTimeout, mostSeconds);

        /// <summary><see cref="Decode(string, double)"/> with ffmpeg given at most <paramref name="timeout"/>.</summary>
        internal DecodedAudio Decode(string path, TimeSpan timeout, double mostSeconds = double.PositiveInfinity)
        {
            if (string.IsNullOrWhiteSpace(path)) throw new ArgumentNullException(nameof(path));
            if (!File.Exists(path)) throw new FileNotFoundException($"audio file not found: {path}", path);
            string ffmpeg = MediaExecutableLocator.Find("ffmpeg", "TS_FFMPEG") ?? throw new NotSupportedException(
                $"audio format '{Path.GetExtension(path)}' needs ffmpeg on this host (the managed decoders read .wav, .ogg and, from 32 kHz up, .mp3): " +
                "install ffmpeg (https://ffmpeg.org) on PATH or set TS_FFMPEG to the ffmpeg executable.");
            var start = new ProcessStartInfo(ffmpeg)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };
            // The first audio stream as F32 WAV on stdout; no metadata chunks, the stream's rate and channel count. The input
            // is the file alone, through the demuxers of AudioFormats, and is read no further than the output needs.
            string[] limit = double.IsPositiveInfinity(mostSeconds) ? [] : ["-t", mostSeconds.ToString(CultureInfo.InvariantCulture)];
            foreach (string a in (string[])["-nostdin", "-hide_banner", "-loglevel", "error",
                         "-protocol_whitelist", "file,pipe", "-format_whitelist", AudioFormats, "-i", path, "-map", "0:a:0", "-vn", ..limit,
                         "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"])
                start.ArgumentList.Add(a);
            using var process = new Process { StartInfo = start };
            try { process.Start(); }
            catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException)
            {
                throw new NotSupportedException($"could not start ffmpeg ('{ffmpeg}') to decode '{Path.GetFileName(path)}': {ex.Message}", ex);
            }
            using var deadline = new CancellationTokenSource(timeout);
            Task<string> errors = process.StandardError.ReadToEndAsync(deadline.Token);
            var wav = new MemoryStream();
            try
            {
                process.StandardOutput.BaseStream.CopyToAsync(wav, deadline.Token).GetAwaiter().GetResult();
                process.WaitForExitAsync(deadline.Token).GetAwaiter().GetResult();
            }
            catch (OperationCanceledException ex)
            {
                try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
                throw new MediaInputException(
                    $"'{Path.GetFileName(path)}' could not be decoded: ffmpeg did not finish within {timeout.TotalSeconds:0.###} s",
                    new TimeoutException(ex.Message, ex));
            }
            // ffmpeg names its input by the path it was given: the reply names the file only.
            string error = SummarizeFfmpegError(MediaInputException.Scrub(errors.GetAwaiter().GetResult(), new[] { path }));
            if (process.ExitCode != 0)
            {
                if (error.Contains("matches no streams", StringComparison.Ordinal))
                    throw new MediaInputException($"'{Path.GetFileName(path)}' has no audio stream");
                if (error.Contains("not on whitelist", StringComparison.Ordinal))
                    throw new MediaInputException($"'{Path.GetFileName(path)}' is not an audio or video file this host decodes " +
                        $"(ffmpeg reads it only as one of: {AudioFormats}): {error}");
                throw new MediaInputException($"ffmpeg could not decode '{Path.GetFileName(path)}' (exit {process.ExitCode}): {error}");
            }
            return ParseStreamedWav(wav, Path.GetFileName(path));
        }

        /// <summary>
        /// ffmpeg's error log as a reason a person can read: the "[demuxer @ 0x...]" tags dropped, and the lines that only say
        /// its threads stopped (every failure ends with several) left out; at most 400 characters.
        /// </summary>
        internal static string SummarizeFfmpegError(string log)
        {
            var kept = new System.Collections.Generic.List<string>();
            foreach (string raw in (log ?? string.Empty).Split('\n'))
            {
                string line = System.Text.RegularExpressions.Regex.Replace(raw.Trim(), @"^(\[[^\]]*@ 0x[0-9a-fA-F]+\]\s*)+", "");
                if (line.Length == 0 || line.StartsWith("Last message repeated", StringComparison.Ordinal)
                    || line.Contains("Terminating thread with return code", StringComparison.Ordinal)
                    || line.Contains("Task finished with error code", StringComparison.Ordinal)
                    || line.Contains("Could not open encoder before EOF", StringComparison.Ordinal)
                    || line.StartsWith("Nothing was written into output file", StringComparison.Ordinal)
                    || kept.Contains(line))
                    continue;
                kept.Add(line);
            }
            string text = kept.Count > 0 ? string.Join("; ", kept) : (log ?? string.Empty).Trim();
            return text.Length <= 400 ? text : text[..397] + "...";
        }

        /// <summary>
        /// Planar PCM from the WAV ffmpeg streams to a pipe: it cannot seek back to fill in the RIFF and data sizes, which the
        /// WAV reader allows for.
        /// </summary>
        internal static DecodedAudio ParseStreamedWav(Stream wav, string name)
        {
            DecodedAudio audio;
            try { audio = AudioIO.DecodeWav(wav); }
            catch (InvalidDataException ex) { throw new InvalidDataException($"ffmpeg returned no usable WAV stream for '{name}': {ex.Message}", ex); }
            return audio.SampleCount > 0 ? audio : throw new MediaInputException($"'{name}' decodes to no audio samples");
        }
    }
}
