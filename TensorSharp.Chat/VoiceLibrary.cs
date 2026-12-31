// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading;

using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Logging;

namespace TensorSharp.Server
{
    /// <summary>A voice made from a recording: what the model made of it (<see cref="TensorSharp.Models.Audio.IVoiceCloningModel"/>), not the recording.</summary>
    /// <param name="Name">What a request names it by; case does not matter.</param>
    /// <param name="Format">The kind of model that speaks with <paramref name="Vector"/>.</param>
    public sealed record ClonedVoice(string Name, string Format, float[] Vector, DateTimeOffset Created);

    /// <summary>
    /// The voices a host's user made, in a JSON file that is the user's alone: <c>{"voices": [{"name", "format", "created", "vector"}]}</c>, a vector
    /// as the base64 of its little-endian F32 values. Every change is written at once. The file is read again when another program, or the user, has
    /// changed it. One that cannot be read is reported (<see cref="LoadError"/>) and never overwritten: the library then refuses changes.
    /// </summary>
    public sealed class VoiceLibrary
    {
        public const string FileName = "voices.json";
        public const int MaxNameLength = 40;

        /// <summary>No more are kept: a page lists them all, and anyone whom a server answers can add one.</summary>
        public const int MaxVoices = 100;

        private static readonly TimeSpan TurnWait = TimeSpan.FromSeconds(3);

        private readonly object _gate = new();
        private readonly string _path;
        private readonly ILogger _logger;
        private IReadOnlyList<ClonedVoice> _kept = Array.Empty<ClonedVoice>();     // all that the file holds
        private IReadOnlyList<ClonedVoice> _voices = Array.Empty<ClonedVoice>();   // the first of each name
        private string _loadError;
        private (DateTime Written, long Length)? _read;                            // the file as it was read last; null: there was none

        private VoiceLibrary(string path, ILogger logger)
        {
            _path = path;
            _logger = logger ?? NullLogger.Instance;
        }

        /// <summary>The server's file: <c>~/.tensorsharp/voices.json</c>.</summary>
        public static string DefaultPath => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".tensorsharp", FileName);

        /// <summary>Why the file cannot be read; null when it can, or is not there yet.</summary>
        public string LoadError
        {
            get
            {
                lock (_gate)
                {
                    Refresh();
                    return _loadError;
                }
            }
        }

        /// <summary>The voices, no two of one name; the same list until something changes them. While the file cannot be read, those it held before.</summary>
        public IReadOnlyList<ClonedVoice> Voices
        {
            get
            {
                lock (_gate)
                {
                    Refresh();
                    return _voices;
                }
            }
        }

        /// <summary>A library that is not kept.</summary>
        public static VoiceLibrary InMemory() => new(null, null);

        public static VoiceLibrary Load(string path, ILogger logger = null)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(path);
            var library = new VoiceLibrary(Path.GetFullPath(path), logger);
            lock (library._gate) library.Refresh();
            return library;
        }

        /// <summary>Whether a voice can be called <paramref name="name"/>: letters and digits of any script, and spaces, hyphens, dots, apostrophes
        /// and underscores between them.</summary>
        public static bool IsName(string name)
            => name is { Length: > 0 and <= MaxNameLength } && char.IsLetterOrDigit(name[0]) && !char.IsWhiteSpace(name[^1])
                && name.All(c => char.IsLetterOrDigit(c) || char.GetUnicodeCategory(c) is System.Globalization.UnicodeCategory.NonSpacingMark
                    or System.Globalization.UnicodeCategory.SpacingCombiningMark || c is ' ' or '-' or '.' or '\'' or '_');

        public ClonedVoice Find(string name) => Voices.FirstOrDefault(v => Is(v, name));

        /// <summary>Why no voice called <paramref name="name"/> can be added, or null: one can.</summary>
        public string RefusalOf(string name) => RefusalOf(name, Voices);

        /// <summary>Keep <paramref name="voice"/>. A name that is taken is refused.</summary>
        public void Add(ClonedVoice voice)
        {
            ArgumentNullException.ThrowIfNull(voice);
            if (!IsName(voice.Name)) throw new ArgumentException($"'{voice.Name}' cannot name a voice.");
            Change(kept => RefusalOf(voice.Name, kept) is { } reason ? throw new ArgumentException(reason) : kept.Append(voice));
        }

        /// <summary>Forget a voice. False when there is none of that name.</summary>
        public bool Remove(string name)
            => Find(name) != null && Change(kept => kept.Any(v => Is(v, name)) ? kept.Where(v => !Is(v, name)) : null);

        private static bool Is(ClonedVoice voice, string name) => voice.Name.Equals(name, StringComparison.OrdinalIgnoreCase);

        private static string RefusalOf(string name, IReadOnlyList<ClonedVoice> voices)
            => voices.Any(v => Is(v, name)) ? $"There is a voice called '{name}' already."
                : voices.Count >= MaxVoices ? $"There are {voices.Count} voices already, and no more than {MaxVoices} are kept: delete one first." : null;

        /// <summary>Write what <paramref name="change"/> makes of all that the file holds now; null changes nothing, and gives false.</summary>
        private bool Change(Func<IReadOnlyList<ClonedVoice>, IEnumerable<ClonedVoice>> change)
        {
            using FileStream turn = TakeTurn();
            lock (_gate)
            {
                Refresh(always: true);
                if (_loadError != null) throw new InvalidOperationException(_loadError);
                if (change(_kept)?.ToArray() is not { } kept) return false;
                if (_path != null)
                {
                    Write(kept);
                    _read = Stamp();
                }
                Keep(kept);
                return true;
            }
        }

        /// <summary>One program at a time changes the file: the one that has the file beside it open, for itself alone. That it is there means nothing,
        /// and a program that dies with it open gives it back.</summary>
        private FileStream TakeTurn()
        {
            if (_path == null) return null;
            Directory.CreateDirectory(Path.GetDirectoryName(_path));
            for (long until = Environment.TickCount64 + (long)TurnWait.TotalMilliseconds; ; Thread.Sleep(20))
            {
                try
                {
                    return new FileStream(_path + ".lock", ForTheUserAlone(FileMode.OpenOrCreate));
                }
                catch (IOException ex)
                {
                    if (Environment.TickCount64 >= until) throw new IOException($"The voices cannot be changed now: {ex.Message}", ex);
                }
            }
        }

        /// <summary>To write a file that nobody but its user may read.</summary>
        internal static FileStreamOptions ForTheUserAlone(FileMode mode)
        {
            var options = new FileStreamOptions { Mode = mode, Access = FileAccess.Write, Share = FileShare.None };
            if (!OperatingSystem.IsWindows()) options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
            return options;
        }

        private (DateTime, long)? Stamp()
        {
            var file = new FileInfo(_path);
            return file.Exists ? (file.LastWriteTimeUtc, file.Length) : null;
        }

        /// <summary>Read the file if it is not the one that was read last.</summary>
        private void Refresh(bool always = false)
        {
            if (_path == null) return;
            (DateTime, long)? now = Stamp();
            bool changed = now != _read;
            if (!changed && !always) return;
            string error = null;
            try
            {
                Keep(now == null ? Array.Empty<ClonedVoice>() : Read());
                _read = now;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or InvalidOperationException or KeyNotFoundException
                or FormatException or ArgumentException)
            {
                error = $"'{_path}' could not be read ({ex.Message}); fix or delete it to change your voices";
                // What another program has open now can be read a moment later, unchanged: that is like no file, so it is tried again.
                _read = ex is IOException or UnauthorizedAccessException ? (default, -1) : now;
            }
            if (error != null && error != _loadError) _logger.LogWarning(LogEventIds.HostConfiguration, "voices.unreadable {Reason}", error);
            _loadError = error;
            if (error == null && changed && _kept.Count > _voices.Count)
                _logger.LogWarning(LogEventIds.HostConfiguration, "voices.repeated {Names} more than once in '{Path}': the first of each is used",
                    string.Join(", ", _kept.Except(_voices).Select(v => v.Name)), _path);
        }

        private void Keep(IReadOnlyList<ClonedVoice> kept)
        {
            _kept = kept;
            _voices = kept.DistinctBy(v => v.Name, StringComparer.OrdinalIgnoreCase).ToArray();
        }

        private ClonedVoice[] Read()
        {
            // Another program may replace it meanwhile; Windows would refuse that otherwise.
            using var file = new FileStream(_path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using JsonDocument json = JsonDocument.Parse(file);
            return json.RootElement.GetProperty("voices").EnumerateArray().Select(Read).ToArray();
        }

        private static ClonedVoice Read(JsonElement voice)
        {
            string name = voice.GetProperty("name").GetString();
            if (!IsName(name)) throw new FormatException($"'{name}' cannot name a voice");
            return new ClonedVoice(name, voice.GetProperty("format").GetString(),
                MemoryMarshal.Cast<byte, float>(voice.GetProperty("vector").GetBytesFromBase64()).ToArray(), voice.GetProperty("created").GetDateTimeOffset());
        }

        private void Write(IReadOnlyList<ClonedVoice> voices)
        {
            string written = $"{_path}.{Guid.NewGuid():N}.tmp";
            try
            {
                using (var file = new FileStream(written, ForTheUserAlone(FileMode.CreateNew)))
                    JsonSerializer.Serialize(file, new
                    {
                        voices = voices.Select(v => new
                        {
                            name = v.Name, format = v.Format, created = v.Created,
                            vector = Convert.ToBase64String(MemoryMarshal.AsBytes(v.Vector.AsSpan())),
                        }),
                    }, new JsonSerializerOptions { WriteIndented = true });
                File.Move(written, _path, overwrite: true);
            }
            finally
            {
                File.Delete(written);
            }
        }
    }
}
