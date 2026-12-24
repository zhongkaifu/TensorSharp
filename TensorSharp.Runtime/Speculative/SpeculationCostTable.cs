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
using System.Globalization;
using System.IO;
using System.Text.Json;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// What a speculative step costs on one (model, drafter, backend, device, build): the time of a verify step by its
    /// rows and of a draft pass by its tokens, measured once when the model is first loaded there and kept in a file.
    /// <see cref="SpeculationYieldPolicy"/> sizes drafts and windows from it.
    ///
    /// It is measured ONCE and then only read, because the policy's choices decide which rows a verify computes, and on a
    /// backend whose multi-row kernels round apart from its one-row ones a different window can end in a different token
    /// at a near-tie. A choice that followed the clock would let two launches of one request write different text; a
    /// choice that follows a table on disk and the request's own counters writes the same text every launch. A launch
    /// never measures again while its table exists (delete the file to measure again), and the key holds the build, so
    /// two builds on one machine never read each other's table (an A/B's arms each calibrate their own).
    ///
    /// Times are whole microseconds. A count that was not measured is read off the measured ones: between two, on their
    /// line; past the largest, on the slope of the two largest; a verify width that could not run (no memory for its
    /// buffers) is never chosen.
    /// </summary>
    public sealed class SpeculationCostTable
    {
        public const int FormatVersion = 1;

        /// <summary>The widest window a table describes.</summary>
        public const int MaxRows = SpeculationOptions.MaxAllowedDraftTokens + 1;

        /// <summary>A width that cannot be verified here.</summary>
        public const long Unavailable = -1;

        /// <summary>Microseconds of a verify step (forward, commit) by its total rows; 0: not measured.</summary>
        public long[] StepMicros { get; } = new long[MaxRows + 1];

        /// <summary>Microseconds of a draft pass by the tokens it was asked for; 0: not measured.</summary>
        public long[] DraftMicros { get; } = new long[MaxRows + 1];

        /// <summary>Microseconds of a plain decode step of one sequence (the step a request that does not speculate takes,
        /// and a parked one whose drafter picks up after a gap); 0: not measured (the one-row verify step stands in).</summary>
        public long PlainMicros { get; set; }

        /// <summary>Ticks of a plain decode step: measured, else the one-row verify step's.</summary>
        public double PlainTicks => PlainMicros > 0 ? PlainMicros * (System.Diagnostics.Stopwatch.Frequency / 1e6) : StepTicks(1);

        /// <summary>Whether the drafter pays for each token (a per-token head's chain) or makes them in one pass.</summary>
        public bool DraftsPerToken { get; set; }

        /// <summary>What the table was measured on (<see cref="IdentityFor"/>).</summary>
        public string Identity { get; set; } = "";

        /// <summary>Where it came from, for the log: the file it was read from or written to.</summary>
        public string Source { get; set; } = "";

        /// <summary>Ticks (<see cref="System.Diagnostics.Stopwatch"/>) of a verify step of <paramref name="rows"/> rows in
        /// all; <see cref="double.PositiveInfinity"/> for a width that cannot run, 0 when nothing was measured.</summary>
        public double StepTicks(int rows) => Read(StepMicros, rows, perUnit: false);

        /// <summary>Ticks of a draft pass asked for <paramref name="tokens"/> tokens; 0 when none was measured.</summary>
        public double DraftTicks(int tokens) => Read(DraftMicros, tokens, DraftsPerToken);

        private static double Read(long[] micros, int count, bool perUnit)
        {
            count = Math.Max(1, count);
            double scale = System.Diagnostics.Stopwatch.Frequency / 1e6;
            // A width the device cannot run, and every width past it.
            for (int r = 1; r <= Math.Min(count, MaxRows); r++)
                if (micros[r] == Unavailable)
                    return double.PositiveInfinity;
            if (count <= MaxRows && micros[count] > 0)
                return micros[count] * scale;
            int below = 0, above = 0;
            for (int r = Math.Min(count - 1, MaxRows); r >= 1 && below == 0; r--)
                if (micros[r] > 0) below = r;
            for (int r = count + 1; r <= MaxRows && above == 0; r++)
                if (micros[r] > 0) above = r;
            if (below == 0 && above == 0)
                return 0;
            if (below != 0 && above != 0)
                return (micros[below] + (double)(micros[above] - micros[below]) * (count - below) / (above - below)) * scale;
            if (below != 0)
            {
                // Past the widest measured (several sequences' rows in all can exceed a window): on the slope of the two widest.
                int second = 0;
                for (int r = below - 1; r >= 1 && second == 0; r--)
                    if (micros[r] > 0) second = r;
                double slope = second != 0 ? Math.Max(0, (double)(micros[below] - micros[second]) / (below - second))
                    : perUnit ? (double)micros[below] / below : 0;
                return (micros[below] + slope * (count - below)) * scale;
            }
            return (perUnit ? (double)micros[above] * count / above : micros[above]) * scale;
        }

        /// <summary>Whether a verify of <paramref name="rows"/> rows in all can run here.</summary>
        public bool CanVerify(int rows) => rows >= 1 && !double.IsInfinity(StepTicks(rows));

        /// <summary>
        /// The name of what a table is measured on: the model's files (first name, total bytes), its architecture, the
        /// drafter, the backend, the device and the build. Two builds, two devices or two drafters never share a table.
        /// </summary>
        public static string IdentityFor(IReadOnlyList<string> modelFiles, string architecture, string drafter, string backend,
            string device, string build)
        {
            if (modelFiles == null || modelFiles.Count == 0)
                return null;
            long size = 0;
            foreach (string f in modelFiles)
            {
                try { size = checked(size + ModelFileLength.Of(f)); }
                catch (IOException) { return null; }
                catch (UnauthorizedAccessException) { return null; }
            }
            return string.Create(CultureInfo.InvariantCulture,
                $"{Path.GetFileName(modelFiles[0])}|{size}|{architecture}|{drafter}|{backend}|{device}|{build}");
        }

        /// <summary>This build of the runtime: its module's version id, which every compilation of other sources changes.</summary>
        public static string BuildId => typeof(SpeculationCostTable).Assembly.ManifestModule.ModuleVersionId.ToString("N");

        /// <summary>TENSORSHARP_SPEC_COSTS_DIR, or the user's cache (beside the MoE routing profiles): where tables are kept.
        /// A benchmark points each arm at a directory of its own.</summary>
        public static string DefaultDirectory()
        {
            string dir = Environment.GetEnvironmentVariable("TENSORSHARP_SPEC_COSTS_DIR");
            if (!string.IsNullOrWhiteSpace(dir)) return dir.Trim();
            string cache = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
            if (string.IsNullOrWhiteSpace(cache))
            {
                string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
                if (string.IsNullOrEmpty(home)) return null;
                cache = Path.Combine(home, ".cache");
            }
            return Path.Combine(cache, "tensorsharp", "spec-costs");
        }

        /// <summary>The file a table of <paramref name="identity"/> lives in under <paramref name="directory"/> (null:
        /// nowhere to keep one).</summary>
        public static string PathFor(string directory, string identity)
        {
            string dir = directory;
            if (string.IsNullOrEmpty(dir) || identity == null) return null;
            // The readable part of the name, and a hash of all of it (the build id alone is 32 characters).
            ulong hash = 14695981039346656037UL;
            foreach (char c in identity)
                hash = (hash ^ c) * 1099511628211UL;
            string head = identity.Split('|')[0];
            var name = new char[Math.Min(head.Length, 60)];
            for (int i = 0; i < name.Length; i++)
                name[i] = char.IsLetterOrDigit(head[i]) || head[i] is '.' or '-' or '_' ? head[i] : '_';
            return Path.Combine(dir, $"{new string(name)}-{hash:x16}.json");
        }

        /// <summary>The table at <paramref name="path"/>, or null when there is none for <paramref name="identity"/>
        /// (missing, unreadable, another format, measured on something else).</summary>
        public static SpeculationCostTable TryLoad(string path, string identity)
        {
            if (string.IsNullOrEmpty(path) || identity == null || !File.Exists(path))
                return null;
            try
            {
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                JsonElement root = doc.RootElement;
                if (root.GetProperty("version").GetInt32() != FormatVersion || root.GetProperty("identity").GetString() != identity)
                    return null;
                var table = new SpeculationCostTable
                {
                    Identity = identity, Source = path, DraftsPerToken = root.GetProperty("draftsPerToken").GetBoolean(),
                    PlainMicros = root.GetProperty("plainMicros").GetInt64(),
                };
                Fill(table.StepMicros, root.GetProperty("stepMicros"));
                Fill(table.DraftMicros, root.GetProperty("draftMicros"));
                return table.StepMicros[1] > 0 ? table : null;
            }
            catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException or KeyNotFoundException
                or InvalidOperationException or FormatException)
            {
                return null;
            }
        }

        private static void Fill(long[] micros, JsonElement values)
        {
            int i = 1;
            foreach (JsonElement v in values.EnumerateArray())
            {
                if (i > MaxRows) break;
                micros[i++] = v.GetInt64();
            }
        }

        /// <summary>Writes the table to <paramref name="path"/> (through a temporary file: a reader never sees half of
        /// one). False when it could not be written; the table then serves this launch only.</summary>
        public bool TrySave(string path)
        {
            if (string.IsNullOrEmpty(path))
                return false;
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                string temporary = path + "." + Environment.ProcessId.ToString(CultureInfo.InvariantCulture) + ".tmp";
                using (var stream = File.Create(temporary))
                using (var json = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true }))
                {
                    json.WriteStartObject();
                    json.WriteNumber("version", FormatVersion);
                    json.WriteString("identity", Identity);
                    json.WriteString("measured", DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture));
                    json.WriteBoolean("draftsPerToken", DraftsPerToken);
                    json.WriteNumber("plainMicros", PlainMicros);
                    Write(json, "stepMicros", StepMicros);
                    Write(json, "draftMicros", DraftMicros);
                    json.WriteEndObject();
                }
                File.Move(temporary, path, overwrite: true);
                Source = path;
                return true;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return false;
            }
        }

        private static void Write(Utf8JsonWriter json, string name, long[] micros)
        {
            int last = MaxRows;
            while (last > 1 && micros[last] == 0) last--;
            json.WriteStartArray(name);
            for (int i = 1; i <= last; i++) json.WriteNumberValue(micros[i]);
            json.WriteEndArray();
        }

        /// <summary>One line for the log: the measured counts and their times in milliseconds.</summary>
        public string Describe()
        {
            static string Row(long[] micros)
            {
                var parts = new List<string>();
                for (int i = 1; i <= MaxRows; i++)
                    if (micros[i] > 0) parts.Add(string.Create(CultureInfo.InvariantCulture, $"{i}:{micros[i] / 1000.0:F1}"));
                    else if (micros[i] == Unavailable) parts.Add($"{i}:n/a");
                return parts.Count == 0 ? "none" : string.Join(" ", parts);
            }
            string plain = PlainMicros > 0 ? string.Create(CultureInfo.InvariantCulture, $"plain step {PlainMicros / 1000.0:F1} ms, ") : "";
            return $"{plain}verify ms by rows [{Row(StepMicros)}], draft ms by tokens [{Row(DraftMicros)}]{(DraftsPerToken ? " (per token)" : "")}";
        }
    }
}
