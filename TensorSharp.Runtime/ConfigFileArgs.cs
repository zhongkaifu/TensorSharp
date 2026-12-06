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
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Lets the CLI and the server read their startup options from a JSON
    /// configuration file in addition to the command line. A
    /// <c>--config &lt;path.json&gt;</c> flag names a file whose keys are the same
    /// long option names both hosts already accept (with or without the leading
    /// <c>--</c>); <see cref="Expand"/> translates each key/value into the
    /// equivalent argv tokens and splices them in <em>before</em> the caller's
    /// real command-line arguments.
    /// A reserved <c>"$unavailable"</c> nonempty string marks a preset that cannot
    /// currently run. Naming that preset refuses startup with its reason before
    /// any file is downloaded, even when command-line options override its values.
    ///
    /// The command line wins over every file, and a later <c>--config</c> file wins
    /// over an earlier one. Only the winning entry of a replacing option is
    /// kept: an entry the real command line sets itself (<c>--key value</c> or
    /// <c>--key=value</c>, any case) or a later file sets again is dropped before
    /// it is resolved, so its download entry is never fetched — <c>--mmproj none</c>
    /// beside a config that names a vision shard must not first pull gigabytes the
    /// run will not use. Each dropped entry is reported once per option, naming the
    /// files and any download that was skipped. Dropping the loser rather than
    /// relying on both hosts reading the last occurrence also keeps the result
    /// independent of how each option reader treats a repeat. This also applies
    /// to <c>--skills-dir</c>: the winning source replaces the full list of roots,
    /// while repeated values within that source are preserved. Options that
    /// accumulate rather than replace (<c>--stop</c>, <c>--lora</c>, <c>--image</c>,
    /// ... — the <c>AccumulatingFlags</c> table) keep every file's values, in file
    /// order, and add the command line's after them.
    ///
    /// Additional conveniences build on the basic key/value mapping:
    /// <list type="bullet">
    /// <item><b>Variables.</b> A reserved <c>"variables"</c> object defines
    /// names that any string value can reference with <c>${name}</c> — so a
    /// shared model root is written once. A reference not found among the
    /// variables falls back to an environment variable of the same name;
    /// variables may reference other variables. <c>${name:-fallback}</c> supplies
    /// a value for when the name is defined nowhere, which is how the shipped
    /// configs stay portable: they resolve a model root from
    /// <c>TENSORSHARP_MODELS</c> when it is set and from a path relative to the
    /// config file otherwise, instead of hard-coding a drive letter that means
    /// nothing on Linux or macOS. The reserved <c>${appBaseDirectory}</c> variable
    /// names the running application's directory and cannot be overridden.</item>
    /// <item><b>Environment defaults.</b> A reserved <c>"environment"</c> object
    /// maps names to string values. All entries are validated before downloads;
    /// defaults are applied only after expansion, preflight and downloads succeed.
    /// The inherited process environment wins; later files win among defaults.</item>
    /// <item><b>Auto-download.</b> A file option may be an object
    /// <c>{ "path": "...", "urls": ["...", "..."], "optional": true }</c>. If <c>path</c> is missing
    /// on disk it is downloaded from the first working URL and saved there, so the
    /// next run reuses the local copy. An optional <c>"files"</c> array contains
    /// additional download objects, such as the remaining split GGUF shards;
    /// all are resolved while only the main path becomes an argument. A file marked
    /// <c>"optional": true</c> is skipped when it has no source or cannot be downloaded.
    /// See <see cref="ModelDownloader"/>.</item>
    /// </list>
    ///
    /// Example config file:
    /// <code>
    /// {
    ///   "variables": { "root": "C:\\models" },
    ///   "backend": "ggml_cuda",
    ///   "max-tokens": 4096,
    ///   "temperature": 0.7,
    ///   "stop": ["&lt;/s&gt;", "&lt;|eot|&gt;"],
    ///   "model": {
    ///     "path": "${root}/gemma-4-E4B-it-Q8_0.gguf",
    ///     "urls": [ "https://example.com/gemma-4-E4B-it-Q8_0.gguf" ]
    ///   }
    /// }
    /// </code>
    /// Value shapes: a string or number becomes <c>--key value</c>; a boolean
    /// <c>true</c> becomes the bare switch <c>--key</c> (a <c>false</c> is
    /// skipped, so use the explicit negation key — e.g. <c>"no-continuous-batching": true</c>
    /// — to turn something off); an array becomes a repeated flag
    /// (<c>--key v1 --key v2</c>); an object is a downloadable-file spec.
    /// </summary>
    public static class ConfigFileArgs
    {
        /// <summary>The flag that names a JSON configuration file.</summary>
        public const string ConfigFlag = "--config";

        // Keys with a meaning of their own rather than a flag to emit.
        private static readonly HashSet<string> ReservedKeys = new(StringComparer.OrdinalIgnoreCase)
        {
            "variables", "vars", "environment", "$schema", "$unavailable",
        };

        // Options where every occurrence counts, so a config's values are kept even when
        // the command line (or a later file) names the same option: both hosts collect
        // every --stop and --skill; each --lora
        // is one plug-in and a --lora-scale / --lora-config binds to the --lora before it,
        // so dropping a config's copy would re-bind or lose one; the CLI collects every
        // --image and every reference input in order. Every other option keeps only
        // the winning source: the command line, else the last file. --skills-dir is
        // repeatable within that source, but replaces earlier roots so a local override
        // does not retain (and validate) paths configured for another machine.
        private static readonly HashSet<string> AccumulatingFlags = new(StringComparer.OrdinalIgnoreCase)
        {
            "--stop",
            "--skill",
            LoraCliFlags.LoraFlag, LoraCliFlags.ScaleFlag, LoraCliFlags.ConfigFlag,
            "--image", "--ref-image", "--ref-video", "--ref-audio", "--ref-video-audio",
        };

        // A switch that turns a feature off, and the options that only mean something with that feature on. The two
        // sides are different options, so "the command line wins" alone never reached them: a preset's
        // "no-skills": true beside --skills-dir on the command line kept skills off without a word. Here the
        // winning source (the command line, else the later file) decides the feature, and the other side's file
        // entries are dropped and reported like any overridden entry. Within one source, both sides reach the
        // option reader, which applies its own rules. ConfigFileArgsTests keeps the skill spellings in step with
        // SkillHostOptions in TensorSharp.AgentHost.
        internal static readonly IReadOnlyDictionary<string, string[]> FeatureSwitches =
            new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase)
            {
                ["--no-skills"] = new[] { "--skills-dir", "--skill", "--skills-allow-exec", "--skills-allow-network" },
                ["--no-spec"] = new[] { "--spec", "--draft-model" },
            };

        // The other side of a feature switch: for its off switch, the options that need it on; for one of those, the off switch.
        private static IEnumerable<string> OppositesOf(string flag)
        {
            if (FeatureSwitches.TryGetValue(flag, out string[]? enablers))
                return enablers;
            return FeatureSwitches
                .Where(entry => entry.Value.Contains(flag, StringComparer.OrdinalIgnoreCase))
                .Select(entry => entry.Key);
        }

        private static readonly JsonDocumentOptions ParseOptions = new JsonDocumentOptions
        {
            AllowTrailingCommas = true,
            CommentHandling = JsonCommentHandling.Skip,
        };

        // ${name} and ${name:-fallback}. The fallback (shell syntax) is what lets a
        // shipped config name an environment variable that most users will not have
        // set and still work unmodified — see the portability note on Substitute.
        // The fallback alternation lets a default contain its own ${...} reference
        // (one level), so "${missing:-${base}/models}" parses as name=missing with
        // default "${base}/models" rather than stopping at the inner brace.
        private static readonly Regex VariablePattern =
            new(@"\$\{([A-Za-z0-9_.\-]+)(?::-((?:[^{}]|\$\{[^{}]*\})*))?\}", RegexOptions.Compiled);

        /// <summary>
        /// Expand every <c>--config &lt;path&gt;</c> flag in <paramref name="args"/>
        /// into the argv tokens it represents and return the merged argument
        /// list: file-derived tokens first (in flag order), then every other
        /// argument in its original order. The <c>--config</c> flags themselves
        /// are removed, and so is every file entry for a replacing option the
        /// command line or a later file sets itself (its download, if any, is not
        /// attempted). When no <c>--config</c> flag is present the input array is
        /// returned unchanged. Download progress (when a file must be fetched) and
        /// the dropped-entry notices are written to <see cref="Console.Error"/>.
        /// </summary>
        /// <exception cref="ArgumentException">A <c>--config</c> flag has no path, or a config file is malformed.</exception>
        /// <exception cref="FileNotFoundException">A named config file, or a referenced file with no download URL, does not exist.</exception>
        /// <exception cref="IOException">A referenced file could not be downloaded from any URL.</exception>
        /// <exception cref="NotSupportedException">A named preset declares that it is unavailable.</exception>
        public static string[] Expand(string[] args) =>
            Expand(args, Console.Error, interactiveProgress: !Console.IsErrorRedirected);

        /// <summary>
        /// <see cref="Expand(string[])"/> with a host check that runs before anything is
        /// downloaded. When <paramref name="args"/> names a <c>--config</c> file and
        /// <paramref name="preflight"/> is set, every file is first expanded in a preview
        /// that resolves each file entry to its local path without fetching it (a missing
        /// file with no URL is still refused), and <paramref name="preflight"/> sees the
        /// merged tokens and the files the real expansion would download. An exception it
        /// throws propagates before any transfer starts; otherwise the real expansion runs
        /// unchanged. Without a <c>--config</c> file nothing is downloaded and
        /// <paramref name="preflight"/> is not called.
        /// </summary>
        /// <exception cref="ArgumentException">A <c>--config</c> flag has no path, or a config file is malformed.</exception>
        /// <exception cref="FileNotFoundException">A named config file, or a referenced file with no download URL, does not exist.</exception>
        /// <exception cref="IOException">A referenced file could not be downloaded from any URL.</exception>
        /// <exception cref="NotSupportedException">A named preset declares that it is unavailable.</exception>
        public static string[] Expand(string[] args, Action<ConfigExpansionPreview>? preflight) =>
            Expand(args, Console.Error, interactiveProgress: !Console.IsErrorRedirected, preflight);

        /// <summary>
        /// Testable overload: routes download progress to an explicit writer and
        /// controls whether progress overwrites a single line (TTY) or emits
        /// discrete lines (log sink).
        /// </summary>
        internal static string[] Expand(string[] args, TextWriter log, bool interactiveProgress,
            Action<ConfigExpansionPreview>? preflight = null)
        {
            if (args == null || args.Length == 0)
                return args ?? Array.Empty<string>();

            var configPaths = new List<string>();
            var passThrough = new List<string>(args.Length);

            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i];

                if (string.Equals(arg, ConfigFlag, StringComparison.OrdinalIgnoreCase))
                {
                    if (i + 1 >= args.Length)
                        throw new ArgumentException($"Missing value for option '{ConfigFlag}'. Expected a path to a JSON configuration file.");
                    configPaths.Add(args[++i]);
                    continue;
                }

                const string inlinePrefix = ConfigFlag + "=";
                if (arg.StartsWith(inlinePrefix, StringComparison.OrdinalIgnoreCase))
                {
                    configPaths.Add(arg.Substring(inlinePrefix.Length));
                    continue;
                }

                passThrough.Add(arg);
            }

            if (configPaths.Count == 0)
                return args;

            // A removed option on the command line is refused here too, before any file
            // the configuration names is resolved or downloaded: the hosts' own check runs
            // after this expansion, which would otherwise fetch multi-gigabyte companions
            // first and only then report a configuration error.
            RemovedCliFlags.RejectRemoved(passThrough);

            // Every file is read before any is expanded: whether an entry is the winning
            // one depends on the files AFTER it as well as on the command line, and a
            // losing entry must be dropped before it is resolved, not after its download.
            var files = new List<LoadedConfig>(configPaths.Count);
            try
            {
                foreach (string configPath in configPaths)
                    files.Add(LoadConfig(configPath));
                var environment = ReadEnvironmentDefaults(files);

                // The host's own checks (a LoRA plug-in's locked sampling flags, say) would
                // otherwise run only after the real pass had fetched every model file. The
                // preview resolves the same entries to their local paths without fetching
                // anything and stays silent: its override notices are reported once, below.
                if (preflight != null)
                {
                    var preview = new ExpandContext(TextWriter.Null, interactiveProgress: false, CommandLineOptions(passThrough))
                    {
                        Preview = true,
                    };
                    for (int f = 0; f < files.Count; f++)
                        preview.AddFileOptions(files[f].FullPath, OptionsSetBy(files[f]), FlagsSetBy(files[f]));
                    var previewTokens = new List<string>(args.Length);
                    for (int f = 0; f < files.Count; f++)
                        ExpandFile(files[f], f, previewTokens, preview);
                    previewTokens.AddRange(passThrough);
                    preflight(new ConfigExpansionPreview(previewTokens, preview.Pending));
                }

                var context = new ExpandContext(log ?? TextWriter.Null, interactiveProgress, CommandLineOptions(passThrough));
                for (int f = 0; f < files.Count; f++)
                    context.AddFileOptions(files[f].FullPath, OptionsSetBy(files[f]), FlagsSetBy(files[f]));

                var merged = new List<string>(args.Length);
                for (int f = 0; f < files.Count; f++)
                    ExpandFile(files[f], f, merged, context);
                context.ReportOverrides();
                merged.AddRange(passThrough);
                ApplyEnvironmentDefaults(environment);
                return merged.ToArray();
            }
            finally
            {
                foreach (LoadedConfig file in files)
                    file.Document.Dispose();
            }
        }

        private static Dictionary<string, string> ReadEnvironmentDefaults(IReadOnlyList<LoadedConfig> files)
        {
            var defaults = new Dictionary<string, string>(OperatingSystem.IsWindows()
                ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
            foreach (LoadedConfig file in files)
            {
                var variables = VariableResolver.FromConfig(file.FullPath, file.Document.RootElement);
                foreach (JsonProperty property in file.Document.RootElement.EnumerateObject())
                {
                    if (!property.Name.Equals("environment", StringComparison.OrdinalIgnoreCase)) continue;
                    if (property.Value.ValueKind != JsonValueKind.Object)
                        throw new ArgumentException($"Configuration file '{file.FullPath}': 'environment' must be an object of string values.");
                    foreach (JsonProperty entry in property.Value.EnumerateObject())
                    {
                        string name = entry.Name;
                        if (string.IsNullOrWhiteSpace(name) || name.Length >= 32767
                            || name.Contains('=') || name.Any(char.IsControl))
                            throw new ArgumentException($"Configuration file '{file.FullPath}' has an invalid environment variable name.");
                        if (entry.Value.ValueKind != JsonValueKind.String)
                            throw new ArgumentException($"Configuration file '{file.FullPath}': environment variable '{name}' must have a string value.");
                        string value = variables.Substitute(entry.Value.GetString()!);
                        if (value.Contains('\0'))
                            throw new ArgumentException($"Configuration file '{file.FullPath}': environment variable '{name}' contains NUL.");
                        defaults[name] = value;
                    }
                }
            }
            return defaults;
        }

        private static void ApplyEnvironmentDefaults(IReadOnlyDictionary<string, string> defaults)
        {
            var applied = new List<string>();
            try
            {
                foreach (var entry in defaults)
                {
                    // Check at publication as well: a host's preflight may have set
                    // an explicit process value after we validated the configuration.
                    if (Environment.GetEnvironmentVariable(entry.Key) != null) continue;
                    // Published to the C runtime too: many of these switches are read by
                    // the native library with getenv.
                    NativeEnvironment.Set(entry.Key, entry.Value);
                    applied.Add(entry.Key);
                }
            }
            catch
            {
                // Validations/download failures never reach publication. If the
                // platform rejects a setter, undo the defaults already published.
                for (int i = applied.Count - 1; i >= 0; i--)
                    NativeEnvironment.Set(applied[i], null);
                throw;
            }
        }

        /// <summary>
        /// The options <paramref name="args"/> sets, each mapped to the spelling the command
        /// line used: every token that starts with <c>--</c>, up to
        /// an <c>=</c> when it has one — the spaced and the joined spelling, matched
        /// case-insensitively as the server's and the shared option parsers match them.
        /// </summary>
        private static Dictionary<string, string> CommandLineOptions(IReadOnlyList<string> args)
        {
            var options = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (string arg in args)
            {
                if (arg == null || arg.Length <= 2 || !arg.StartsWith("--", StringComparison.Ordinal))
                    continue;
                int equals = arg.IndexOf('=');
                string name = equals >= 0 ? arg.Substring(0, equals) : arg;
                options.TryAdd(name, name);
            }
            return options;
        }

        /// <summary>
        /// The replacing options a file sets: every entry that
        /// contributes tokens (a <c>false</c> switch or an empty array sets nothing, so it
        /// cannot beat an earlier file's value).
        /// </summary>
        private static HashSet<string> OptionsSetBy(LoadedConfig file)
        {
            var options = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (JsonProperty property in file.Document.RootElement.EnumerateObject())
            {
                if (ReservedKeys.Contains(property.Name) || !EmitsTokens(property.Value))
                    continue;
                string flag = NormalizeFlag(file.FullPath, property.Name);
                if (!AccumulatingFlags.Contains(flag))
                    options.Add(flag);
            }
            return options;
        }

        /// <summary>Every option a file sets, accumulating ones included (a feature switch's other side may be one).</summary>
        private static HashSet<string> FlagsSetBy(LoadedConfig file)
        {
            var options = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (JsonProperty property in file.Document.RootElement.EnumerateObject())
            {
                if (!ReservedKeys.Contains(property.Name) && EmitsTokens(property.Value))
                    options.Add(NormalizeFlag(file.FullPath, property.Name));
            }
            return options;
        }

        // A false/null switch or an empty array contributes no tokens, so it neither sets
        // an option nor is worth a line when it is dropped.
        private static bool EmitsTokens(JsonElement value) => value.ValueKind switch
        {
            JsonValueKind.False or JsonValueKind.Null => false,
            JsonValueKind.Array => value.GetArrayLength() > 0,
            _ => true,
        };

        private static bool NamesADownload(JsonElement value)
        {
            if (value.ValueKind == JsonValueKind.Object)
                return true;
            if (value.ValueKind != JsonValueKind.Array)
                return false;
            foreach (JsonElement element in value.EnumerateArray())
            {
                if (element.ValueKind == JsonValueKind.Object)
                    return true;
            }
            return false;
        }

        /// <summary>One parsed <c>--config</c> file, validated but not yet expanded.</summary>
        private sealed record LoadedConfig(string FullPath, string? Directory, JsonDocument Document);

        private sealed class ExpandContext
        {
            // Option -> the spelling the command line used. Null outside Expand
            // (ResolveFileEntry resolves one entry and overrides nothing).
            private readonly Dictionary<string, string>? _commandLineOptions;
            // Per file, in --config order: the path, the replacing options it sets, and every option it sets.
            private readonly List<(string Path, HashSet<string> Options, HashSet<string> All)> _files = new();
            // Option -> what beat its entries from the other side of a feature switch (FeatureSwitches).
            private readonly Dictionary<string, string> _switchedBy = new(StringComparer.OrdinalIgnoreCase);
            // Option -> the entries dropped for it, in the order they were met.
            private readonly Dictionary<string, List<(string Path, bool Download)>> _dropped =
                new(StringComparer.OrdinalIgnoreCase);
            private readonly List<string> _droppedOrder = new();

            public ExpandContext(TextWriter log, bool interactiveProgress, Dictionary<string, string>? commandLineOptions = null)
            {
                Log = log;
                InteractiveProgress = interactiveProgress;
                _commandLineOptions = commandLineOptions;
            }

            public TextWriter Log { get; }
            public bool InteractiveProgress { get; }

            /// <summary>The no-download preview pass: file entries resolve to their local
            /// paths, and missing ones are recorded in <see cref="Pending"/> instead of fetched.</summary>
            public bool Preview { get; init; }

            /// <summary>The full paths the real pass would download, in the order met (preview only).</summary>
            public List<string> Pending { get; } = new();

            public void AddFileOptions(string path, HashSet<string> options, HashSet<string> all) => _files.Add((path, options, all));

            /// <summary>
            /// True when the entry for <paramref name="flag"/> in file <paramref name="fileIndex"/>
            /// does not win: the real command line sets the replacing option itself, or a
            /// later file sets it again. Such an entry must be neither emitted nor resolved:
            /// another value wins anyway, and resolving the entry could download a file
            /// nothing will load.
            /// </summary>
            public bool IsOverridden(string flag, int fileIndex) => IsOverridden(flag, fileIndex, out _);

            /// <summary>
            /// <see cref="IsOverridden(string, int)"/>, also true when the winning source sets the other side of a
            /// feature switch (<see cref="FeatureSwitches"/>); <paramref name="switchedBy"/> then says what it set, where.
            /// </summary>
            public bool IsOverridden(string flag, int fileIndex, out string? switchedBy)
            {
                switchedBy = null;
                if (_commandLineOptions == null)
                    return false;
                foreach (string opposite in OppositesOf(flag))
                {
                    if (_commandLineOptions.TryGetValue(opposite, out string? typed))
                    {
                        switchedBy = typed + " is set on the command line";
                        return true;
                    }
                }
                for (int f = _files.Count - 1; f > fileIndex; f--)
                {
                    foreach (string opposite in OppositesOf(flag))
                    {
                        if (_files[f].All.Contains(opposite))
                        {
                            switchedBy = $"the later '{Path.GetFileName(_files[f].Path)}' sets {opposite}";
                            return true;
                        }
                    }
                }
                if (AccumulatingFlags.Contains(flag))
                    return false;
                if (_commandLineOptions.ContainsKey(flag))
                    return true;
                for (int f = fileIndex + 1; f < _files.Count; f++)
                {
                    if (_files[f].Options.Contains(flag))
                        return true;
                }
                return false;
            }

            /// <summary>Remember a dropped entry for <see cref="ReportOverrides"/>.</summary>
            public void RecordOverride(string configPath, string flag, JsonElement value, string? switchedBy = null)
            {
                if (!EmitsTokens(value))
                    return;
                if (switchedBy != null)
                    _switchedBy.TryAdd(flag, switchedBy);
                if (!_dropped.TryGetValue(flag, out var entries))
                {
                    entries = new List<(string Path, bool Download)>();
                    _dropped[flag] = entries;
                    _droppedOrder.Add(flag);
                }
                entries.Add((configPath, NamesADownload(value)));
            }

            /// <summary>
            /// One line per option whose file entries were dropped: which value wins, which
            /// files lost, and every download entry that was skipped with them.
            /// </summary>
            public void ReportOverrides()
            {
                foreach (string option in _droppedOrder)
                {
                    List<(string Path, bool Download)> entries = _dropped[option];
                    string losers = Quoted(entries.Select(e => e.Path));
                    string[] downloads = entries.Where(e => e.Download).Select(e => e.Path).ToArray();
                    string skipped = downloads.Length == 0
                        ? string.Empty
                        : downloads.Length == entries.Count && entries.Count == 1
                            ? "; its download entry is skipped, so nothing is fetched for it"
                            : $"; the download entry in {Quoted(downloads)} is skipped, so nothing is fetched for it";
                    string valueFrom = entries.Count == 1 ? "the value from " + losers + " is" : "the values from " + losers + " are";

                    if (_switchedBy.TryGetValue(option, out string? switchedBy))
                    {
                        string from = entries.Count == 1 ? losers : "each of " + losers;
                        Log.WriteLine($"[config] {switchedBy}, so {option.ToLowerInvariant()} from {from} is ignored{skipped}.");
                    }
                    else if (_commandLineOptions != null && _commandLineOptions.TryGetValue(option, out string? typed))
                    {
                        Log.WriteLine(
                            $"[config] {typed} is set on the command line, so {valueFrom} ignored and the " +
                            $"command-line value is used instead{skipped}.");
                    }
                    else
                    {
                        string winner = Path.GetFileName(_files.Last(f => f.Options.Contains(option)).Path);
                        Log.WriteLine(
                            $"[config] {option.ToLowerInvariant()} is set again by the later '{winner}', so " +
                            $"{valueFrom} ignored and '{winner}' wins{skipped}.");
                    }
                }
            }

            private static string Quoted(IEnumerable<string> paths)
            {
                string[] names = paths.Select(p => "'" + Path.GetFileName(p) + "'").Distinct().ToArray();
                return names.Length switch
                {
                    1 => names[0],
                    2 => names[0] + " and " + names[1],
                    _ => string.Join(", ", names, 0, names.Length - 1) + " and " + names[^1],
                };
            }
        }

        private static LoadedConfig LoadConfig(string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                throw new ArgumentException($"Empty value for option '{ConfigFlag}'. Expected a path to a JSON configuration file.");

            string fullPath = Path.GetFullPath(path);
            if (!File.Exists(fullPath))
                throw new FileNotFoundException($"Configuration file not found: {fullPath}", fullPath);

            string json = File.ReadAllText(fullPath);

            JsonDocument document;
            try
            {
                document = JsonDocument.Parse(json, ParseOptions);
            }
            catch (JsonException ex)
            {
                throw new ArgumentException($"Configuration file '{fullPath}' is not valid JSON: {ex.Message}", ex);
            }

            try
            {
                JsonElement root = document.RootElement;
                if (root.ValueKind != JsonValueKind.Object)
                    throw new ArgumentException($"Configuration file '{fullPath}' must contain a JSON object at its root, but found {root.ValueKind}.");

                // Availability belongs to the whole preset, not to an option that can
                // lose an override. All configs are loaded before ExpandFile resolves
                // anything, so even an unavailable later file prevents earlier downloads.
                foreach (JsonProperty property in root.EnumerateObject())
                {
                    if (!property.Name.Equals("$unavailable", StringComparison.OrdinalIgnoreCase))
                        continue;
                    if (property.Value.ValueKind != JsonValueKind.String ||
                        string.IsNullOrWhiteSpace(property.Value.GetString()))
                        throw new ArgumentException(
                            $"Configuration file '{fullPath}': '$unavailable' must be a nonempty string explaining why the preset cannot run.");
                    throw new NotSupportedException(
                        $"Configuration file '{fullPath}' is unavailable: {property.Value.GetString()} " +
                        "Startup stopped before downloading any model files.");
                }

                // A removed option is refused by name before any value is resolved: the
                // same key's download spec would otherwise fetch a file nothing can use,
                // and a `false` value (which expands to nothing) would hide the key from
                // the hosts' own check entirely.
                foreach (JsonProperty property in root.EnumerateObject())
                {
                    if (!ReservedKeys.Contains(property.Name) && RemovedCliFlags.Describe(property.Name) is { } removed)
                        throw new ArgumentException($"Configuration file '{fullPath}': {removed}");
                }
            }
            catch
            {
                document.Dispose();
                throw;
            }

            return new LoadedConfig(fullPath, Path.GetDirectoryName(fullPath), document);
        }

        private static void ExpandFile(LoadedConfig file, int fileIndex, List<string> output, ExpandContext context)
        {
            JsonElement root = file.Document.RootElement;
            var variables = VariableResolver.FromConfig(file.FullPath, root);

            foreach (JsonProperty property in root.EnumerateObject())
            {
                if (ReservedKeys.Contains(property.Name))
                    continue;
                AppendProperty(file.FullPath, file.Directory, fileIndex, variables, property.Name, property.Value, output, context);
            }
        }

        private static void AppendProperty(
            string configPath,
            string? configDirectory,
            int fileIndex,
            VariableResolver variables,
            string key,
            JsonElement value,
            List<string> output,
            ExpandContext context)
        {
            string flag = NormalizeFlag(configPath, key);

            // Another value wins anyway (the command line's, or a later file's), so leave
            // the entry out -- and above all do not resolve it: a download spec would fetch
            // a file nothing loads (--mmproj none beside a config that names a
            // multi-gigabyte vision shard).
            if (context.IsOverridden(flag, fileIndex, out string? switchedBy))
            {
                context.RecordOverride(configPath, flag, value, switchedBy);
                return;
            }

            switch (value.ValueKind)
            {
                case JsonValueKind.True:
                    // Boolean switch (e.g. "think": true -> --think).
                    output.Add(flag);
                    break;

                case JsonValueKind.False:
                case JsonValueKind.Null:
                    // A disabled/absent switch contributes nothing. To turn an
                    // option off, name its explicit negation flag instead
                    // (e.g. "no-continuous-batching": true).
                    break;

                case JsonValueKind.String:
                    output.Add(flag);
                    output.Add(variables.Substitute(value.GetString()!));
                    break;

                case JsonValueKind.Number:
                    output.Add(flag);
                    output.Add(value.GetRawText());
                    break;

                case JsonValueKind.Object:
                    // Downloadable-file spec: { "path": ..., "urls": [...] }.
                    if (ResolveDownloadSpec(configPath, configDirectory, variables, key, value, context) is { } path)
                    {
                        output.Add(flag);
                        output.Add(path);
                    }
                    break;

                case JsonValueKind.Array:
                    // A strength or config binds to the one --lora before it; an array would emit
                    // them all after the last --lora, and all but the last would be lost.
                    if (string.Equals(flag, LoraCliFlags.ScaleFlag, StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(flag, LoraCliFlags.ConfigFlag, StringComparison.OrdinalIgnoreCase))
                        throw new ArgumentException(
                            $"Configuration file '{configPath}': \"{key}\" binds to the one --lora before it and cannot be an array. " +
                            "Stack LoRAs with plug-in .json files that carry their own \"scale\", or give each --lora its own --lora-scale on the command line.");
                    foreach (JsonElement element in value.EnumerateArray())
                        AppendArrayElement(configPath, configDirectory, variables, key, flag, element, output, context);
                    break;

                default:
                    throw new ArgumentException(
                        $"Configuration file '{configPath}' option '{key}' has unsupported value type {value.ValueKind}.");
            }
        }

        private static void AppendArrayElement(
            string configPath,
            string? configDirectory,
            VariableResolver variables,
            string key,
            string flag,
            JsonElement element,
            List<string> output,
            ExpandContext context)
        {
            switch (element.ValueKind)
            {
                case JsonValueKind.String:
                    output.Add(flag);
                    output.Add(variables.Substitute(element.GetString()!));
                    break;
                case JsonValueKind.Number:
                    output.Add(flag);
                    output.Add(element.GetRawText());
                    break;
                case JsonValueKind.Object:
                    if (ResolveDownloadSpec(configPath, configDirectory, variables, key, element, context) is { } path)
                    {
                        output.Add(flag);
                        output.Add(path);
                    }
                    break;
                default:
                    throw new ArgumentException(
                        $"Configuration file '{configPath}' option '{key}' has an array element of type {element.ValueKind}; only strings, numbers, and download objects are supported in arrays.");
            }
        }

        /// <summary>
        /// Resolve the file entry <paramref name="key"/> of another JSON document that follows
        /// this class's conventions (a LoRA plug-in config, say): <c>"variables"</c> and
        /// <c>${name}</c> substitution, paths relative to the document, and a download spec
        /// object fetched (and hash-checked) when the file is missing. A plain string is a path.
        /// Returns null when the entry is absent or its optional file is unavailable.
        /// </summary>
        /// <exception cref="ArgumentException">The document or the entry is malformed.</exception>
        /// <exception cref="FileNotFoundException">The file is missing and no URL names it.</exception>
        /// <exception cref="IOException">No URL could supply the file.</exception>
        public static string? ResolveFileEntry(string documentPath, string key) =>
            ResolveFileEntry(documentPath, key, download: true);

        /// <summary>
        /// The local path of the file entry <paramref name="key"/> of a document that follows
        /// this class's conventions, as <see cref="ResolveFileEntry(string, string)"/> resolves it
        /// (variables substituted, relative to the document), without checking that the file
        /// exists and without ever downloading it. Returns null when the document has no such key.
        /// </summary>
        /// <exception cref="ArgumentException">The document or the entry is malformed.</exception>
        public static string? ResolveFileEntryPath(string documentPath, string key) =>
            ResolveFileEntry(documentPath, key, download: false);

        private static string? ResolveFileEntry(string documentPath, string key, bool download)
        {
            string fullPath = Path.GetFullPath(documentPath);
            JsonDocument document;
            try
            {
                document = JsonDocument.Parse(File.ReadAllText(fullPath), ParseOptions);
            }
            catch (JsonException ex)
            {
                throw new ArgumentException($"'{fullPath}' is not valid JSON: {ex.Message}", ex);
            }
            using (document)
            {
                JsonElement root = document.RootElement;
                if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty(key, out JsonElement entry))
                    return null;
                var variables = VariableResolver.FromConfig(fullPath, root);
                string? directory = Path.GetDirectoryName(fullPath);
                if (entry.ValueKind == JsonValueKind.Object && !download)
                {
                    var entryFiles = new List<DownloadFile>();
                    CollectDownloadFiles(fullPath, directory, variables, key, entry, entryFiles);
                    return entryFiles[0].Path;
                }
                if (entry.ValueKind == JsonValueKind.Object)
                    return ResolveDownloadSpec(fullPath, directory, variables, key, entry,
                        new ExpandContext(Console.Error, interactiveProgress: !Console.IsErrorRedirected));
                if (entry.ValueKind != JsonValueKind.String)
                    throw new ArgumentException($"'{fullPath}': \"{key}\" must be a path or a download object.");
                string raw = variables.Substitute(entry.GetString()!);
                return Path.IsPathRooted(raw) ? Path.GetFullPath(raw) : Path.GetFullPath(Path.Combine(directory ?? ".", raw));
            }
        }

        /// <summary>
        /// Resolve a <c>{ "path": ..., "url"|"urls": ..., "sha256": ..., "optional": ... }</c> object
        /// into a concrete local path, downloading the file from the first working
        /// URL when it is not already present. Relative paths resolve against the
        /// config file's directory so a config and its models can travel together.
        /// An optional file is skipped if it has no source or every source fails.
        /// </summary>
        private static string? ResolveDownloadSpec(
            string configPath,
            string? configDirectory,
            VariableResolver variables,
            string key,
            JsonElement spec,
            ExpandContext context)
        {
            // Parse the whole group before starting a potentially large transfer. A cached
            // first shard must still resolve its remaining shards, and overriding the option
            // must skip this entire group (AppendProperty handles that before resolution).
            var files = new List<DownloadFile>();
            CollectDownloadFiles(configPath, configDirectory, variables, key, spec, files);
            foreach (DownloadFile file in files)
            {
                if (File.Exists(file.Path))
                {
                    if (!context.Preview)
                        context.Log.WriteLine($"[model-download] {file.Key}: using cached file at {file.Path}");
                    continue;
                }

                if (file.Urls.Count == 0 && !file.Optional)
                    throw new FileNotFoundException(
                        $"Configuration file '{configPath}' option '{file.Key}' path not found and no download URL was provided: {file.Path}",
                        file.Path);

                if (file.Urls.Count == 0)
                {
                    context.Log.WriteLine($"[model-download] {file.Key}: optional file is missing and has no download URL; continuing without it");
                    continue;
                }

                if (context.Preview)
                {
                    // The preview never fetches: the real pass downloads it if the host's
                    // check lets startup continue.
                    context.Pending.Add(file.Path);
                    continue;
                }

                context.Log.WriteLine($"[model-download] {file.Key}: '{file.Path}' not found locally; attempting download from {file.Urls.Count} source(s)");
                try
                {
                    ModelDownloader.Download(file.Path, file.Urls, file.Sha256, file.Key, context.Log, context.InteractiveProgress);
                }
                catch (IOException ex) when (file.Optional)
                {
                    context.Log.WriteLine($"[model-download] {file.Key}: optional download unavailable; continuing without it ({ex.Message})");
                }
            }
            DownloadFile primary = files[0];
            return primary.Optional && !File.Exists(primary.Path) && (!context.Preview || primary.Urls.Count == 0)
                ? null : primary.Path;
        }

        private sealed record DownloadFile(string Key, string Path, List<string> Urls, string? Sha256, bool Optional);

        private static void CollectDownloadFiles(
            string configPath,
            string? configDirectory,
            VariableResolver variables,
            string key,
            JsonElement spec,
            List<DownloadFile> files)
        {
            if (!spec.TryGetProperty("path", out JsonElement pathElement) || pathElement.ValueKind != JsonValueKind.String)
                throw new ArgumentException(
                    $"Configuration file '{configPath}' option '{key}' is an object but has no string \"path\" field. " +
                    "A downloadable-file entry looks like {{ \"path\": \"...\", \"urls\": [ \"...\" ] }}.");

            string rawPath = variables.Substitute(pathElement.GetString()!);
            string localPath = Path.IsPathRooted(rawPath)
                ? Path.GetFullPath(rawPath)
                : Path.GetFullPath(Path.Combine(configDirectory ?? Directory.GetCurrentDirectory(), rawPath));

            var urls = ReadUrls(configPath, variables, key, spec);
            string? sha256 = spec.TryGetProperty("sha256", out JsonElement shaElement) && shaElement.ValueKind == JsonValueKind.String
                ? shaElement.GetString()
                : null;
            bool optional = false;
            if (spec.TryGetProperty("optional", out JsonElement optionalElement))
            {
                if (optionalElement.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                    throw new ArgumentException($"Configuration file '{configPath}' option '{key}' has an \"optional\" field that is not a boolean.");
                optional = optionalElement.GetBoolean();
            }

            files.Add(new DownloadFile(key, localPath, urls, sha256, optional));

            if (!spec.TryGetProperty("files", out JsonElement additionalFiles))
                return;
            if (additionalFiles.ValueKind != JsonValueKind.Array)
                throw new ArgumentException(
                    $"Configuration file '{configPath}' option '{key}' has a \"files\" field that is not an array.");
            int index = 0;
            foreach (JsonElement additionalFile in additionalFiles.EnumerateArray())
            {
                if (additionalFile.ValueKind != JsonValueKind.Object)
                    throw new ArgumentException(
                        $"Configuration file '{configPath}' option '{key}' has a non-object entry in \"files\" at index {index}.");
                CollectDownloadFiles(configPath, configDirectory, variables, $"{key}.files[{index}]", additionalFile, files);
                index++;
            }
        }

        private static List<string> ReadUrls(string configPath, VariableResolver variables, string key, JsonElement spec)
        {
            var urls = new List<string>();

            if (spec.TryGetProperty("urls", out JsonElement urlsElement))
            {
                if (urlsElement.ValueKind != JsonValueKind.Array)
                    throw new ArgumentException($"Configuration file '{configPath}' option '{key}' has a \"urls\" field that is not an array.");
                foreach (JsonElement urlElement in urlsElement.EnumerateArray())
                {
                    if (urlElement.ValueKind != JsonValueKind.String)
                        throw new ArgumentException($"Configuration file '{configPath}' option '{key}' has a non-string entry in \"urls\".");
                    urls.Add(variables.Substitute(urlElement.GetString()!));
                }
            }

            if (spec.TryGetProperty("url", out JsonElement singleUrl))
            {
                if (singleUrl.ValueKind != JsonValueKind.String)
                    throw new ArgumentException($"Configuration file '{configPath}' option '{key}' has a \"url\" field that is not a string.");
                urls.Add(variables.Substitute(singleUrl.GetString()!));
            }

            return urls;
        }

        private static string NormalizeFlag(string configPath, string key)
        {
            if (string.IsNullOrWhiteSpace(key))
                throw new ArgumentException($"Configuration file '{configPath}' contains an empty option name.");

            string trimmed = key.Trim();
            return trimmed.StartsWith("--", StringComparison.Ordinal) ? trimmed : "--" + trimmed;
        }

        /// <summary>
        /// Resolves <c>${name}</c> references in string values against the config's
        /// <c>"variables"</c> object, falling back to environment variables, and
        /// supports variables that reference other variables (with cycle detection).
        /// </summary>
        private sealed class VariableResolver
        {
            private readonly string _configPath;
            private readonly Dictionary<string, string> _raw;       // as written in the file (may contain ${...})
            private readonly Dictionary<string, string> _resolved;  // fully expanded, memoised

            private VariableResolver(string configPath, Dictionary<string, string> raw)
            {
                _configPath = configPath;
                _raw = raw;
                _resolved = new Dictionary<string, string>(StringComparer.Ordinal);
            }

            public static VariableResolver FromConfig(string configPath, JsonElement root)
            {
                var raw = new Dictionary<string, string>(StringComparer.Ordinal);
                if (TryGetReserved(root, "variables", out JsonElement vars) || TryGetReserved(root, "vars", out vars))
                {
                    if (vars.ValueKind != JsonValueKind.Object)
                        throw new ArgumentException($"Configuration file '{configPath}' \"variables\" must be a JSON object.");
                    foreach (JsonProperty v in vars.EnumerateObject())
                    {
                        if (v.Name.Equals("appBaseDirectory", StringComparison.Ordinal))
                            throw new ArgumentException($"Configuration file '{configPath}' cannot override the reserved variable 'appBaseDirectory'.");
                        raw[v.Name] = v.Value.ValueKind switch
                        {
                            JsonValueKind.String => v.Value.GetString()!,
                            JsonValueKind.Number => v.Value.GetRawText(),
                            _ => throw new ArgumentException(
                                $"Configuration file '{configPath}' variable '{v.Name}' must be a string or number, but is {v.Value.ValueKind}."),
                        };
                    }
                }
                return new VariableResolver(configPath, raw);
            }

            public string Substitute(string input)
            {
                if (string.IsNullOrEmpty(input) || input.IndexOf("${", StringComparison.Ordinal) < 0)
                    return input;
                return Substitute(input, new HashSet<string>(StringComparer.Ordinal));
            }

            /// <summary>
            /// Replace every <c>${name}</c> / <c>${name:-fallback}</c> in
            /// <paramref name="input"/>.
            ///
            /// The fallback form exists for portability. A config that hard-codes a
            /// model root cannot be shipped: <c>C:/models/x.gguf</c> is not rooted on
            /// Linux or macOS (<see cref="Path.IsPathRooted"/> knows nothing about
            /// drive letters there), so it is treated as RELATIVE and silently glued
            /// onto the config's directory. Writing
            /// <c>${TENSORSHARP_MODELS:-../models}</c> instead gives one file that
            /// works unmodified everywhere: a path relative to the config by default,
            /// overridden by one environment variable when the models live elsewhere.
            /// </summary>
            private string Substitute(string input, HashSet<string> visiting)
            {
                return VariablePattern.Replace(input, match =>
                {
                    string name = match.Groups[1].Value;
                    if (TryResolve(name, visiting, out string? value))
                        return value!;
                    if (match.Groups[2].Success)
                        return Substitute(match.Groups[2].Value, visiting);
                    throw new ArgumentException(
                        $"Configuration file '{_configPath}' references undefined variable '${{{name}}}' " +
                        "(not found among \"variables\" or environment variables). Give it a default with " +
                        $"'${{{name}:-some/value}}' if it should be optional.");
                });
            }

            private bool TryResolve(string name, HashSet<string> visiting, out string? value)
            {
                if (name.Equals("appBaseDirectory", StringComparison.Ordinal))
                {
                    value = AppContext.BaseDirectory;
                    return true;
                }
                if (_resolved.TryGetValue(name, out string? cached))
                {
                    value = cached;
                    return true;
                }

                if (_raw.TryGetValue(name, out string? rawValue))
                {
                    if (!visiting.Add(name))
                        throw new ArgumentException($"Configuration file '{_configPath}' has a cyclic variable reference involving '{name}'.");
                    string result = Substitute(rawValue, visiting);
                    visiting.Remove(name);
                    _resolved[name] = result;
                    value = result;
                    return true;
                }

                // An environment variable that exists but is empty counts as unset, so
                // `set TENSORSHARP_MODELS=` falls back rather than resolving to "".
                string? env = Environment.GetEnvironmentVariable(name);
                if (!string.IsNullOrEmpty(env))
                {
                    _resolved[name] = env;
                    value = env;
                    return true;
                }

                value = null;
                return false;
            }

            private static bool TryGetReserved(JsonElement root, string name, out JsonElement value)
            {
                foreach (JsonProperty p in root.EnumerateObject())
                {
                    if (string.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase))
                    {
                        value = p.Value;
                        return true;
                    }
                }
                value = default;
                return false;
            }
        }
    }

    /// <summary>
    /// What <see cref="ConfigFileArgs.Expand(string[], Action{ConfigExpansionPreview})"/> will
    /// produce, computed before anything is downloaded, so a host can refuse a contradictory
    /// command line (a locked sampling flag beside a LoRA plug-in, say) without first fetching
    /// tens of gigabytes of model files.
    /// </summary>
    public sealed class ConfigExpansionPreview
    {
        private readonly HashSet<string> _pending;

        internal ConfigExpansionPreview(IReadOnlyList<string> tokens, IEnumerable<string> pendingDownloads)
        {
            Tokens = tokens.ToArray();
            // macOS and Windows file systems are case-insensitive by default; Linux is not.
            _pending = new HashSet<string>(
                pendingDownloads.Select(p => Path.GetFullPath(p)),
                OperatingSystem.IsWindows() || OperatingSystem.IsMacOS() || OperatingSystem.IsMacCatalyst() || OperatingSystem.IsIOS()
                    ? StringComparer.OrdinalIgnoreCase
                    : StringComparer.Ordinal);
            PendingDownloads = _pending.ToArray();
        }

        /// <summary>The merged tokens exactly as the expansion will return them, with every file
        /// entry as its local path (downloaded or not).</summary>
        public IReadOnlyList<string> Tokens { get; }

        /// <summary>The full paths of the files the real expansion would download.</summary>
        public IReadOnlyCollection<string> PendingDownloads { get; }

        /// <summary>True when <paramref name="path"/> names a file the real expansion would
        /// download, so a check that reads files must skip it rather than call it missing.</summary>
        public bool IsPending(string path) =>
            !string.IsNullOrWhiteSpace(path) && _pending.Contains(Path.GetFullPath(path));
    }
}
