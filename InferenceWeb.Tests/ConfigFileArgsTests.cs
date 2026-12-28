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
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

/// <summary>
/// Verifies the JSON configuration-file layer shared by the CLI and the server:
/// <see cref="ConfigFileArgs.Expand"/> translates a <c>--config &lt;file&gt;</c>
/// into argv tokens, splices them ahead of the real command line so command-line
/// options win, and reports malformed input clearly. A few cases go end-to-end
/// through <see cref="ServerOptionsBuilder.Build"/> to confirm the merged args
/// parse and that override precedence holds through the real option parser.
/// </summary>
public class ConfigFileArgsTests : IDisposable
{
    private readonly string _dir;

    public ConfigFileArgsTests()
    {
        _dir = Path.Combine(Path.GetTempPath(), "ts-configfile-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    private string WriteConfig(string json, string name = "config.json")
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllText(path, json);
        return path;
    }

    // ---- video companion keys ------------------------------------------------
    // Config keys ARE CLI flags (NormalizeFlag just prefixes '--'), so the spellings
    // removed from the command line are refused as keys too, naming the survivor.

    [Theory]
    [InlineData("wan-vae", "--video-vae")]
    [InlineData("wan-te", "--video-text-encoder")]
    [InlineData("wan-dit2", "--video-dit2")]
    [InlineData("video-te", "--video-text-encoder")]
    public void Expand_RemovedVideoCompanionKey_NamesTheSurvivingOption(string key, string survivor)
    {
        string cfg = WriteConfig($$"""
        { "model": "wan.gguf", {{JsonQuote(key)}}: "companion.safetensors" }
        """);

        var ex = Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", cfg }));

        Assert.Contains($"--{key} was removed:", ex.Message, StringComparison.Ordinal);
        Assert.Contains($"Use {survivor} instead.", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_GenericVideoCompanionKeys_ExpandToFlags()
    {
        string cfg = WriteConfig("""
        {
          "model": "wan.gguf",
          "video-vae": "vae.safetensors",
          "video-text-encoder": "umt5.gguf",
          "video-dit2": "low_noise.gguf",
          "audio-vae": "audio_vae.safetensors"
        }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });

        Assert.Contains("--video-vae", result);
        Assert.Contains("--video-text-encoder", result);
        Assert.Contains("--video-dit2", result);
        Assert.Contains("--audio-vae", result);
    }

    // ---- every shipped config uses options accepted by BOTH hosts ------------
    // An explicitly unavailable preset is refused before option expansion; its
    // readiness metadata is not a host option.
    // config/README.md promises "Every file works with both hosts (only
    // host-recognized keys are used)". That promise has teeth on the server: an
    // unrecognized flag is not ignored there, it refuses to start. Config keys ARE
    // flags, so a CLI-only key in a shipped preset is a startup failure for every
    // server user of that file -- which is how minimax-h3-fl2va.json shipped with
    // "diffusion-steps" and "cfg" (the server spells steps --video-steps, and takes
    // no --cfg at all).
    //
    // Keep this set in step with the flags ServerOptionsBuilder actually reads. A
    // new server flag used by a new config has to be added here too; that is the
    // point -- the addition is where you notice whether the CLI spells it the same.
    private static readonly HashSet<string> ServerRecognizedConfigKeys = new(StringComparer.OrdinalIgnoreCase)
    {
        "model", "mmproj", "backend", "max-tokens", "max-context", "host", "port", "urls", "no-webui",
        "embeddings", "embedding-threads", "embedding-context-size",
        "no-prefix-cache",
        // PrefixCacheIsolationOption.Flag: server-only.
        "prefix-cache-isolation",
        // Consumed by TelemetryCliFlags in Program.cs before ServerOptionsBuilder runs.
        "otel-endpoint",
        "temperature", "top-k", "top-p", "min-p", "seed", "stop", "sampling-precedence",
        "repeat-penalty", "repeat-last-n", "presence-penalty", "frequency-penalty",
        "continuous-batching", "no-continuous-batching",
        "prefill-chunk-size", "kv-cache-dtype", "gpu-device", "tp", "tp-node-id", "tp-peers",
        "redis-url",
        "cpu-moe", "n-cpu-moe", "cpu-moe-threads",
        "spec", "no-spec", "spec-type", "spec-draft", "spec-pmin", "draft-model",
        "qwen-image-vae", "qwen-image-vl", "qwen-image-mmproj",
        // Which Qwen-Image-2.1 checkpoint the GGUF holds (QwenImageVariantFlag), same spelling on the CLI.
        "qwen-image-variant",
        "video-vae", "video-text-encoder", "video-dit2", "audio-vae", "video-upscaler", "video-diffusion-vae",
        "video-width", "video-height", "video-steps", "video-mode", "video-frames", "fps",
        "width", "height",
        // Qwen-Image-2.1 LoRA plug-ins (LoraCliFlags.Flags): applied by the companion
        // pass and let through the unknown-option trap, spelled the same by the CLI.
        "lora", "lora-scale", "lora-config",
        // Text-model LoRA directory (TextLoraHostOptions): server-only.
        "loras-dir",
        // ContextCompactionOptions.Flag and McpConfig.Flag: server-only.
        "context-compaction", "mcp-config",
        "upload-max-mb", "upload-quota-mb", "upload-ttl-hours",
        "skills-dir", "skill", "list-skills", "no-skills", "skills-no-discovery",
        "skills-allow-exec", "skills-max-rounds", "skills-sandbox", "skills-allow-network",
        // Code execution. The server reads these because Program.cs strips them with
        // CodeExecOptions.Parse and ServerOptionsBuilder consumes CodeExecOptions'
        // SwitchFlags/ValueFlags before the unknown-argument trap, so a config may
        // carry them -- but nothing here knew that until config/agent-*.json needed
        // it. Both hosts share the one table in CodeExecOptions, so the CLI spells
        // every one of these the same way.
        "code-exec", "code-exec-allow-install", "code-exec-allow-network", "code-exec-unconfined",
        "code-exec-timeout", "code-exec-temperature", "code-exec-install-domains",
        "code-exec-install-index", "code-exec-shell", "code-exec-packages", "code-exec-max-output",
        // Sub-agents: ServerOptionsBuilder reads it for MultiAgentOptions and lets it
        // past the unknown-option trap. The CLI has no sub-agents and drops it.
        "agents-allow-worker-tools",
    };

    [Fact]
    public void ShippedConfigs_UseOnlyKeysTheServerAccepts()
    {
        string repoRoot = FindRepoRoot();
        if (repoRoot is null) return;   // running outside a source checkout
        string configDir = Path.Combine(repoRoot, "config");
        if (!Directory.Exists(configDir)) return;

        foreach (string path in Directory.GetFiles(configDir, "*.json"))
        {
            foreach (string key in TopLevelOptionKeys(path))
            {
                Assert.True(
                    ServerRecognizedConfigKeys.Contains(key),
                    $"config/{Path.GetFileName(path)}: option {Quote(key)} is not read by the server, "
                    + $"so --config on the server would fail with \"Unknown option '--{key}'\".");
            }
        }
    }

    // The FL2VA checkpoint's keyframe modes keep the keyframe's framing, so the canvas
    // decides how many pixels its faces get. A size in this preset pins every mode,
    // keyframes included, at that size: it shipped as 640x384, where a full-body photo's
    // face is about 60 px and the video VAE alone smears it. Leaving the size out lets
    // a keyframe size the canvas by MiniMax's 768p recipe.
    [Fact]
    public void TheFl2vaPresetLeavesTheCanvasToTheKeyframe()
    {
        string repoRoot = FindRepoRoot();
        if (repoRoot is null) return;   // running outside a source checkout
        string path = Path.Combine(repoRoot, "config", "minimax-h3-fl2va.json");
        Assert.True(File.Exists(path), path);
        var keys = TopLevelOptionKeys(path).ToList();
        foreach (string pinned in new[] { "width", "height", "video-width", "video-height" })
            Assert.DoesNotContain(pinned, keys);
    }

    // A file entry that names no URL cannot self-provision: on a machine without the
    // file the run stops at "path not found and no download URL was provided". The
    // shape matters as much as the presence -- an entry is understood only when its
    // source sits under "url"/"urls", and ConfigFileArgs silently ignores any other
    // field. minimax-h3-fl2va.json shipped naming its sources "repo"/"file": valid
    // JSON, obvious intent, and nothing downloaded.
    [Fact]
    public void ShippedConfigs_FileEntries_NameADownloadSource()
    {
        string repoRoot = FindRepoRoot();
        if (repoRoot is null) return;
        string configDir = Path.Combine(repoRoot, "config");
        if (!Directory.Exists(configDir)) return;

        var understood = new HashSet<string>(StringComparer.Ordinal) { "path", "url", "urls", "sha256", "optional", "files" };

        foreach (string path in Directory.GetFiles(configDir, "*.json"))
        {
            using JsonDocument doc = ParseConfig(path);
            foreach (JsonProperty option in doc.RootElement.EnumerateObject())
            {
                if (option.Value.ValueKind != JsonValueKind.Object) continue;
                if (IsReserved(option.Name)) continue;

                foreach ((string key, JsonElement entry) in DownloadEntries(option.Name, option.Value))
                {
                    string where = $"config/{Path.GetFileName(path)} option {Quote(key)}";
                    foreach (JsonProperty field in entry.EnumerateObject())
                    {
                        Assert.True(
                            understood.Contains(field.Name),
                            $"{where} has field {Quote(field.Name)}, which ConfigFileArgs does not read "
                            + "-- a download entry is { path, urls[, sha256, optional, files] }.");
                    }

                    Assert.True(
                        entry.TryGetProperty("urls", out _) || entry.TryGetProperty("url", out _),
                        $"{where} names no urls, so it cannot download on a machine that lacks the file.");
                }
            }
        }
    }

    [Fact]
    public void MiniMaxH3Config_PreviewBothDenoisersAndTokenizerCompanionsWithoutDownloading()
    {
        string repoRoot = FindRepoRoot();
        if (repoRoot is null) return;
        string configDir = Path.Combine(repoRoot, "config");
        string configuredRoot = Environment.GetEnvironmentVariable("TENSORSHARP_MODELS");
        string modelRoot = string.IsNullOrWhiteSpace(configuredRoot)
            ? Path.Combine(repoRoot, "models")
            : Path.IsPathRooted(configuredRoot) ? configuredRoot : Path.Combine(configDir, configuredRoot);
        modelRoot = Path.GetFullPath(modelRoot);

        const string configName = "minimax-h3-fl2va.json";
        string config = Path.Combine(configDir, configName);
        Assert.True(File.Exists(config), config);
        ConfigExpansionPreview preview = null;
        var error = Assert.Throws<InvalidOperationException>(() =>
            ConfigFileArgs.Expand(["--config", config], TextWriter.Null, interactiveProgress: false, preflight: value =>
            {
                preview = value;
                throw new InvalidOperationException("Stop after the no-download preview.");
            }));
        Assert.Equal("Stop after the no-download preview.", error.Message);
        Assert.NotNull(preview);

        Assert.Contains("--model", preview.Tokens);
        Assert.Contains("--video-text-encoder", preview.Tokens);
        foreach (string name in new[]
                 {
                     "minimax_h3_fl2va_pruned-Q4_K.gguf", "minimax_h3_ref2va_pruned-Q4_K.gguf",
                     "vocab.json", "merges.txt", "tokenizer_config.json",
                 })
        {
            string localPath = Path.Combine(modelRoot, name);
            Assert.True(File.Exists(localPath) || preview.IsPending(localPath),
                $"{configName} must reuse or download {name} at {localPath}.");
        }
    }

    // The test above only sees entries that are already objects. A model file given as
    // a bare string path escapes it, and that is how fourteen configs shipped with no
    // source at all: fine on the machine that wrote them, "not found" everywhere else.
    // These are the options whose value is a model file to load.
    private static readonly HashSet<string> ModelFileConfigKeys = new(StringComparer.OrdinalIgnoreCase)
    {
        "model", "mmproj", "draft-model",
        "qwen-image-vae", "qwen-image-vl", "qwen-image-mmproj",
        "video-vae", "video-text-encoder", "video-dit2", "audio-vae", "video-upscaler", "video-diffusion-vae",
    };

    [Fact]
    public void ShippedConfigs_ModelFiles_AreDownloadEntries()
    {
        string repoRoot = FindRepoRoot();
        if (repoRoot is null) return;
        string configDir = Path.Combine(repoRoot, "config");
        if (!Directory.Exists(configDir)) return;

        foreach (string path in Directory.GetFiles(configDir, "*.json"))
        {
            using JsonDocument doc = ParseConfig(path);
            foreach (JsonProperty option in doc.RootElement.EnumerateObject())
            {
                if (!ModelFileConfigKeys.Contains(option.Name.TrimStart('-'))) continue;
                Assert.True(
                    option.Value.ValueKind == JsonValueKind.Object,
                    $"config/{Path.GetFileName(path)} option {Quote(option.Name)} is a bare path, so it cannot "
                    + "download on a machine that lacks the file -- write it as { \"path\", \"urls\", \"sha256\" }.");
            }
        }
    }

    // Every download entry is pinned twice over: its URLs name a full commit, so what
    // they serve cannot move under the config, and its sha256 proves the bytes that
    // arrive. A "resolve/main" URL is a moving target -- the next upload silently
    // changes what the config downloads, and a re-quantized file is a different model
    // -- and an unhashed entry trusts whatever the first working URL returns. Pin new
    // entries at the upstream head (a bare LFS-skipping clone gives each file's
    // sha256 without the rate-limited API).
    private static readonly Regex PinnedHuggingFaceUrl =
        new(@"^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/", RegexOptions.Compiled);

    private static readonly Regex Sha256Hex = new("^[0-9a-f]{64}$", RegexOptions.Compiled);

    // ConfigFileArgs' ${name} / ${name:-default} syntax. A default always stands in for
    // a name the file does not define, so the check never depends on this machine's
    // environment.
    private static readonly Regex VariableReference =
        new(@"\$\{([A-Za-z0-9_.\-]+)(?::-((?:[^{}]|\$\{[^{}]*\})*))?\}", RegexOptions.Compiled);

    [Fact]
    public void ShippedConfigs_Downloads_ArePinnedToACommitAndHashed()
    {
        string repoRoot = FindRepoRoot();
        if (repoRoot is null) return;
        string configDir = Path.Combine(repoRoot, "config");
        if (!Directory.Exists(configDir)) return;

        foreach (string path in Directory.GetFiles(configDir, "*.json"))
        {
            using JsonDocument doc = ParseConfig(path);
            var variables = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (JsonProperty option in doc.RootElement.EnumerateObject())
            {
                if ((option.Name.Equals("variables", StringComparison.OrdinalIgnoreCase)
                     || option.Name.Equals("vars", StringComparison.OrdinalIgnoreCase))
                    && option.Value.ValueKind == JsonValueKind.Object)
                {
                    foreach (JsonProperty variable in option.Value.EnumerateObject())
                        variables[variable.Name] = variable.Value.ToString();
                }
            }

            foreach (JsonProperty option in doc.RootElement.EnumerateObject())
            {
                if (option.Value.ValueKind != JsonValueKind.Object || IsReserved(option.Name)) continue;

                foreach ((string key, JsonElement entry) in DownloadEntries(option.Name, option.Value))
                {
                    string where = $"config/{Path.GetFileName(path)} option {Quote(key)}";
                    Assert.True(
                        entry.TryGetProperty("sha256", out JsonElement sha)
                        && sha.ValueKind == JsonValueKind.String
                        && Sha256Hex.IsMatch(sha.GetString()),
                        $"{where} has no lowercase-hex \"sha256\", so a download is trusted unchecked.");

                    foreach (string url in DownloadUrls(entry))
                    {
                        string resolved = ResolveVariables(url, variables);
                        Assert.True(
                            PinnedHuggingFaceUrl.IsMatch(resolved),
                            $"{where} downloads {resolved}, which is not pinned to a full commit "
                            + "(https://huggingface.co/<owner>/<repo>/resolve/<40-hex commit>/<file>).");
                    }
                }
            }
        }
    }

    private static IEnumerable<(string Key, JsonElement Entry)> DownloadEntries(string key, JsonElement entry)
    {
        Assert.Equal(JsonValueKind.Object, entry.ValueKind);
        yield return (key, entry);
        if (!entry.TryGetProperty("files", out JsonElement files)) yield break;
        Assert.Equal(JsonValueKind.Array, files.ValueKind);
        int index = 0;
        foreach (JsonElement file in files.EnumerateArray())
        {
            foreach (var child in DownloadEntries($"{key}.files[{index}]", file))
                yield return child;
            index++;
        }
    }

    private static IEnumerable<string> DownloadUrls(JsonElement entry)
    {
        if (entry.TryGetProperty("urls", out JsonElement urls) && urls.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement url in urls.EnumerateArray())
                yield return url.GetString();
        }
        if (entry.TryGetProperty("url", out JsonElement single) && single.ValueKind == JsonValueKind.String)
            yield return single.GetString();
    }

    private static string ResolveVariables(string value, IReadOnlyDictionary<string, string> variables)
    {
        // Variables may reference variables; a few passes reach the fixed point.
        for (int pass = 0; pass < 8 && value.Contains("${", StringComparison.Ordinal); pass++)
        {
            value = VariableReference.Replace(value, match =>
                variables.TryGetValue(match.Groups[1].Value, out string defined) ? defined
                : match.Groups[2].Success ? match.Groups[2].Value
                : match.Value);
        }
        return value;
    }

    private static string Quote(string value) => "\"" + value + "\"";

    private static bool IsReserved(string key) =>
        key.Equals("variables", StringComparison.OrdinalIgnoreCase)
        || key.Equals("vars", StringComparison.OrdinalIgnoreCase)
        || key.Equals("environment", StringComparison.OrdinalIgnoreCase)
        || key.Equals("$schema", StringComparison.OrdinalIgnoreCase)
        || key.Equals("$unavailable", StringComparison.OrdinalIgnoreCase);

    /// <summary>The shipped configs are JSON with comments, read here exactly as
    /// <see cref="ConfigFileArgs"/> reads them.</summary>
    private static JsonDocument ParseConfig(string path) =>
        JsonDocument.Parse(
            File.ReadAllText(path),
            new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip });

    private static IEnumerable<string> TopLevelOptionKeys(string path)
    {
        using JsonDocument doc = ParseConfig(path);
        return doc.RootElement.EnumerateObject()
            .Select(prop => prop.Name)
            .Where(name => !IsReserved(name))
            .ToList();
    }

    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !File.Exists(Path.Combine(dir.FullName, "TensorSharp.slnx")))
            dir = dir.Parent;
        return dir?.FullName;
    }

    [Fact]
    public void Expand_NoConfigFlag_ReturnsArgsUnchanged()
    {
        var args = new[] { "--model", "a.gguf", "--backend", "ggml_cpu" };
        var result = ConfigFileArgs.Expand(args);
        Assert.Same(args, result);
    }

    [Fact]
    public void Expand_NullOrEmpty_ReturnsEmpty()
    {
        Assert.Empty(ConfigFileArgs.Expand(null));
        Assert.Empty(ConfigFileArgs.Expand(Array.Empty<string>()));
    }

    [Fact]
    public void Expand_StringAndNumberValues_BecomeFlagValuePairs()
    {
        string cfg = WriteConfig("""
        {
          "model": "a.gguf",
          "backend": "ggml_cuda",
          "max-tokens": 4096,
          "temperature": 0.7
        }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });

        // Order within the file is preserved; numbers keep their raw text.
        Assert.Equal(
            new[] { "--model", "a.gguf", "--backend", "ggml_cuda", "--max-tokens", "4096", "--temperature", "0.7" },
            result);
    }

    [Fact]
    public void Expand_BooleanTrue_BecomesBareSwitch_FalseIsSkipped()
    {
        string cfg = WriteConfig("""
        { "continuous-batching": true, "no-prefix-cache": false }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });

        Assert.Equal(new[] { "--continuous-batching" }, result);
    }

    [Fact]
    public void Expand_ArrayValue_BecomesRepeatedFlag()
    {
        string cfg = WriteConfig("""
        { "stop": ["</s>", "<|eot|>"] }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });

        Assert.Equal(new[] { "--stop", "</s>", "--stop", "<|eot|>" }, result);
    }

    [Fact]
    public void Expand_KeyWithLeadingDashes_IsAccepted()
    {
        string cfg = WriteConfig("""
        { "--backend": "ggml_cpu" }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });

        Assert.Equal(new[] { "--backend", "ggml_cpu" }, result);
    }

    [Fact]
    public void Expand_ConfigTokensComeBeforeCommandLine()
    {
        string cfg = WriteConfig("""
        { "model": "from-config.gguf", "backend": "ggml_cpu" }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg, "--max-tokens", "512" });

        // File tokens first, then the pass-through command-line tokens.
        Assert.Equal(
            new[] { "--model", "from-config.gguf", "--backend", "ggml_cpu", "--max-tokens", "512" },
            result);
    }

    // ----- The command line overrides a config entry -----
    // A single-valued option the command line sets itself is dropped from the file
    // before it is resolved: the command-line value wins anyway, and resolving a
    // download spec would fetch a file nothing loads. `--mmproj none` beside a
    // DiffusionGemma config used to pull the 2.8 GB vision shard first.

    [Fact]
    public void Expand_CommandLineOverride_DropsTheConfigEntry_AndSaysSoOnce()
    {
        string a = WriteConfig("""{ "backend": "ggml_cpu", "max-tokens": 10 }""", "a.json");
        string b = WriteConfig("""{ "backend": "ggml_vulkan" }""", "b.json");

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(
            new[] { "--config", a, "--config", b, "--backend", "ggml_cuda" }, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--max-tokens", "10", "--backend", "ggml_cuda" }, result);
        string[] notices = sink.ToString()
            .Split('\n', StringSplitOptions.RemoveEmptyEntries)
            .Where(line => line.StartsWith("[config] --backend", StringComparison.Ordinal))
            .ToArray();
        string notice = Assert.Single(notices);
        Assert.Contains("a.json", notice, StringComparison.Ordinal);
        Assert.Contains("command-line value is used instead", notice, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("--mmproj", "none")]
    [InlineData("--mmproj=none")]
    [InlineData("--MMPROJ", "none")]
    public void Expand_CommandLineOverride_SkipsTheConfigDownload(params string[] overrideArgs)
    {
        using var server = new TinyHttpServer();
        server.AddFile("/vision.safetensors", new byte[] { 1, 2, 3 });
        string vision = Path.Combine(_dir, "vision.safetensors");
        string cfg = WriteConfig($$"""
        {
          "model": "text.gguf",
          "mmproj": { "path": {{JsonQuote(vision)}}, "urls": [ {{JsonQuote(server.UrlFor("/vision.safetensors"))}} ] }
        }
        """);

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(
            new[] { "--config", cfg }.Concat(overrideArgs).ToArray(), sink, interactiveProgress: false);

        Assert.Equal(new[] { "--model", "text.gguf" }.Concat(overrideArgs).ToArray(), result);
        Assert.Equal(0, server.RequestCount("/vision.safetensors"));
        Assert.False(File.Exists(vision));
        string log = sink.ToString();
        // Named as the command line spelled it (--MMPROJ stays --MMPROJ).
        Assert.Contains("[config] --mmproj is set on the command line", log, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("nothing is fetched", log, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Expand_NoSpecSkipsAConfiguredDrafter(bool fromOverlay)
    {
        using var server = new TinyHttpServer();
        server.AddFile("/draft.gguf", new byte[] { 1, 2, 3 });
        string cfg = WriteConfig($$"""
        {
          "model": "target.gguf",
          "draft-model": { "path": "draft.gguf", "urls": [ {{JsonQuote(server.UrlFor("/draft.gguf"))}} ] }
        }
        """);
        string[] args = fromOverlay
            ? new[] { "--config", cfg, "--config", WriteConfig("""{ "no-spec": true }""", "plain.json") }
            : new[] { "--config", cfg, "--no-spec" };

        var sink = new StringWriter();
        string[] result = ConfigFileArgs.Expand(args, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--model", "target.gguf", "--no-spec" }, result);
        Assert.Equal(0, server.RequestCount("/draft.gguf"));
    }

    [Fact]
    public void Expand_UnavailableOptionalDrafterLeavesTheTargetUsable()
    {
        using var server = new TinyHttpServer();
        string cfg = WriteConfig($$"""
        {
          "model": "target.gguf",
          "draft-model": { "path": "draft.gguf", "urls": [ {{JsonQuote(server.UrlFor("/missing.gguf"))}} ], "optional": true }
        }
        """);
        var sink = new StringWriter();

        string[] result = ConfigFileArgs.Expand(new[] { "--config", cfg }, sink, interactiveProgress: false,
            preview => Assert.Contains(Path.Combine(_dir, "draft.gguf"), preview.PendingDownloads));

        Assert.Equal(new[] { "--model", "target.gguf" }, result);
        Assert.Contains("optional download unavailable", sink.ToString(), StringComparison.Ordinal);
        File.WriteAllBytes(Path.Combine(_dir, "draft.gguf"), new byte[] { 1, 2, 3 });
        string[] cached = ConfigFileArgs.Expand(new[] { "--config", cfg }, sink, interactiveProgress: false);
        Assert.Equal(new[] { "--model", "target.gguf", "--draft-model", Path.Combine(_dir, "draft.gguf") }, cached);
    }

    // ---- feature switches: an off switch and the options that need the feature on -------------
    // They are different options, so "the command line wins" alone never reached them: a preset's
    // "no-skills": true beside --skills-dir on the command line kept skills off without a word
    // (qwen3.8-27b-metal-dflash2.json did that to every Server.Host started with skills).

    [Theory]
    [InlineData("--skills-dir")]
    [InlineData("--skills-allow-exec")]
    [InlineData("--skill")]
    public void Expand_CommandLineSkillOption_BeatsAConfigsNoSkills(string option)
    {
        string cfg = WriteConfig("""
        { "model": "m.gguf", "no-skills": true, "temperature": 0 }
        """, "preset.json");
        string[] commandLine = option == "--skills-allow-exec" ? new[] { option } : new[] { option, "skills" };

        var sink = new StringWriter();
        string[] result = ConfigFileArgs.Expand(
            new[] { "--config", cfg }.Concat(commandLine).ToArray(), sink, interactiveProgress: false);

        Assert.Equal(new[] { "--model", "m.gguf", "--temperature", "0" }.Concat(commandLine).ToArray(), result);
        Assert.Contains($"[config] {option} is set on the command line, so --no-skills from 'preset.json' is ignored.",
            sink.ToString(), StringComparison.Ordinal);
        Assert.True(SkillHostOptions.Parse(result).Enabled);
    }

    [Fact]
    public void Expand_CommandLineNoSkills_BeatsAConfigsSkillOptions()
    {
        // The agent preset names a skills folder and lets scripts run; --no-skills on the command line is the
        // benchmark run of the same preset, and must not be refused as a contradiction.
        string cfg = WriteConfig("""
        { "model": "m.gguf", "skills-dir": "skills", "skills-allow-exec": true, "skills-max-rounds": 32, "skill": ["docs"] }
        """, "agent.json");

        var sink = new StringWriter();
        string[] result = ConfigFileArgs.Expand(new[] { "--config", cfg, "--no-skills" }, sink, interactiveProgress: false);

        // --skills-max-rounds is not one of the enabling options (it also bounds code-execution rounds), so it stays.
        Assert.Equal(new[] { "--model", "m.gguf", "--skills-max-rounds", "32", "--no-skills" }, result);
        string log = sink.ToString();
        Assert.Contains("[config] --no-skills is set on the command line, so --skills-dir from 'agent.json' is ignored.", log, StringComparison.Ordinal);
        Assert.Contains("[config] --no-skills is set on the command line, so --skills-allow-exec from 'agent.json' is ignored.", log, StringComparison.Ordinal);
        Assert.Contains("[config] --no-skills is set on the command line, so --skill from 'agent.json' is ignored.", log, StringComparison.Ordinal);
        Assert.False(SkillHostOptions.Parse(result).Enabled);
    }

    [Fact]
    public void Expand_LaterConfigsSkillsDir_BeatsAnEarlierConfigsNoSkills()
    {
        string bench = WriteConfig("""{ "model": "m.gguf", "no-skills": true }""", "bench.json");
        string local = WriteConfig("""{ "skills-dir": "skills" }""", "local.json");

        var sink = new StringWriter();
        string[] result = ConfigFileArgs.Expand(new[] { "--config", bench, "--config", local }, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--model", "m.gguf", "--skills-dir", "skills" }, result);
        Assert.Contains("[config] the later 'local.json' sets --skills-dir, so --no-skills from 'bench.json' is ignored.",
            sink.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_OneConfigWithBothSidesOfTheSkillsSwitch_IsRefusedByTheOptionReader()
    {
        string cfg = WriteConfig("""{ "model": "m.gguf", "no-skills": true, "skills-dir": "skills" }""");

        string[] result = ConfigFileArgs.Expand(new[] { "--config", cfg }, TextWriter.Null, interactiveProgress: false);

        var ex = Assert.Throws<ArgumentException>(() => SkillHostOptions.Parse(result));
        Assert.Equal("--no-skills turns Agent Skills off, so --skills-dir would do nothing: pass one of them, not both.", ex.Message);
    }

    [Fact]
    public void FeatureSwitches_NameTheSkillHostOptionsFlags()
    {
        // ConfigFileArgs (TensorSharp.Runtime) cannot reference SkillHostOptions (TensorSharp.AgentHost), so it spells
        // the flags itself; this keeps the two lists one list.
        Assert.Equal(SkillHostOptions.EnablingFlags, ConfigFileArgs.FeatureSwitches[SkillHostOptions.DisableFlag]);
    }

    [Theory]
    [InlineData("qwen3.8-27b-metal-dflash2.json")]
    [InlineData("qwen3.8-27b-cuda-dflash2.json")]
    public void ShippedDFlash2Presets_LeaveSkillsOn(string preset)
    {
        // The two fastest Qwen3.8-27B presets once carried "no-skills": true from their benchmark runs, so a server
        // started from them had no skills whatever else it was told.
        string path = Path.Combine(RepoRoot(), "config", preset);
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path),
            new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
        Assert.False(doc.RootElement.TryGetProperty("no-skills", out _), $"{preset} turns Agent Skills off");
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData("4", false)]
    [InlineData("4", true)]
    public void Qwen4CudaDFlash2Overlay_UsesContinuousBatchingAdmission(string? configuredLimit, bool longContext)
    {
        string config = Path.Combine(RepoRoot(), "config");
        using var environment = new NativeEnvScope();
        string[] longContextFlags = ["TS_GGML_CUDA_SPARSE_PREFILL", "TS_GGML_CUDA_QSA_PREFILL_PAIR",
            "TS_GGML_CUDA_QSA_PREFILL_TOP_K", "TS_Q4E_CUDA_REPLAY_VERIFY_PREFIX",
            "TS_Q4E_CUDA_PACKED_HC_SOLO_VERIFY", "TS_Q4E_CUDA_PACKED_GDN_SOLO_VERIFY"];
        environment.Set("TS_SCHED_MAX_RUNNING_SEQS", configuredLimit);
        environment.Set("TS_KV_INITIAL_TOKENS", null);
        environment.Set("TS_GGML_CUDA_PREFILL_CAUSAL_CONV", null);
        foreach (string flag in longContextFlags) environment.Set(flag, null);
        environment.Set("TS_GGML_CUDA_DFLASH_SELECTOR_TOP16", null);

        string[] longContextArgs = longContext
            ? ["--config", Path.Combine(config, "local", "qwen4-35b-a3b-cuda-dflash2-long-context.json")] : [];
        string[] args = ConfigFileArgs.Expand([
            "--config", Path.Combine(config, "qwen4-35b-a3b-cuda.json"),
            "--config", Path.Combine(config, "local", "qwen4-35b-a3b-cuda-dflash2.json"),
            ..longContextArgs,
            "--model", "target.gguf", "--draft-model", "draft.gguf",
        ], TextWriter.Null, interactiveProgress: false);

        Assert.Contains("--continuous-batching", args);
        Assert.Equal("none", args[Array.IndexOf(args, "--mmproj") + 1]);
        Assert.Equal("512", Environment.GetEnvironmentVariable("TS_KV_INITIAL_TOKENS"));
        Assert.Equal("1", Environment.GetEnvironmentVariable("TS_GGML_CUDA_PREFILL_CAUSAL_CONV"));
        Assert.All(longContextFlags, flag => Assert.Equal(longContext ? "1" : null, Environment.GetEnvironmentVariable(flag)));
        Assert.Equal("1", Environment.GetEnvironmentVariable("TS_GGML_CUDA_DFLASH_SELECTOR_TOP16"));
        Assert.Equal(configuredLimit, Environment.GetEnvironmentVariable("TS_SCHED_MAX_RUNNING_SEQS"));
        var scheduler = SchedulerConfig.FromEnvironment();
        Assert.Equal(configuredLimit == null ? SchedulerConfig.Default.MaxNumRunningSequences : 4,
            scheduler.MaxNumRunningSequences);
        Assert.True(scheduler.MaxNumRunningSequences > 1);
    }

    [Theory]
    [InlineData(null, null, "1", "11264", null)]
    [InlineData("0", null, "16", "65536", "1")]
    [InlineData("0", "ggml_cpu", "4", "131072", null)]
    public void Qwen4CudaPlainC1Overlay_RespectsExplicitSettings(
        string? kernelOverride, string? backendOverride, string concurrency, string context, string? parity)
    {
        string config = Path.Combine(RepoRoot(), "config");
        string ordinary = Path.Combine(config, "local", "qwen4-35b-a3b-cuda-plain-decode.json");
        string[] c1Flags = ["TS_GGML_CUDA_Q6_GREEDY_SCREEN", "TS_GGML_CUDA_C1_SHARED_EXPERT_GATE",
            "TS_GGML_CUDA_QSA_DECODE_STABLE_TOP_K"];
        using var environment = new NativeEnvScope();
        using var plain = JsonDocument.Parse(File.ReadAllText(ordinary), new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip });
        foreach (JsonProperty entry in plain.RootElement.GetProperty("environment").EnumerateObject())
            environment.Set(entry.Name, null);
        foreach (string flag in c1Flags) environment.Set(flag, kernelOverride);
        environment.Set("TS_SCHED_MAX_RUNNING_SEQS", concurrency);
        environment.Set("MAX_CONTEXT", context);
        environment.Set("TS_QWEN4_CUDA_GREEDY_PARITY", parity);

        string[] backendArgs = backendOverride == null ? [] : ["--backend", backendOverride];
        string[] args = ConfigFileArgs.Expand([
            "--config", Path.Combine(config, "qwen4-35b-a3b-cuda.json"),
            "--config", ordinary,
            "--config", Path.Combine(config, "local", "qwen4-35b-a3b-cuda-plain-c1.json"),
            "--model", "target.gguf", "--mmproj", "none", "--no-spec",
            ..backendArgs,
        ], TextWriter.Null, interactiveProgress: false);

        Assert.Equal(backendOverride ?? "ggml_cuda", args[Array.IndexOf(args, "--backend") + 1]);
        Assert.Contains("--no-spec", args);
        Assert.Equal("1", Environment.GetEnvironmentVariable("TS_GGML_CUDA_SPARSE_DECODE"));
        Assert.All(c1Flags, flag => Assert.Equal(kernelOverride ?? "1", Environment.GetEnvironmentVariable(flag)));
        Assert.Equal(concurrency, Environment.GetEnvironmentVariable("TS_SCHED_MAX_RUNNING_SEQS"));
        Assert.Equal(context, Environment.GetEnvironmentVariable("MAX_CONTEXT"));
        Assert.Equal(parity, Environment.GetEnvironmentVariable("TS_QWEN4_CUDA_GREEDY_PARITY"));
    }

    private static string RepoRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "config")) && File.Exists(Path.Combine(dir.FullName, "TensorSharp.slnx")))
                return dir.FullName;
        }
        throw new InvalidOperationException("repository root not found above " + AppContext.BaseDirectory);
    }

    [Fact]
    public void Expand_OverriddenEntry_IsNeverResolved()
    {
        // Not even its variables: the entry is gone before anything reads it.
        string cfg = WriteConfig("""
        { "model": "${TS_CFG_NO_SUCH_VAR_67890}/a.gguf", "backend": "ggml_cpu" }
        """);

        var result = ConfigFileArgs.Expand(
            new[] { "--config", cfg, "--model", "mine.gguf" }, TextWriter.Null, interactiveProgress: false);

        Assert.Equal(new[] { "--backend", "ggml_cpu", "--model", "mine.gguf" }, result);
    }

    [Fact]
    public void Expand_CommandLineOverride_OfADisabledSwitch_IsNotReported()
    {
        // A false switch emits nothing, so dropping it changes nothing worth a line.
        string cfg = WriteConfig("""{ "no-prefix-cache": false }""");
        var sink = new StringWriter();

        var result = ConfigFileArgs.Expand(
            new[] { "--config", cfg, "--no-prefix-cache" }, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--no-prefix-cache" }, result);
        Assert.DoesNotContain("[config]", sink.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_AccumulatingOptions_KeepTheConfigEntries()
    {
        // Every --stop, --skill and --lora counts, so the command line adds to the
        // file's values instead of replacing them -- and a --lora's download still runs.
        using var server = new TinyHttpServer();
        server.AddFile("/style.safetensors", new byte[] { 7, 8, 9 });
        string lora = Path.Combine(_dir, "style.safetensors");
        string cfg = WriteConfig($$"""
        {
          "stop": ["</s>"],
          "skill": "skill-a",
          "lora": { "path": {{JsonQuote(lora)}}, "urls": [ {{JsonQuote(server.UrlFor("/style.safetensors"))}} ] },
          "lora-scale": 0.7
        }
        """);

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(
            new[]
            {
                "--config", cfg,
                "--stop", "<|eot|>", "--skill", "skill-b", "--lora", "other.safetensors", "--lora-scale", "0.5",
            },
            sink, interactiveProgress: false);

        Assert.Equal(
            new[]
            {
                "--stop", "</s>", "--skill", "skill-a", "--lora", Path.GetFullPath(lora), "--lora-scale", "0.7",
                "--stop", "<|eot|>", "--skill", "skill-b", "--lora", "other.safetensors", "--lora-scale", "0.5",
            },
            result);
        Assert.Equal(1, server.RequestCount("/style.safetensors"));
        Assert.DoesNotContain("[config]", sink.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_InlineConfigEqualsForm_IsSupported()
    {
        string cfg = WriteConfig("""
        { "backend": "ggml_cpu" }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config=" + cfg });

        Assert.Equal(new[] { "--backend", "ggml_cpu" }, result);
    }

    [Fact]
    public void Expand_MultipleConfigFiles_LaterFileWins()
    {
        string a = WriteConfig("""{ "backend": "ggml_cpu", "max-tokens": 10 }""", "a.json");
        string b = WriteConfig("""{ "backend": "ggml_cuda" }""", "b.json");

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(new[] { "--config", a, "--config", b }, sink, interactiveProgress: false);

        // b's backend replaces a's outright: only the winning entry reaches the hosts, so
        // no option reader's first-or-last rule can pick the loser.
        Assert.Equal(new[] { "--max-tokens", "10", "--backend", "ggml_cuda" }, result);
        string notice = Assert.Single(sink.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries),
            line => line.StartsWith("[config] --backend", StringComparison.Ordinal));
        Assert.Contains("'b.json'", notice, StringComparison.Ordinal);
        Assert.Contains("'a.json' is ignored", notice, StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_LaterFileOverride_SkipsTheEarlierFilesDownload()
    {
        // --config diffusiongemma-q4.json --config textonly.json with "mmproj": "none" in the
        // second must not first pull the first file's vision shard.
        using var server = new TinyHttpServer();
        server.AddFile("/vision.safetensors", new byte[] { 1, 2, 3 });
        string vision = Path.Combine(_dir, "vision.safetensors");
        string a = WriteConfig($$"""
        {
          "model": "text.gguf",
          "mmproj": { "path": {{JsonQuote(vision)}}, "urls": [ {{JsonQuote(server.UrlFor("/vision.safetensors"))}} ] }
        }
        """, "a.json");
        string b = WriteConfig("""{ "mmproj": "none" }""", "b.json");

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(new[] { "--config", a, "--config", b }, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--model", "text.gguf", "--mmproj", "none" }, result);
        Assert.Equal(0, server.RequestCount("/vision.safetensors"));
        Assert.False(File.Exists(vision));
        string log = sink.ToString();
        Assert.Contains("[config] --mmproj is set again by the later 'b.json'", log, StringComparison.Ordinal);
        Assert.Contains("nothing is fetched", log, StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_ALaterFilesDisabledSwitch_DoesNotBeatAnEarlierValue()
    {
        // A false switch emits nothing, so it sets nothing and cannot win.
        string a = WriteConfig("""{ "think": true }""", "a.json");
        string b = WriteConfig("""{ "think": false }""", "b.json");

        var result = ConfigFileArgs.Expand(new[] { "--config", a, "--config", b }, TextWriter.Null, interactiveProgress: false);

        Assert.Equal(new[] { "--think" }, result);
    }

    [Fact]
    public void Expand_OverrideNotice_NamesTheCommandLinesSpelling_AndEverySkippedDownload()
    {
        // Both files set the option and so does the command line. The notice names what
        // the user typed, and the skipped download of the second file is not lost behind
        // the first file's plain path.
        using var server = new TinyHttpServer();
        server.AddFile("/vae.safetensors", new byte[] { 1, 2, 3 });
        string vae = Path.Combine(_dir, "vae.safetensors");
        string a = WriteConfig("""{ "video-vae": "local-vae.safetensors" }""", "a.json");
        string b = WriteConfig($$"""
        { "video-vae": { "path": {{JsonQuote(vae)}}, "urls": [ {{JsonQuote(server.UrlFor("/vae.safetensors"))}} ] } }
        """, "b.json");

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(
            new[] { "--config", a, "--config", b, "--video-vae", "mine.safetensors" }, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--video-vae", "mine.safetensors" }, result);
        Assert.Equal(0, server.RequestCount("/vae.safetensors"));
        string notice = Assert.Single(sink.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries),
            line => line.StartsWith("[config] ", StringComparison.Ordinal));
        Assert.StartsWith("[config] --video-vae is set on the command line", notice, StringComparison.Ordinal);
        Assert.Contains("'a.json' and 'b.json' are ignored", notice, StringComparison.Ordinal);
        Assert.Contains("the download entry in 'b.json' is skipped", notice, StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_MissingConfigFile_ThrowsFileNotFound()
    {
        var ex = Assert.Throws<FileNotFoundException>(() =>
            ConfigFileArgs.Expand(new[] { "--config", Path.Combine(_dir, "nope.json") }));
        Assert.Contains("nope.json", ex.Message);
    }

    [Fact]
    public void Expand_InvalidJson_ThrowsArgumentException()
    {
        string cfg = WriteConfig("{ not valid json ");
        var ex = Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", cfg }));
        Assert.Contains(cfg, ex.Message);
    }

    [Fact]
    public void Expand_NonObjectRoot_ThrowsArgumentException()
    {
        string cfg = WriteConfig("[1, 2, 3]");
        Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", cfg }));
    }

    [Fact]
    public void Expand_MissingValueForConfigFlag_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config" }));
        Assert.Contains("--config", ex.Message);
    }

    [Fact]
    public void Expand_JsonWithCommentsAndTrailingCommas_IsAccepted()
    {
        string cfg = WriteConfig("""
        {
          // the backend to host on
          "backend": "ggml_cpu",
        }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });
        Assert.Equal(new[] { "--backend", "ggml_cpu" }, result);
    }

    [Fact]
    public void Expand_ObjectWithoutPath_ThrowsArgumentException()
    {
        // An object value is interpreted as a downloadable-file spec; without a
        // "path" field it is not a valid spec.
        string cfg = WriteConfig("""
        { "model": { "foo": "bar" } }
        """);
        Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", cfg }));
    }

    [Theory]
    [InlineData("$unavailable")]
    [InlineData("$UNAVAILABLE")]
    public void Expand_UnavailablePresetRefusesBeforeAnyModelOrCompanionDownload(string key)
    {
        using var server = new TinyHttpServer();
        string directory = Path.Combine(_dir, "downloads");
        string[] names = ["model.gguf", "video.safetensors", "text.safetensors", "audio.safetensors"];
        foreach (string name in names) server.AddFile("/" + name, [1, 2, 3]);
        const string reason = "The LTX 2.5 full generation pipeline is not implemented.";
        string cfg = WriteConfig($$"""
        {
          "model": { "path": {{JsonQuote(Path.Combine(directory, names[0]))}}, "url": {{JsonQuote(server.UrlFor("/" + names[0]))}} },
          "video-vae": { "path": {{JsonQuote(Path.Combine(directory, names[1]))}}, "url": {{JsonQuote(server.UrlFor("/" + names[1]))}} },
          "video-text-encoder": { "path": {{JsonQuote(Path.Combine(directory, names[2]))}}, "url": {{JsonQuote(server.UrlFor("/" + names[2]))}} },
          "audio-vae": { "path": {{JsonQuote(Path.Combine(directory, names[3]))}}, "url": {{JsonQuote(server.UrlFor("/" + names[3]))}} },
          {{JsonQuote(key)}}: {{JsonQuote(reason)}}
        }
        """);

        var error = Assert.Throws<NotSupportedException>(() =>
            ConfigFileArgs.Expand(["--config", cfg], TextWriter.Null, false));

        Assert.Contains(reason, error.Message, StringComparison.Ordinal);
        Assert.Contains(Path.GetFileName(cfg), error.Message, StringComparison.Ordinal);
        Assert.Contains("before downloading", error.Message, StringComparison.Ordinal);
        Assert.All(names, name => Assert.Equal(0, server.RequestCount("/" + name)));
        Assert.False(Directory.Exists(directory));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Expand_UnavailablePresetCannotBeBypassedByOptionOverrides(bool laterConfig)
    {
        string cfg = WriteConfig("""
        {
          "model": { "path": "${UNRESOLVED_UNAVAILABLE_MODEL}/model.gguf" },
          "$unavailable": "This preset cannot run yet."
        }
        """);
        string[] args = laterConfig
            ? ["--config", cfg, "--config", WriteConfig("""{ "model": "override.gguf" }""", "later.json")]
            : ["--config", cfg, "--model", "override.gguf"];

        var error = Assert.Throws<NotSupportedException>(() =>
            ConfigFileArgs.Expand(args, TextWriter.Null, false));

        Assert.Contains("This preset cannot run yet.", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("Undefined variable", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Expand_UnavailableLaterPresetPreventsEarlierConfigDownloads()
    {
        using var server = new TinyHttpServer();
        server.AddFile("/first.gguf", [1, 2, 3]);
        string target = Path.Combine(_dir, "downloads", "first.gguf");
        string first = WriteConfig($$"""
        { "model": { "path": {{JsonQuote(target)}}, "url": {{JsonQuote(server.UrlFor("/first.gguf"))}} } }
        """, "first.json");
        string later = WriteConfig("""{ "$unavailable": "Later preset is unavailable." }""", "later.json");

        Assert.Throws<NotSupportedException>(() =>
            ConfigFileArgs.Expand(["--config", first, "--config", later], TextWriter.Null, false));

        Assert.Equal(0, server.RequestCount("/first.gguf"));
        Assert.False(Directory.Exists(Path.GetDirectoryName(target)));
    }

    [Theory]
    [InlineData("null")]
    [InlineData("false")]
    [InlineData("true")]
    [InlineData("42")]
    [InlineData("{}")]
    [InlineData("[]")]
    [InlineData("\"\"")]
    [InlineData("\" \\t \"")]
    public void Expand_InvalidUnavailableMetadataRefusesBeforeDownload(string value)
    {
        using var server = new TinyHttpServer();
        server.AddFile("/model.gguf", [1, 2, 3]);
        string target = Path.Combine(_dir, "downloads", "model.gguf");
        string cfg = WriteConfig($$"""
        {
          "model": { "path": {{JsonQuote(target)}}, "url": {{JsonQuote(server.UrlFor("/model.gguf"))}} },
          "$unavailable": {{value}}
        }
        """);

        var error = Assert.Throws<ArgumentException>(() =>
            ConfigFileArgs.Expand(["--config", cfg], TextWriter.Null, false));

        Assert.Contains("'$unavailable' must be a nonempty string", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, server.RequestCount("/model.gguf"));
        Assert.False(Directory.Exists(Path.GetDirectoryName(target)));
    }

    // ----- Removed options -----
    // A config key IS a flag, so a stale config naming a removed option must fail with
    // the same message the command line gets. It is refused by NAME, whatever the value:
    // `false` expands to nothing and would otherwise slip past the hosts' own check.

    [Theory]
    [InlineData("qwen-image-lora", "\"Qwen-Image-Edit-Lightning-8steps.safetensors\"")]
    [InlineData("offload-cpu", "true")]
    [InlineData("offload-cpu", "false")]
    [InlineData("--offload-cpu", "true")]
    [InlineData("Qwen-Image-LoRA", "\"lora.safetensors\"")]
    public void Expand_RemovedOptionKey_FailsWithTheRemovalMessage(string key, string value)
    {
        string cfg = WriteConfig($$"""
        { "backend": "ggml_cpu", {{JsonQuote(key)}}: {{value}} }
        """);

        var ex = Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", cfg }));

        string flag = "--" + key.TrimStart('-').ToLowerInvariant();
        Assert.Contains($"{flag} was removed:", ex.Message, StringComparison.Ordinal);
        Assert.Contains("Qwen-Image-2.1", ex.Message, StringComparison.Ordinal);
        Assert.Contains(Path.GetFileName(cfg), ex.Message, StringComparison.Ordinal);
        Assert.Equal(RemovedCliFlags.Describe(flag), ex.Message.Substring(ex.Message.IndexOf(flag, StringComparison.Ordinal)));
    }

    [Fact]
    public void Expand_RemovedOptionKey_IsRefusedBeforeAnythingIsDownloaded()
    {
        // The retired 2511 configs named the LoRA as a download spec. Refusing only
        // after expansion would fetch every file the stale config lists first, the
        // model included, and then refuse to use any of them.
        using var server = new TinyHttpServer();
        server.AddFile("/model.gguf", new byte[] { 1, 2, 3 });
        server.AddFile("/lora.safetensors", new byte[] { 4, 5, 6 });
        string model = Path.Combine(_dir, "model.gguf");
        string lora = Path.Combine(_dir, "lora.safetensors");
        string cfg = WriteConfig($$"""
        {
          "model": { "path": {{JsonQuote(model)}}, "urls": [ {{JsonQuote(server.UrlFor("/model.gguf"))}} ] },
          "qwen-image-lora": { "path": {{JsonQuote(lora)}}, "urls": [ {{JsonQuote(server.UrlFor("/lora.safetensors"))}} ] }
        }
        """);

        var ex = Assert.Throws<ArgumentException>(() =>
            ConfigFileArgs.Expand(new[] { "--config", cfg }, TextWriter.Null, interactiveProgress: false));

        Assert.Contains("--qwen-image-lora was removed:", ex.Message, StringComparison.Ordinal);
        Assert.Equal(0, server.RequestCount("/model.gguf"));
        Assert.Equal(0, server.RequestCount("/lora.safetensors"));
        Assert.False(File.Exists(model));
        Assert.False(File.Exists(lora));
    }

    [Theory]
    [InlineData("--offload-cpu")]
    [InlineData("--qwen-image-lora=lora.safetensors")]
    public void Expand_RemovedFlagOnTheCommandLine_IsRefusedBeforeTheConfigDownloadsAnything(string removed)
    {
        // The hosts check their own command line only after expansion, so a removed
        // flag typed next to an otherwise valid --config must not first fetch the
        // multi-gigabyte files the configuration names.
        using var server = new TinyHttpServer();
        server.AddFile("/model.gguf", new byte[] { 1, 2, 3 });
        string model = Path.Combine(_dir, "model.gguf");
        string cfg = WriteConfig($$"""
        { "model": { "path": {{JsonQuote(model)}}, "urls": [ {{JsonQuote(server.UrlFor("/model.gguf"))}} ] } }
        """);

        var ex = Assert.Throws<ArgumentException>(() =>
            ConfigFileArgs.Expand(new[] { "--config", cfg, removed }, TextWriter.Null, interactiveProgress: false));

        Assert.Equal(RemovedCliFlags.Describe(removed), ex.Message);
        Assert.Equal(0, server.RequestCount("/model.gguf"));
        Assert.False(File.Exists(model));
    }

    // ----- End-to-end through the real server option parser -----

    [Fact]
    public void Build_WithConfigFile_AppliesSamplingDefaults()
    {
        string baseDir = Path.Combine(_dir, "base");
        Directory.CreateDirectory(baseDir);
        string cfg = WriteConfig("""
        { "temperature": 0.33, "top-k": 7, "stop": ["END"] }
        """);

        var options = ServerOptionsBuilder.Build(ConfigFileArgs.Expand(new[] { "--config", cfg }), baseDir);

        Assert.Equal(0.33f, options.DefaultSamplingConfig.Temperature);
        Assert.Equal(7, options.DefaultSamplingConfig.TopK);
        Assert.Equal(new[] { "END" }, options.DefaultSamplingConfig.StopSequences);
    }

    [Fact]
    public void Build_CommandLineOverridesConfigFile()
    {
        string baseDir = Path.Combine(_dir, "base2");
        Directory.CreateDirectory(baseDir);
        string cfg = WriteConfig("""
        { "temperature": 0.33 }
        """);

        // Config sets 0.33; the command line pins 0.9 and must win.
        var merged = ConfigFileArgs.Expand(new[] { "--config", cfg, "--temperature", "0.9" });
        var options = ServerOptionsBuilder.Build(merged, baseDir);

        Assert.Equal(0.9f, options.DefaultSamplingConfig.Temperature);
    }

    [Theory]
    [InlineData("--skills-dir", false, false)]
    [InlineData("--skills-dir", true, true)]
    [InlineData("--SKILLS-DIR", false, true)]
    [InlineData("--SKILLS-DIR", true, false)]
    public void Build_SkillsDirectory_CommandLineReplacesMissingConfiguredRoot(
        string flag, bool equalsForm, bool commandLineFirst)
    {
        string missing = Path.Combine(_dir, "missing-configured-skills");
        string local = Directory.CreateDirectory(Path.Combine(_dir, "local skills")).FullName;
        string cfg = WriteConfig($$"""
        { "variables": { "skillsRoot": {{JsonQuote(missing)}} }, "skills-dir": "${skillsRoot}" }
        """);
        string[] cli = equalsForm ? new[] { flag + "=" + local } : new[] { flag, local };
        string[] config = { "--config", cfg };
        string[] args = commandLineFirst ? cli.Concat(config).ToArray() : config.Concat(cli).ToArray();
        var sink = new StringWriter();

        string[] merged = ConfigFileArgs.Expand(args, sink, interactiveProgress: false);
        var options = ServerOptionsBuilder.Build(merged, _dir);

        Assert.Equal(cli, merged);
        Assert.Equal(new[] { local }, options.SkillDirectories);
        Assert.Contains("command-line value is used instead", sink.ToString(), StringComparison.Ordinal);
        Assert.False(Directory.Exists(missing));
    }

    [Fact]
    public void Build_SkillsDirectory_RepeatedCommandLineRootsReplaceAllConfigFiles()
    {
        string missing = Path.Combine(_dir, "missing-configured-skills");
        string configured = Directory.CreateDirectory(Path.Combine(_dir, "configured-skills")).FullName;
        string first = Directory.CreateDirectory(Path.Combine(_dir, "first-skills")).FullName;
        string second = Directory.CreateDirectory(Path.Combine(_dir, "second-skills")).FullName;
        string a = WriteConfig($$"""{ "skills-dir": [{{JsonQuote(missing)}}, {{JsonQuote(configured)}}] }""", "a.json");
        string b = WriteConfig($$"""{ "skills-dir": {{JsonQuote(configured)}} }""", "b.json");

        string[] merged = ConfigFileArgs.Expand(
            new[] { "--config", a, "--skills-dir", first, "--config", b, "--skills-dir=" + second });

        Assert.Equal(new[] { "--skills-dir", first, "--skills-dir=" + second }, merged);
        Assert.Equal(new[] { first, second }, ServerOptionsBuilder.Build(merged, _dir).SkillDirectories);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Build_SkillsDirectory_ConfigArrayIsPreservedInWinningFile(bool earlierConfig)
    {
        string missing = Path.Combine(_dir, "missing-configured-skills");
        string first = Directory.CreateDirectory(Path.Combine(_dir, "first-skills")).FullName;
        string second = Directory.CreateDirectory(Path.Combine(_dir, "second-skills")).FullName;
        string a = WriteConfig($$"""{ "skills-dir": {{JsonQuote(missing)}} }""", "a.json");
        string b = WriteConfig($$"""{ "skills-dir": [{{JsonQuote(first)}}, {{JsonQuote(second)}}] }""", "b.json");
        string[] args = earlierConfig ? new[] { "--config", a, "--config", b } : new[] { "--config", b };

        string[] merged = ConfigFileArgs.Expand(args);

        Assert.Equal(new[] { "--skills-dir", first, "--skills-dir", second }, merged);
        Assert.Equal(new[] { first, second }, ServerOptionsBuilder.Build(merged, _dir).SkillDirectories);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Build_SkillsDirectory_MissingWinningRootIsStillRejected(bool commandLineOverride)
    {
        using var env = new EnvScope();
        env.Set(SkillHostOptions.DisableEnvVar, null);
        string missing = Path.Combine(_dir, "missing-skills");
        string configured = commandLineOverride ? _dir : missing;
        string cfg = WriteConfig($$"""{ "skills-dir": {{JsonQuote(configured)}} }""");
        string[] args = commandLineOverride
            ? new[] { "--config", cfg, "--skills-dir", missing }
            : new[] { "--config", cfg };

        var ex = Assert.Throws<ArgumentException>(() =>
            ServerOptionsBuilder.Build(ConfigFileArgs.Expand(args), _dir));

        Assert.Contains($"Invalid value for --skills-dir: '{missing}' is not an existing directory.", ex.Message);
        Assert.False(Directory.Exists(missing));
    }

    [Fact]
    public void Expand_SkillsDirectory_OverrideDoesNotResolveConfiguredVariables()
    {
        using var env = new EnvScope();
        env.Set("TS_CFG_MISSING_SKILLS_ROOT_67890", null);
        string cfg = WriteConfig("""{ "skills-dir": "${TS_CFG_MISSING_SKILLS_ROOT_67890}/skills" }""");

        string[] merged = ConfigFileArgs.Expand(new[] { "--config", cfg, "--skills-dir", _dir });

        Assert.Equal(new[] { "--skills-dir", _dir }, merged);
    }

    // ----- Variables -----

    [Fact]
    public void Expand_Variable_IsSubstitutedInStringValue()
    {
        string cfg = WriteConfig("""
        {
          "variables": { "root": "C:/models" },
          "backend": "ggml_cpu",
          "model": "${root}/a.gguf"
        }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });

        Assert.Equal(new[] { "--backend", "ggml_cpu", "--model", "C:/models/a.gguf" }, result);
    }

    [Fact]
    public void Expand_Variable_CanReferenceAnotherVariable()
    {
        string cfg = WriteConfig("""
        {
          "variables": { "root": "C:/models", "gemma": "${root}/gemma" },
          "model": "${gemma}/model.gguf"
        }
        """);

        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });

        Assert.Equal(new[] { "--model", "C:/models/gemma/model.gguf" }, result);
    }

    [Fact]
    public void Expand_Variable_FallsBackToEnvironmentVariable()
    {
        string name = "TS_CFG_TEST_ROOT_" + Guid.NewGuid().ToString("N");
        Environment.SetEnvironmentVariable(name, "D:/envmodels");
        try
        {
            string cfg = WriteConfig("{ \"model\": \"${" + name + "}/a.gguf\" }");

            var result = ConfigFileArgs.Expand(new[] { "--config", cfg });
            Assert.Equal(new[] { "--model", "D:/envmodels/a.gguf" }, result);
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, null);
        }
    }

    [Fact]
    public void Expand_UndefinedVariable_ThrowsArgumentException()
    {
        string cfg = WriteConfig("""
        { "model": "${nope}/a.gguf" }
        """);
        var ex = Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", cfg }));
        Assert.Contains("nope", ex.Message);
    }

    // ${name:-fallback}. This is what lets the shipped configs name a model root
    // without hard-coding a drive letter: a Windows path like "C:/models/x.gguf"
    // is NOT rooted on Linux/macOS, so it would be treated as relative and glued
    // onto the config's own directory rather than failing loudly.

    [Fact]
    public void Expand_VariableDefault_UsedWhenNameIsUndefined()
    {
        string cfg = WriteConfig("""
        { "model": "${TS_CFG_NO_SUCH_VAR_12345:-../models}/a.gguf" }
        """);
        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });
        Assert.Equal(new[] { "--model", "../models/a.gguf" }, result);
    }

    [Fact]
    public void Expand_VariableDefault_LosesToAnEnvironmentVariable()
    {
        string name = "TS_CFG_TEST_ROOT_" + Guid.NewGuid().ToString("N");
        Environment.SetEnvironmentVariable(name, "D:/envmodels");
        try
        {
            string cfg = WriteConfig("{ \"model\": \"${" + name + ":-../models}/a.gguf\" }");
            var result = ConfigFileArgs.Expand(new[] { "--config", cfg });
            Assert.Equal(new[] { "--model", "D:/envmodels/a.gguf" }, result);
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, null);
        }
    }

    [Fact]
    public void Expand_VariableDefault_LosesToADeclaredVariable()
    {
        string cfg = WriteConfig("""
        { "variables": { "root": "/declared" }, "model": "${root:-../models}/a.gguf" }
        """);
        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });
        Assert.Equal(new[] { "--model", "/declared/a.gguf" }, result);
    }

    [Fact]
    public void Expand_VariableDefault_UsedWhenEnvironmentVariableIsEmpty()
    {
        // `set VAR=` on Windows leaves an empty value rather than removing it;
        // treating that as "set" would resolve the root to "" and silently build
        // a path off the filesystem root.
        string name = "TS_CFG_TEST_EMPTY_" + Guid.NewGuid().ToString("N");
        Environment.SetEnvironmentVariable(name, "");
        try
        {
            string cfg = WriteConfig("{ \"model\": \"${" + name + ":-../models}/a.gguf\" }");
            var result = ConfigFileArgs.Expand(new[] { "--config", cfg });
            Assert.Equal(new[] { "--model", "../models/a.gguf" }, result);
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, null);
        }
    }

    [Fact]
    public void Expand_VariableDefault_MayItselfReferenceAVariable()
    {
        string cfg = WriteConfig("""
        { "variables": { "base": "/base" }, "model": "${missing:-${base}/models}/a.gguf" }
        """);
        var result = ConfigFileArgs.Expand(new[] { "--config", cfg });
        Assert.Equal(new[] { "--model", "/base/models/a.gguf" }, result);
    }

    [Fact]
    public void Expand_CyclicVariable_ThrowsArgumentException()
    {
        string cfg = WriteConfig("""
        { "variables": { "a": "${b}", "b": "${a}" }, "model": "${a}" }
        """);
        Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", cfg }));
    }

    [Fact]
    public void Expand_Variable_SubstitutedInsideDownloadSpecPath()
    {
        // Pre-create the file so no download is attempted; only the path
        // substitution/resolution is under test.
        string modelDir = Path.Combine(_dir, "m");
        Directory.CreateDirectory(modelDir);
        string modelFile = Path.Combine(modelDir, "a.gguf");
        File.WriteAllText(modelFile, "stub");

        string cfg = WriteConfig($$"""
        {
          "variables": { "root": {{JsonQuote(modelDir)}} },
          "model": { "path": "${root}/a.gguf", "urls": ["http://127.0.0.1:9/never"] }
        }
        """);

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(new[] { "--config", cfg }, sink, interactiveProgress: false);

        Assert.Equal("--model", result[0]);
        Assert.Equal(Path.GetFullPath(modelFile), result[1]);
        Assert.Contains("using cached file", sink.ToString());
    }

    // ----- Auto-download -----

    [Fact]
    public void Expand_DownloadSpec_ExistingFile_UsesCachedWithoutDownloading()
    {
        string modelFile = Path.Combine(_dir, "cached.gguf");
        File.WriteAllText(modelFile, "already here");

        string cfg = WriteConfig($$"""
        { "model": { "path": {{JsonQuote(modelFile)}}, "urls": ["http://127.0.0.1:9/never"] } }
        """);

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(new[] { "--config", cfg }, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--model", Path.GetFullPath(modelFile) }, result);
        Assert.Contains("using cached", sink.ToString());
    }

    [Fact]
    public void Expand_DownloadSpec_MissingFileNoUrls_ThrowsFileNotFound()
    {
        string cfg = WriteConfig($$"""
        { "model": { "path": {{JsonQuote(Path.Combine(_dir, "missing.gguf"))}} } }
        """);
        Assert.Throws<FileNotFoundException>(() =>
            ConfigFileArgs.Expand(new[] { "--config", cfg }, TextWriter.Null, interactiveProgress: false));
    }

    [Fact]
    public void Expand_DownloadSpec_DownloadsFromUrl_ThenReusesLocalCopy()
    {
        byte[] payload = System.Text.Encoding.ASCII.GetBytes("hello-model-bytes");
        using var server = new TinyHttpServer();
        server.AddFile("/model.gguf", payload);

        string dest = Path.Combine(_dir, "downloaded", "model.gguf");
        string cfg = WriteConfig($$"""
        { "model": { "path": {{JsonQuote(dest)}}, "urls": [ {{JsonQuote(server.UrlFor("/model.gguf"))}} ] } }
        """);

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(new[] { "--config", cfg }, sink, interactiveProgress: false);

        Assert.Equal(new[] { "--model", Path.GetFullPath(dest) }, result);
        Assert.True(File.Exists(dest));
        Assert.Equal(payload, File.ReadAllBytes(dest));
        string log = sink.ToString();
        Assert.Contains("downloading from", log);
        Assert.Contains("done", log);
        Assert.Equal(1, server.RequestCount("/model.gguf"));

        // Second run: the file exists, so no second request is made.
        var sink2 = new StringWriter();
        ConfigFileArgs.Expand(new[] { "--config", cfg }, sink2, interactiveProgress: false);
        Assert.Equal(1, server.RequestCount("/model.gguf"));
        Assert.Contains("using cached", sink2.ToString());
    }

    [Fact]
    public void Expand_DownloadSpec_FirstUrlFails_FallsBackToSecond()
    {
        byte[] payload = System.Text.Encoding.ASCII.GetBytes("mirror-two-content");
        using var server = new TinyHttpServer();
        server.AddNotFound("/primary.gguf");
        server.AddFile("/backup.gguf", payload);

        string dest = Path.Combine(_dir, "fallback.gguf");
        string cfg = WriteConfig($$"""
        {
          "model": {
            "path": {{JsonQuote(dest)}},
            "urls": [ {{JsonQuote(server.UrlFor("/primary.gguf"))}}, {{JsonQuote(server.UrlFor("/backup.gguf"))}} ]
          }
        }
        """);

        var sink = new StringWriter();
        var result = ConfigFileArgs.Expand(new[] { "--config", cfg }, sink, interactiveProgress: false);

        Assert.Equal(payload, File.ReadAllBytes(dest));
        string log = sink.ToString();
        Assert.Contains("source failed", log);
        Assert.Contains("trying next source", log);
    }

    [Fact]
    public void Expand_DownloadSpec_AllUrlsFail_ThrowsIOException()
    {
        using var server = new TinyHttpServer();
        server.AddNotFound("/a.gguf");

        string dest = Path.Combine(_dir, "never.gguf");
        string cfg = WriteConfig($$"""
        { "model": { "path": {{JsonQuote(dest)}}, "urls": [ {{JsonQuote(server.UrlFor("/a.gguf"))}} ] } }
        """);

        Assert.Throws<IOException>(() =>
            ConfigFileArgs.Expand(new[] { "--config", cfg }, TextWriter.Null, interactiveProgress: false));
        Assert.False(File.Exists(dest));
    }

    [Fact]
    public void Expand_DownloadSpec_Sha256Mismatch_IsTreatedAsFailure()
    {
        byte[] payload = System.Text.Encoding.ASCII.GetBytes("some-bytes");
        using var server = new TinyHttpServer();
        server.AddFile("/m.gguf", payload);

        string dest = Path.Combine(_dir, "hashed.gguf");
        string cfg = WriteConfig($$"""
        {
          "model": {
            "path": {{JsonQuote(dest)}},
            "urls": [ {{JsonQuote(server.UrlFor("/m.gguf"))}} ],
            "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
          }
        }
        """);

        Assert.Throws<IOException>(() =>
            ConfigFileArgs.Expand(new[] { "--config", cfg }, TextWriter.Null, interactiveProgress: false));
        // A failed transfer must not leave a file behind that a later run would trust.
        Assert.False(File.Exists(dest));
    }

    private static string JsonQuote(string s) =>
        System.Text.Json.JsonSerializer.Serialize(s);

    /// <summary>
    /// Minimal loopback HTTP server for exercising the downloader without a
    /// network dependency. Serves registered byte payloads with a Content-Length
    /// and can return 404 for URL-fallback tests.
    /// </summary>
    private sealed class TinyHttpServer : IDisposable
    {
        private readonly System.Net.HttpListener _listener = new();
        private readonly string _prefix;
        private readonly Dictionary<string, byte[]> _files = new();
        private readonly HashSet<string> _notFound = new();
        private readonly Dictionary<string, int> _hits = new();
        private readonly object _gate = new();

        public TinyHttpServer()
        {
            int port = GetFreePort();
            _prefix = $"http://127.0.0.1:{port}/";
            _listener.Prefixes.Add(_prefix);
            _listener.Start();
            System.Threading.Tasks.Task.Run(Loop);
        }

        public void AddFile(string path, byte[] content)
        {
            lock (_gate) { _files[path] = content; _hits[path] = 0; }
        }

        public void AddNotFound(string path)
        {
            lock (_gate) { _notFound.Add(path); _hits[path] = 0; }
        }

        public string UrlFor(string path) => _prefix.TrimEnd('/') + path;

        public int RequestCount(string path)
        {
            lock (_gate) { return _hits.TryGetValue(path, out int n) ? n : 0; }
        }

        private void Loop()
        {
            while (_listener.IsListening)
            {
                System.Net.HttpListenerContext ctx;
                try { ctx = _listener.GetContext(); }
                catch { return; }

                string path = ctx.Request.Url.AbsolutePath;
                byte[] body = null;
                bool notFound;
                lock (_gate)
                {
                    if (_hits.ContainsKey(path)) _hits[path]++;
                    notFound = _notFound.Contains(path);
                    if (!notFound) _files.TryGetValue(path, out body);
                }

                if (notFound || body == null)
                {
                    ctx.Response.StatusCode = 404;
                    ctx.Response.Close();
                    continue;
                }

                ctx.Response.StatusCode = 200;
                ctx.Response.ContentLength64 = body.Length;
                ctx.Response.OutputStream.Write(body, 0, body.Length);
                ctx.Response.OutputStream.Close();
            }
        }

        private static int GetFreePort()
        {
            var l = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
            l.Start();
            int port = ((System.Net.IPEndPoint)l.LocalEndpoint).Port;
            l.Stop();
            return port;
        }

        public void Dispose()
        {
            try { _listener.Stop(); } catch { }
            try { _listener.Close(); } catch { }
        }
    }

    [Theory]
    [InlineData("lora-scale", "[0.5, 0.9]")]
    [InlineData("lora-config", "[\"a.json\", \"b.json\"]")]
    public void Expand_ALoraScaleOrConfigArray_IsRefused(string key, string value)
    {
        // Each binds to the one --lora before it; an array would bind every value to the last.
        string config = Path.Combine(_dir, "loras.json");
        File.WriteAllText(config, "{ \"lora\": [\"a.safetensors\", \"b.safetensors\"], \"" + key + "\": " + value + " }");

        var ex = Assert.Throws<ArgumentException>(() => ConfigFileArgs.Expand(new[] { "--config", config }, TextWriter.Null, false));
        Assert.Contains("cannot be an array", ex.Message, StringComparison.Ordinal);
    }
}
