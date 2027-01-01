// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Text.Json;
using System.Text.Json.Serialization;

namespace TensorAgent.Core.Settings;

/// <summary>User-controlled settings. Persisted as JSON; every field has a safe default so a
/// missing or older file still loads.</summary>
public sealed class AppSettings
{
    /// <summary>Catalog id of the model the app loads at start and uses for new chats.</summary>
    [JsonPropertyName("selectedModelId")] public string? SelectedModelId { get; set; }

    /// <summary>
    /// The language of the app's own interface: a tag from
    /// <see cref="Sharing.Localization.UiLanguages.Supported"/>, or empty to follow the
    /// system's preferred languages, which is what a first launch does. Only the interface:
    /// the model answers in whatever language it is written to. Written by the Settings
    /// screen alone; the page's settings save keeps what is stored (see
    /// <see cref="Hosting.WebUiRoutes.MapAgent"/>).
    /// </summary>
    [JsonPropertyName("uiLanguage")] public string UiLanguage { get; set; } = string.Empty;

    /// <summary>Whether the model may run programs and skill scripts (the shell tool,
    /// skills_run). Off means the tools are not even declared to the model.</summary>
    [JsonPropertyName("allowCodeExecution")] public bool AllowCodeExecution { get; set; } = true;

    /// <summary>
    /// Whether programs may run without an OS sandbox that confines their writes, where
    /// the host has none. Off by default. Windows is the platform that needs it: its job
    /// object bounds a process tree but cannot confine a file or a socket, so without this
    /// the model is never offered the shell or skill scripts there. The same explicit
    /// choice as the server's <c>--code-exec-unconfined</c>.
    /// </summary>
    [JsonPropertyName("allowUnconfinedExecution")] public bool AllowUnconfinedExecution { get; set; }

    /// <summary>Whether programs and scripts may reach the network (package installs, HTTP).
    /// Enforced in-process by the shell's builtins and Python's audit hook.</summary>
    /// <summary>
    /// Hosts code may reach when <see cref="AllowNetwork"/> is on. Empty means any
    /// host, which is the default: a list is a narrowing the user opts into, not a
    /// default that would quietly break every fetch the first time someone enables
    /// the network. Matched by exact name or as a parent domain.
    /// </summary>
    [JsonPropertyName("networkHosts")] public List<string> NetworkHosts { get; set; } = new();

    [JsonPropertyName("allowNetwork")] public bool AllowNetwork { get; set; } = false;


    /// <summary>Generation cap sent as maxTokens; the Web UI's server default is 20000,
    /// which is far past what a phone should decode in one turn.</summary>
    [JsonPropertyName("maxTokens")] public int MaxTokens { get; set; } = 2048;

    /// <summary>Default state of the Reasoning toggle for new chats.</summary>
    [JsonPropertyName("thinkByDefault")] public bool ThinkByDefault { get; set; } = false;

    /// <summary>
    /// The reasoning-effort level new chats think at: <c>low</c>, <c>medium</c>, <c>high</c> or <c>xhigh</c>, or empty
    /// for the model's own default. Sent as the chat's <c>reasoning_effort</c> while reasoning is on; how a model
    /// carries it out is the server's (TensorSharp.Server.ReasoningEffortSupport).
    /// </summary>
    [JsonPropertyName("reasoningEffort")] public string ReasoningEffort { get; set; } = string.Empty;

    /// <summary>
    /// <see cref="ReasoningEffort"/> as a request names it, or null for the model's default -- also for a value no
    /// level is spelled as (a hand-edited file), which a request would be refused for.
    /// </summary>
    public string? ReasoningEffortLevel()
        => TensorSharp.Runtime.ReasoningEffort.TryNormalize(ReasoningEffort, out string? level) ? level : null;

    /// <summary>Override of the catalog entry's context length (0 = catalog default).</summary>
    [JsonPropertyName("contextLength")] public int ContextLength { get; set; }

    /// <summary>
    /// How precisely the K/V cache is stored: <c>f16</c>, <c>q8_0</c> or <c>q4_0</c>.
    ///
    /// <para>
    /// The cache, not the weights. On a phone it is often the larger half of what a
    /// loaded model costs -- a 32k window is gigabytes, and on Metal every token is
    /// charged twice (see <see cref="Hosting.EngineMemoryPolicy"/>) -- so dropping it
    /// from 16 to 4 bits per value buys back more memory than any weight choice left
    /// on the table. q4_0 by default because that is the trade a phone should make.
    /// </para>
    /// <para>
    /// A REQUEST, not a guarantee. Entries that a quantized cache slows down for little
    /// memory keep their own format (<see cref="Catalog.CatalogModel.KeepsKvCacheDtype"/>:
    /// Gemma 4, Qwen4, Qwen3.8 Flash Next), and architectures whose attention cannot read
    /// the format refuse it at load and use f16 (GLM-5.3 Flash, Muse Spark; GPT-OSS for
    /// q4_0, and for q8_0 outside the GGML backends).
    /// Read at model construction, so a change applies to the next model that loads.
    /// </para>
    /// </summary>
    [JsonPropertyName("kvCacheDtype")] public string KvCacheDtype { get; set; } = "q4_0";

    /// <summary>Skills selected by default for new chats.</summary>
    [JsonPropertyName("defaultSkills")] public List<string> DefaultSkills { get; set; } = new();

    /// <summary>
    /// Whether the skills feature is available at all.
    ///
    /// <para>
    /// Off is not "no skill is ticked": no skill is declared to the model, so a turn
    /// costs nothing for the roster and nothing can decide to read one. That is the
    /// point — every bundled skill (ten today) announces itself in every prompt, which is thousands
    /// of tokens on a phone, and a user who wants a plain chat model should be able to
    /// have one.
    /// </para>
    /// </summary>
    [JsonPropertyName("skillsEnabled")] public bool SkillsEnabled { get; set; } = true;

    /// <summary>
    /// Whether the model may delegate parts of a turn to sub-agents: the
    /// <c>spawn_agent</c> family of tools and the coordination prompt that comes with
    /// them.
    ///
    /// <para>
    /// On by default, because that is what the app did before there was a switch. A
    /// sub-agent is a separate conversation on the loaded model, with its own session
    /// and generation state beside the chat's, and while this is on every prompt of a
    /// model that can call tools also declares the five coordination tools, whether or
    /// not it delegates. On a phone both cost memory and time, and a user who wants a
    /// single agent should be able to have one. Off means the tools are not declared at
    /// all, exactly as on a server started with <c>--no-multi-agent</c>. Applied to the
    /// running app at once; it takes effect on the next message.
    /// </para>
    /// </summary>
    [JsonPropertyName("multiAgentEnabled")] public bool MultiAgentEnabled { get; set; } = true;

    /// <summary>Keep the screen awake while generating.</summary>
    /// <summary>
    /// BCP-47 language the speech recogniser listens in, or empty to follow the
    /// device. iOS recognises ONE language per session -- it does not detect which
    /// one is being spoken -- so a bilingual user has to be able to say which, and
    /// the device language is only ever right for one of them.
    /// </summary>
    [JsonPropertyName("speechLanguage")] public string SpeechLanguage { get; set; } = string.Empty;

    /// <summary>The voice of spoken replies and of calls, or empty: the model's own. It is kept while a model without it is loaded.</summary>
    [JsonPropertyName("speechVoice")] public string SpeechVoice { get; set; } = string.Empty;

    [JsonPropertyName("keepAwakeWhileGenerating")] public bool KeepAwakeWhileGenerating { get; set; } = true;

    /// <summary>Allow model downloads over cellular.</summary>
    [JsonPropertyName("allowCellularDownloads")] public bool AllowCellularDownloads { get; set; } = false;

    /// <summary>Whether the optional projector/draft files are downloaded with a model.</summary>
    [JsonPropertyName("downloadOptionalFiles")] public bool DownloadOptionalFiles { get; set; } = true;

    /// <summary>Absolute folder containing downloaded models, one subfolder per catalog
    /// entry. Empty uses the installation's default model folder. Changing it leaves
    /// existing files in their previous location. Updated through
    /// <see cref="Hosting.AgentAppHost.SetModelCacheDirectory"/> or the dedicated
    /// settings route so validation happens before the setting is saved.</summary>
    [JsonPropertyName("modelCacheDirectory")] public string ModelCacheDirectory { get; set; } = string.Empty;

    /// <summary>
    /// Speculative decoding: draft a few tokens ahead (the model's draft head when it
    /// is downloaded, otherwise a lookup over the conversation's own tokens) and
    /// verify them in one forward. Same output, fewer forwards; the engine parks it
    /// by itself while it is not paying. Applied to the running engine at once.
    /// </summary>
    [JsonPropertyName("speculativeDecoding")] public bool SpeculativeDecoding { get; set; } = true;

    /// <summary>Per-turn wall-clock limit for a single tool call, seconds.</summary>
    [JsonPropertyName("toolTimeoutSeconds")] public int ToolTimeoutSeconds { get; set; } = 120;

    /// <summary>
    /// Faster edits with small reference photos: an edit asks the image model to keep a reference photo near its own
    /// size, down to <see cref="Hosting.ImageTurns.FastReferenceFloor"/> pixels on its short side, instead of scaling it
    /// up to the model's own 1024. Only MiniMax-H3-Image takes it (IImageGenerationModel.ReferenceFloorRange); other
    /// models are asked as before. Off by default: the model was trained on 1024-pixel references, and a smaller one
    /// can change how a picture is framed (docs/models/minimax-h3-image.md, Reference floor). Written by the Settings
    /// screen alone; the page's settings save keeps what is stored.
    /// </summary>
    [JsonPropertyName("fastImageReferences")] public bool FastImageReferences { get; set; }

    /// <summary>
    /// The LoRA plug-ins (<see cref="Catalog.LoraCatalog"/>) applied to every picture the
    /// image model makes, in the order they were turned on. Applied before the next picture,
    /// not to one already being made. An id this build does not know is kept and skipped:
    /// a newer build sharing these settings may have chosen it. Written only by the LoRA
    /// sheet's routes: the page's settings save keeps what is stored (see
    /// <see cref="Hosting.WebUiRoutes.MapAgent"/>). A null list or entry, which only a
    /// hand-edited file holds, reads as nothing chosen.
    /// </summary>
    [JsonPropertyName("imageLoras")]
    public List<ImageLoraChoice> ImageLoras
    {
        get => _imageLoras;
        set => _imageLoras = value?.Where(c => c is not null && !string.IsNullOrWhiteSpace(c.Id)).ToList() ?? new();
    }

    private List<ImageLoraChoice> _imageLoras = new();

    /// <summary>
    /// The catalog MCP servers that are on (<see cref="TensorSharp.AgentHost.Mcp.McpCatalog"/> ids), in
    /// the order they were turned on: started at launch, their tools offered in every chat. Saved by the
    /// MCP sheet's route (<see cref="Hosting.WebUiRoutes.MapMcp"/>), which starts or stops the server too.
    /// </summary>
    [JsonPropertyName("mcpServers")]
    public List<string> McpServers
    {
        get => _mcpServers;
        set => _mcpServers = value?.Where(id => !string.IsNullOrWhiteSpace(id))
            .Distinct(StringComparer.OrdinalIgnoreCase).ToList() ?? new();
    }

    private List<string> _mcpServers = new();

    public AppSettings Clone()
    {
        var clone = (AppSettings)MemberwiseClone();
        clone.ImageLoras = ImageLoras.ToList();
        clone.McpServers = McpServers.ToList();
        return clone;
    }

    /// <summary>
    /// The settings a desktop install starts from: the phone's defaults with its memory
    /// trades undone. The KV cache is 8-bit rather than 4-bit (near-lossless: Qwen3.5 9B,
    /// Muse Glimmer 1.5 and Nemotron 3.5 Lightning decoded about 1% slower from it than from
    /// FP16; entries that lose more, and models that cannot read one, use FP16 whatever this
    /// says), a reply may run to 8,192 tokens, which a
    /// reasoning model can spend before its answer starts, and a command gets five
    /// minutes, which a package or browser install on a desktop needs. Used only when
    /// there is no settings file yet: what the user saves always wins.
    /// </summary>
    public static AppSettings DesktopDefaults() => new()
    {
        KvCacheDtype = "q8_0",
        MaxTokens = 8192,
        ToolTimeoutSeconds = 300,
    };
}

/// <summary>Loads and saves <see cref="AppSettings"/> atomically at a fixed path.</summary>
public sealed class SettingsStore
{
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true };
    private readonly object _lock = new();
    private readonly Func<AppSettings> _defaults;

    public string Path { get; }

    /// <param name="path">The settings file.</param>
    /// <param name="defaults">What a missing or unreadable file reads as; the phone's
    /// <see cref="AppSettings"/> defaults when null.</param>
    public SettingsStore(string path, Func<AppSettings>? defaults = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        Path = System.IO.Path.GetFullPath(path);
        _defaults = defaults ?? (() => new AppSettings());
    }

    public AppSettings Load()
    {
        lock (_lock)
        {
            if (!File.Exists(Path))
                return _defaults();
            try
            {
                using FileStream stream = File.OpenRead(Path);
                return JsonSerializer.Deserialize<AppSettings>(stream, Json) ?? _defaults();
            }
            catch (JsonException)
            {
                return _defaults();
            }
        }
    }

    public void Save(AppSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        lock (_lock)
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(Path)!);
            string tmp = Path + ".tmp";
            using (FileStream stream = File.Create(tmp))
                JsonSerializer.Serialize(stream, settings, Json);
            File.Move(tmp, Path, overwrite: true);
        }
    }

    /// <summary>
    /// Load, change and save as one step. Separate <see cref="Load"/> and <see cref="Save"/>
    /// calls from two threads can interleave, and the second save then puts back what the
    /// first one changed: the page's routes run concurrently.
    /// </summary>
    /// <param name="change">Given the stored settings; returns the settings to save, or
    /// null to leave the file as it is.</param>
    /// <returns>The settings stored after the call.</returns>
    public AppSettings Update(Func<AppSettings, AppSettings?> change)
    {
        ArgumentNullException.ThrowIfNull(change);
        lock (_lock)
        {
            AppSettings current = Load();
            if (change(current) is not { } next)
                return current;
            Save(next);
            return next;
        }
    }
}

/// <summary>One LoRA plug-in the user turned on, and how strongly it applies.</summary>
/// <param name="Id">A <see cref="Catalog.CatalogLora.Id"/>.</param>
/// <param name="Strength">The strength chosen for a plug-in whose strength is adjustable;
/// ignored for a speed plug-in, which is always used at its own.</param>
public sealed record ImageLoraChoice(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("strength")] float Strength);
