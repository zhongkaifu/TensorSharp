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
using System.Reflection;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>
    /// Something a catalog server needs before it can start: a value from the user, such as an access token
    /// (<paramref name="EnvVar"/>), or a program installed on this machine, such as FFmpeg
    /// (<paramref name="Program"/>).
    /// </summary>
    /// <param name="EnvVar">The environment variable that carries the value; null for a program.</param>
    /// <param name="Label">What it is, for a person.</param>
    /// <param name="Url">Where to get one.</param>
    /// <param name="Optional">The server starts without it (with lower limits, say).</param>
    /// <param name="Program">A program the server runs, looked for as its launcher is (<see cref="McpLaunchers.Locate"/>).</param>
    /// <param name="GitWorkspace">The workspace must be a Git repository (the git server opens it and exits if it is not).</param>
    public sealed record McpCatalogRequirement(string? EnvVar, string Label, string? Url, bool Optional, string? Program = null,
        bool GitWorkspace = false);

    /// <summary>
    /// One server of the built-in catalog: a published MCP server, pinned to a version that passed this
    /// repository's end-to-end check with a real model (eng/agent-harness/mcp-catalog), with what it
    /// needs to start.
    /// </summary>
    public sealed class McpCatalogEntry
    {
        /// <summary>The name it is chosen by (<c>--mcp fetch</c>) and its tools are named after (<c>mcp__fetch__fetch</c>).</summary>
        public string Id { get; init; } = string.Empty;

        public string Name { get; init; } = string.Empty;

        public string Description { get; init; } = string.Empty;

        /// <summary>web, browser, files, code, docs, knowledge, memory, reasoning, utility.</summary>
        public string Category { get; init; } = string.Empty;

        public string Maintainer { get; init; } = string.Empty;

        public string License { get; init; } = string.Empty;

        public string Homepage { get; init; } = string.Empty;

        /// <summary>What runs it on this machine: <c>node</c> (npx), <c>uv</c> (uvx), or <c>none</c> for a remote server.</summary>
        public string Runtime { get; init; } = "none";

        /// <summary>A server on someone else's machine: every call (and what it carries) leaves this one.</summary>
        public bool Remote { get; init; }

        /// <summary>A local server that reaches the internet on the model's behalf (fetching a URL, say).</summary>
        public bool UsesNetwork { get; init; }

        /// <summary>Its arguments name <c>${workspace}</c>: it works on files in the directory the host gives it.</summary>
        public bool UsesWorkspace { get; init; }

        public IReadOnlyList<McpCatalogRequirement> Requires { get; init; } = Array.Empty<McpCatalogRequirement>();

        /// <summary>The server object, in the <c>mcpServers</c> format of <c>--mcp-config</c>.</summary>
        public string ServerJson { get; init; } = "{}";

        /// <summary>Whether it is a local process (stdio) rather than a remote server (Streamable HTTP).</summary>
        public bool IsStdio => Runtime != "none";

        /// <summary>The program a local server starts with (<c>npx</c>, <c>uvx</c>, ...); null for a remote one.</summary>
        public string? Command => McpCatalog.CommandOf(ServerJson);

        /// <summary>Where it comes from: <c>catalog</c>, or <c>custom</c> for a server the user added.</summary>
        public string Source { get; init; } = "catalog";

        /// <summary>A catalog server whose server object the user edited (<see cref="McpUserServers"/>).</summary>
        public bool Customized { get; init; }

        /// <summary>
        /// Arguments added when the host runs as root on Linux (a container, a cloud VM): Chrome will not start as
        /// root with its sandbox on, so the browser servers take <c>--no-sandbox</c> there, as Playwright's own
        /// container images do. Elsewhere they are not added.
        /// </summary>
        public IReadOnlyList<string> ArgsWhenRoot { get; init; } = Array.Empty<string>();
    }

    /// <summary>
    /// One row of an MCP server list as a UI shows it: a catalog server (on or off) or a server of the
    /// host's own configuration file, with what it is and whether it is running.
    /// </summary>
    /// <param name="Source"><c>catalog</c>, <c>custom</c> (added by the user) or <c>config</c> (a <c>--mcp-config</c> file's).</param>
    /// <param name="Customized">A catalog server the user edited.</param>
    /// <param name="Editable">Whether this host can edit and delete it (not a <c>--mcp-config</c> file's server).</param>
    public sealed record McpListedServer(
        string Id, string Name, string Description, string Category, string Maintainer, string License,
        string Homepage, bool Catalog, bool Remote, bool UsesNetwork, bool UsesWorkspace, string Transport,
        bool Enabled, bool Connected, int Tools, string? Error, string? Unavailable,
        IReadOnlyList<McpCatalogRequirement> Requires, string Source = "catalog", bool Customized = false,
        bool Editable = false);

    /// <summary>
    /// The MCP servers a user can turn on by name (<c>--mcp</c>, the Web UI's MCP list, TensorAgent's
    /// MCP sheet) without writing a configuration file. Each one is free to use, published by its
    /// maintainer, and pinned to the version this repository tested.
    /// </summary>
    public static class McpCatalog
    {
        /// <summary>The flag and variable that turn catalog servers on, by id, separated by commas.</summary>
        public const string Flag = "--mcp";

        public const string EnvVar = "TS_MCP";

        /// <summary>The placeholder in a catalog server's arguments for the directory it works in.</summary>
        public const string WorkspacePlaceholder = "${workspace}";

        /// <summary>
        /// The placeholder for the directory a server keeps its own data in (a memory file, downloaded
        /// papers): <c>&lt;state root&gt;/&lt;id&gt;</c>, created when the server is configured.
        /// </summary>
        public const string StatePlaceholder = "${state}";

        /// <summary>Where servers keep their data unless the host says otherwise: <c>~/.tensorsharp/mcp</c>.</summary>
        public static string DefaultStateRoot =>
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".tensorsharp", "mcp");

        private static readonly Lazy<IReadOnlyList<McpCatalogEntry>> s_entries = new(Load);

        /// <summary>Every catalog server, in catalog order.</summary>
        public static IReadOnlyList<McpCatalogEntry> Entries => s_entries.Value;

        public static McpCatalogEntry? Find(string id) =>
            Entries.FirstOrDefault(entry => string.Equals(entry.Id, id?.Trim(), StringComparison.OrdinalIgnoreCase));

        /// <summary>
        /// Split a <c>--mcp</c> value (<c>fetch,time</c>) into catalog entries.
        /// </summary>
        /// <exception cref="ArgumentException">An id is not in the catalog; the message lists the ids that are.</exception>
        public static IReadOnlyList<McpCatalogEntry> ParseSelection(string? value)
        {
            var chosen = new List<McpCatalogEntry>();
            if (string.IsNullOrWhiteSpace(value))
                return chosen;
            foreach (string part in value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                McpCatalogEntry entry = Find(part) ?? throw new ArgumentException(
                    $"{Flag}: '{part}' is not a catalog MCP server. Known: {string.Join(", ", Entries.Select(e => e.Id))}.");
                if (!chosen.Contains(entry))
                    chosen.Add(entry);
            }
            return chosen;
        }

        /// <summary>
        /// Why <paramref name="entry"/> cannot start here, or null when it can: a local server on a
        /// platform that cannot start processes, its launcher (npx, uvx, or a user server's own command) or a
        /// program it needs (FFmpeg) found neither on PATH nor where installers put it
        /// (<see cref="McpLaunchers"/>), or a required value missing from the environment.
        /// </summary>
        /// <param name="onPath">Whether a program can be found; default <see cref="McpLaunchers.Locate"/>.</param>
        /// <param name="workspace">The directory file servers work in, when the caller knows it.</param>
        public static string? Unavailable(McpCatalogEntry entry, Func<string, string?>? environment = null,
            bool canStartProcesses = true, Func<string, bool>? onPath = null, string? workspace = null)
        {
            ArgumentNullException.ThrowIfNull(entry);
            environment ??= Environment.GetEnvironmentVariable;
            onPath ??= name => McpLaunchers.Locate(name, environment) != null;
            if (entry.IsStdio && !canStartProcesses)
                return "it runs as a local program, which this device cannot start";
            if (entry.IsStdio && entry.Command is { Length: > 0 } command && !onPath(command))
                return command switch
                {
                    "npx" => "it needs Node.js (npx), found neither on PATH nor where Node.js installers put it: https://nodejs.org",
                    "uvx" => "it needs uv (uvx), found neither on PATH nor in ~/.local/bin: https://docs.astral.sh/uv/",
                    _ => $"its command '{command}' was found neither on PATH nor where installers put programs",
                };
            foreach (McpCatalogRequirement need in entry.Requires)
            {
                if (need.GitWorkspace)
                {
                    if (!string.IsNullOrWhiteSpace(workspace) && !IsGitRepository(workspace))
                        return $"its workspace, {Path.GetFullPath(workspace)}, is not a Git repository: run git init there, "
                            + "or start the host in a repository";
                }
                else if (need.Program is { Length: > 0 } program)
                {
                    if (!need.Optional && !onPath(program))
                        return $"it needs {need.Label} ({program}), found neither on PATH nor where installers put it"
                            + (need.Url != null ? ": " + need.Url : string.Empty);
                }
                else if (!need.Optional && need.EnvVar != null && string.IsNullOrEmpty(environment(need.EnvVar)))
                    return $"it needs {need.Label} in {need.EnvVar}";
            }
            return null;
        }

        /// <summary>Whether <paramref name="directory"/> is the top of a Git repository (has <c>.git</c>, a directory or a worktree's file).</summary>
        public static bool IsGitRepository(string directory)
        {
            string git = Path.Combine(directory, ".git");
            return Directory.Exists(git) || File.Exists(git);
        }

        /// <summary>The <c>command</c> of a server object, or null for a remote server or JSON that has none.</summary>
        internal static string? CommandOf(string serverJson)
        {
            try
            {
                using JsonDocument doc = JsonDocument.Parse(serverJson, new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
                return doc.RootElement.ValueKind == JsonValueKind.Object
                    && doc.RootElement.TryGetProperty("command", out JsonElement command) && command.ValueKind == JsonValueKind.String
                    ? command.GetString()
                    : null;
            }
            catch (JsonException)
            {
                return null;
            }
        }

        /// <summary>
        /// The server configuration for <paramref name="entry"/>: its server object with
        /// <c>${workspace}</c> replaced by <paramref name="workspace"/>, <c>${state}</c> by its own directory
        /// under <paramref name="stateRoot"/> (default <see cref="DefaultStateRoot"/>) and <c>${env:NAME}</c>
        /// by the environment, checked as a <c>--mcp-config</c> entry would be. An optional requirement left
        /// unset drops the argument or header that names it.
        /// </summary>
        /// <exception cref="ArgumentException">A required value is missing or the result is not a valid server.</exception>
        /// <param name="runningAsRoot">Whether the host runs as root on Linux; default: asks the system.</param>
        public static McpServerConfig ToServerConfig(McpCatalogEntry entry, string? workspace,
            Func<string, string?>? environment = null, string? stateRoot = null, bool? runningAsRoot = null)
        {
            ArgumentNullException.ThrowIfNull(entry);
            environment ??= Environment.GetEnvironmentVariable;
            string json = entry.ServerJson;
            if (entry.UsesWorkspace)
            {
                if (string.IsNullOrWhiteSpace(workspace))
                    throw new ArgumentException($"MCP server '{entry.Id}' works on a directory, and none was given.");
                json = Substitute(json, WorkspacePlaceholder, Path.GetFullPath(workspace));
            }
            if (json.Contains(StatePlaceholder, StringComparison.Ordinal))
            {
                string state = Path.Combine(Path.GetFullPath(stateRoot ?? DefaultStateRoot), entry.Id);
                Directory.CreateDirectory(state);
                json = Substitute(json, StatePlaceholder, state);
            }
            json = DropUnsetOptional(json, entry, environment);
            McpConfig config = McpConfig.Parse("{\"mcpServers\":{" + JsonSerializer.Serialize(entry.Id) + ":" + json + "}}",
                $"the MCP catalog's '{entry.Id}'", environment);
            McpServerConfig server = config.Servers.Single();
            if (entry.ArgsWhenRoot.Count > 0 && server.Transport == McpTransportKind.Stdio
                && (runningAsRoot ?? (OperatingSystem.IsLinux() && Environment.IsPrivilegedProcess)))
                server = new McpServerConfig
                {
                    Name = server.Name,
                    Transport = server.Transport,
                    Command = server.Command,
                    Args = server.Args.Concat(entry.ArgsWhenRoot.Where(arg => !server.Args.Contains(arg))).ToArray(),
                    Env = server.Env,
                    EnvVars = server.EnvVars,
                    Cwd = server.Cwd,
                    Url = server.Url,
                    Headers = server.Headers,
                    EnabledTools = server.EnabledTools,
                    DisabledTools = server.DisabledTools,
                    StartupTimeout = server.StartupTimeout,
                    ToolTimeout = server.ToolTimeout,
                };
            return server;
        }

        // The placeholder replaced by a path, escaped as the JSON string it lands in.
        private static string Substitute(string json, string placeholder, string path) =>
            json.Replace(placeholder, JsonSerializer.Serialize(path)[1..^1], StringComparison.Ordinal);

        // An optional token (a higher rate limit, say) goes in a header or argument that names it; with the
        // variable unset that header or argument is left out instead of failing the whole server.
        private static string DropUnsetOptional(string json, McpCatalogEntry entry, Func<string, string?> environment)
        {
            var unset = entry.Requires.Where(need => need.Optional && need.EnvVar != null && string.IsNullOrEmpty(environment(need.EnvVar)))
                .Select(need => "${env:" + need.EnvVar + "}").ToList();
            if (unset.Count == 0)
                return json;
            using JsonDocument doc = JsonDocument.Parse(json);
            using var stream = new MemoryStream();
            using (var writer = new Utf8JsonWriter(stream))
            {
                writer.WriteStartObject();
                foreach (JsonProperty property in doc.RootElement.EnumerateObject())
                {
                    if (property.Name is "headers" or "env" && property.Value.ValueKind == JsonValueKind.Object)
                    {
                        writer.WritePropertyName(property.Name);
                        writer.WriteStartObject();
                        foreach (JsonProperty item in property.Value.EnumerateObject())
                            if (!unset.Any(token => item.Value.GetString()?.Contains(token, StringComparison.Ordinal) == true))
                                item.WriteTo(writer);
                        writer.WriteEndObject();
                    }
                    else if (property.Name == "args" && property.Value.ValueKind == JsonValueKind.Array)
                    {
                        writer.WritePropertyName("args");
                        writer.WriteStartArray();
                        foreach (JsonElement arg in property.Value.EnumerateArray())
                            if (!unset.Any(token => arg.GetString()?.Contains(token, StringComparison.Ordinal) == true))
                                arg.WriteTo(writer);
                        writer.WriteEndArray();
                    }
                    else
                        property.WriteTo(writer);
                }
                writer.WriteEndObject();
            }
            return System.Text.Encoding.UTF8.GetString(stream.ToArray());
        }

        /// <summary>
        /// The servers <c>--mcp-config</c> (<paramref name="file"/>) and <c>--mcp</c>
        /// (<paramref name="chosen"/>) name together, or null when neither names one. A catalog server
        /// that cannot start here, or whose id a server of the file already uses, is an error: it was
        /// asked for by name.
        /// </summary>
        /// <exception cref="ArgumentException">The message says which server and why.</exception>
        public static McpConfig? Combine(McpConfig? file, IReadOnlyList<McpCatalogEntry> chosen, string workspace,
            Func<string, string?>? environment = null, bool canStartProcesses = true, string? stateRoot = null)
        {
            environment ??= Environment.GetEnvironmentVariable;
            if (chosen.Count == 0)
                return file;
            var servers = new List<McpServerConfig>(file?.Servers ?? Array.Empty<McpServerConfig>());
            foreach (McpCatalogEntry entry in chosen)
            {
                if (servers.Any(server => string.Equals(server.Name, entry.Id, StringComparison.Ordinal)))
                    throw new ArgumentException(
                        $"{Flag} {entry.Id}: {McpConfig.Flag} already names a server '{entry.Id}'. Use one or the other.");
                if (Unavailable(entry, environment, canStartProcesses, workspace: workspace) is { } reason)
                    throw new ArgumentException($"{Flag} {entry.Id}: {reason}.");
                servers.Add(ToServerConfig(entry, workspace, environment, stateRoot));
            }
            return new McpConfig { Servers = servers, IgnoredKeys = file?.IgnoredKeys ?? Array.Empty<string>() };
        }

        /// <summary>
        /// The list a UI shows: every catalog server, in catalog order, marked on when <paramref name="host"/>
        /// has it, then the host's other servers (those of a configuration file).
        /// </summary>
        public static IReadOnlyList<McpListedServer> List(McpToolHost? host, bool canStartProcesses = true,
            Func<string, string?>? environment = null)
        {
            var status = (host?.Servers ?? Array.Empty<McpServerStatus>())
                .ToDictionary(server => server.Name, StringComparer.Ordinal);
            var rows = new List<McpListedServer>();
            foreach (McpCatalogEntry entry in Entries)
            {
                status.Remove(entry.Id, out McpServerStatus? running);
                rows.Add(new McpListedServer(entry.Id, entry.Name, entry.Description, entry.Category, entry.Maintainer,
                    entry.License, entry.Homepage, Catalog: true, entry.Remote, entry.UsesNetwork, entry.UsesWorkspace,
                    entry.IsStdio ? "stdio" : "http", Enabled: running != null, Connected: running?.Connected == true,
                    running?.Tools ?? 0, running?.Error, Unavailable(entry, environment, canStartProcesses), entry.Requires));
            }
            foreach (McpServerStatus other in status.Values.OrderBy(server => server.Name, StringComparer.Ordinal))
                rows.Add(new McpListedServer(other.Name, other.Name, other.ServerInfo ?? string.Empty, "custom",
                    string.Empty, string.Empty, string.Empty, Catalog: false,
                    Remote: other.Transport == McpTransportKind.Http, UsesNetwork: false, UsesWorkspace: false,
                    other.Transport == McpTransportKind.Http ? "http" : "stdio", Enabled: true, other.Connected,
                    other.Tools, other.Error, Unavailable: null, Array.Empty<McpCatalogRequirement>()));
            return rows;
        }

        /// <summary>
        /// Turn catalog server <paramref name="id"/> on in <paramref name="host"/> (connecting it) or off
        /// (closing it). Turning off also works for a server of the configuration file.
        /// </summary>
        /// <exception cref="ArgumentException">An unknown id, or a server that cannot start here (the message says why).</exception>
        public static async Task<McpServerStatus?> SwitchAsync(McpToolHost host, string id, bool on, string? workspace,
            bool canStartProcesses = true, Func<string, string?>? environment = null,
            CancellationToken cancellationToken = default, string? stateRoot = null)
        {
            ArgumentNullException.ThrowIfNull(host);
            if (!on)
            {
                await host.RemoveAsync(id).ConfigureAwait(false);
                return null;
            }
            McpCatalogEntry entry = Find(id) ?? throw new ArgumentException($"'{id}' is not a catalog MCP server.");
            if (Unavailable(entry, environment, canStartProcesses, workspace: workspace) is { } reason)
                throw new ArgumentException($"MCP server '{entry.Id}' cannot start: {reason}.");
            return await host.AddAsync(ToServerConfig(entry, workspace, environment, stateRoot), cancellationToken).ConfigureAwait(false);
        }

        /// <summary>Whether <paramref name="program"/> can be started here: on PATH or where installers put it.</summary>
        public static bool OnPath(string program, Func<string, string?>? environment = null) =>
            McpLaunchers.Locate(program, environment) != null;

        internal static IReadOnlyList<McpCatalogEntry> Parse(string json)
        {
            using JsonDocument doc = JsonDocument.Parse(json, new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip });
            var entries = new List<McpCatalogEntry>();
            foreach (JsonElement item in doc.RootElement.GetProperty("servers").EnumerateArray())
            {
                var requires = new List<McpCatalogRequirement>();
                if (item.TryGetProperty("requires", out JsonElement needs))
                    foreach (JsonElement need in needs.EnumerateArray())
                        requires.Add(new McpCatalogRequirement(Str(need, "env"),
                            need.GetProperty("label").GetString()!, Str(need, "url"),
                            need.TryGetProperty("optional", out JsonElement optional) && optional.GetBoolean(),
                            Str(need, "program"),
                            need.TryGetProperty("gitWorkspace", out JsonElement gitWorkspace) && gitWorkspace.GetBoolean()));
                JsonElement server = item.GetProperty("server");
                entries.Add(new McpCatalogEntry
                {
                    Id = item.GetProperty("id").GetString()!,
                    Name = item.GetProperty("name").GetString()!,
                    Description = item.GetProperty("description").GetString()!,
                    Category = item.GetProperty("category").GetString()!,
                    Maintainer = Str(item, "maintainer") ?? string.Empty,
                    License = Str(item, "license") ?? string.Empty,
                    Homepage = Str(item, "homepage") ?? string.Empty,
                    Runtime = Str(item, "runtime") ?? "none",
                    Remote = item.TryGetProperty("remote", out JsonElement remote) && remote.GetBoolean(),
                    UsesNetwork = item.TryGetProperty("usesNetwork", out JsonElement network) && network.GetBoolean(),
                    UsesWorkspace = server.GetRawText().Contains(WorkspacePlaceholder, StringComparison.Ordinal),
                    ArgsWhenRoot = item.TryGetProperty("argsWhenRoot", out JsonElement rootArgs) && rootArgs.ValueKind == JsonValueKind.Array
                        ? rootArgs.EnumerateArray().Select(arg => arg.GetString()!).ToArray()
                        : Array.Empty<string>(),
                    Requires = requires,
                    ServerJson = server.GetRawText(),
                });
            }
            return entries;
        }

        private static IReadOnlyList<McpCatalogEntry> Load()
        {
            Assembly assembly = typeof(McpCatalog).Assembly;
            string name = assembly.GetManifestResourceNames().Single(n => n.EndsWith("mcp-catalog.json", StringComparison.Ordinal));
            using Stream stream = assembly.GetManifestResourceStream(name)!;
            using var reader = new StreamReader(stream);
            return Parse(reader.ReadToEnd());
        }

        private static string? Str(JsonElement obj, string name) =>
            obj.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    }
}
