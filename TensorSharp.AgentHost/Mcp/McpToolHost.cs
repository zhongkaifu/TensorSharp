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
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Logging;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>One MCP tool as the model sees it.</summary>
    /// <param name="Name">The name the model calls: <c>mcp__{server}__{tool}</c>, as Codex spells it.</param>
    /// <param name="Server">The configured server's name.</param>
    /// <param name="Tool">The tool's own name on that server.</param>
    /// <param name="Declaration">Its declaration, with the server's description and input schema.</param>
    public sealed record McpTool(string Name, string Server, string Tool, ToolFunction Declaration);

    /// <summary>
    /// The tools of every MCP server the operator configured (<c>--mcp-config</c>), offered to the model
    /// beside the host's own and answered by calling the server. This is how a browser (Playwright MCP),
    /// a desktop (a computer-use server), an issue tracker or any other system an MCP server fronts
    /// becomes reachable, as in Codex, without a tool of its own in this host.
    ///
    /// <para>
    /// The servers are the operator's: they run with the host's own permissions, outside the code
    /// sandbox, as Codex runs them, and every tool they list is offered unless the configuration's
    /// <c>enabledTools</c> / <c>disabledTools</c> filter it out. A server that does not start is reported
    /// as a warning and contributes no tools; the others still do.
    /// </para>
    /// </summary>
    public sealed class McpToolHost : IAsyncDisposable
    {
        /// <summary>Codex's namespace prefix and delimiter: <c>mcp__server__tool</c>.</summary>
        public const string NamePrefix = "mcp__";

        private const string Delimiter = "__";

        /// <summary>
        /// The longest name offered. Codex allows 128; 64 is what OpenAI-compatible function names
        /// allow, and these names reach clients that echo tool calls back.
        /// </summary>
        internal const int MaxNameLength = 64;

        private const int HashLength = 12;

        private readonly Dictionary<string, McpClient> _clients;
        private readonly ILogger? _logger;
        private volatile IReadOnlyDictionary<string, McpTool> _tools = new Dictionary<string, McpTool>(StringComparer.Ordinal);
        private volatile IReadOnlyList<ToolFunction> _declarations = Array.Empty<ToolFunction>();
        private int _imageCounter;

        private McpToolHost(IEnumerable<McpClient> clients, ILogger? logger)
        {
            _clients = clients.ToDictionary(client => client.Config.Name, StringComparer.Ordinal);
            _logger = logger;
        }

        /// <summary>The servers' tools by model name.</summary>
        public IReadOnlyDictionary<string, McpTool> Tools => _tools;

        /// <summary>The declarations to offer the model, in a stable order (so the prompt prefix is stable too).</summary>
        public IReadOnlyList<ToolFunction> Declarations => _declarations;

        /// <summary>Whether any server contributed a tool.</summary>
        public bool HasTools => _declarations.Count > 0;

        /// <summary>The names of the servers that answered, and how many tools each offers.</summary>
        public IReadOnlyDictionary<string, int> ToolCounts =>
            _tools.Values.GroupBy(tool => tool.Server, StringComparer.Ordinal)
                .ToDictionary(group => group.Key, group => group.Count(), StringComparer.Ordinal);

        /// <summary>
        /// Connect to every configured server at once and list its tools. A server that fails is
        /// logged with the reason and left out; the call itself never fails for one.
        /// </summary>
        public static async Task<McpToolHost> StartAsync(
            McpConfig config, ILogger? logger = null, CancellationToken cancellationToken = default,
            HttpMessageHandler? httpHandler = null)
        {
            ArgumentNullException.ThrowIfNull(config);
            foreach (string key in config.IgnoredKeys)
                logger?.LogWarning(LogEventIds.HostConfiguration,
                    "mcp.config-key-ignored key={Key} - this host does not read it", key);

            var host = new McpToolHost(config.Servers.Select(server => new McpClient(server, logger, httpHandler)), logger);
            var listed = await Task.WhenAll(host._clients.Values.Select(async client =>
            {
                try
                {
                    await client.ConnectAsync(cancellationToken).ConfigureAwait(false);
                    using var startup = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                    startup.CancelAfter(client.Config.StartupTimeout);
                    IReadOnlyList<McpToolInfo> tools = await client.ListToolsAsync(startup.Token).ConfigureAwait(false);
                    client.ToolsChanged += () => host.Refresh(client);
                    logger?.LogInformation(LogEventIds.McpServerConnected,
                        "mcp.server-connected name={Server} server={ServerInfo} protocol={Protocol} tools={Tools}",
                        client.Config.Name, client.ServerInfo ?? "?", client.ProtocolVersion ?? "?", tools.Count);
                    return (client, tools);
                }
                // Whatever goes wrong with one server costs only its tools; only the caller's own
                // cancellation stops the start.
                catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
                {
                    logger?.LogWarning(LogEventIds.McpServerUnavailable,
                        "mcp.server-unavailable name={Server} reason={Reason} - its tools are not offered",
                        client.Config.Name, ex is OperationCanceledException
                            ? $"listing its tools took longer than {McpConfig.Seconds(client.Config.StartupTimeout)} s"
                            : ex.Message);
                    return (client, (IReadOnlyList<McpToolInfo>)Array.Empty<McpToolInfo>());
                }
            })).ConfigureAwait(false);

            host.Publish(listed.ToDictionary(entry => entry.client.Config.Name, entry => entry.Item2, StringComparer.Ordinal));
            return host;
        }

        private readonly object _publishGate = new();
        private Dictionary<string, IReadOnlyList<McpToolInfo>> _listed = new(StringComparer.Ordinal);

        private void Publish(Dictionary<string, IReadOnlyList<McpToolInfo>> listed)
        {
            lock (_publishGate)
            {
                _listed = listed;
                var tools = new List<(string Server, McpToolInfo Info)>();
                foreach ((string server, IReadOnlyList<McpToolInfo> infos) in listed.OrderBy(pair => pair.Key, StringComparer.Ordinal))
                {
                    McpServerConfig config = _clients[server].Config;
                    foreach (McpToolInfo info in infos.OrderBy(info => info.Name, StringComparer.Ordinal))
                        if (config.Allows(info.Name))
                            tools.Add((server, info));
                }

                IReadOnlyList<string> names = ModelNames(tools.Select(tool => (tool.Server, tool.Info.Name)).ToArray());
                var byName = new Dictionary<string, McpTool>(StringComparer.Ordinal);
                var declarations = new List<ToolFunction>();
                for (int i = 0; i < tools.Count; i++)
                {
                    ToolFunction declaration = Declare(names[i], tools[i].Server, tools[i].Info);
                    byName[names[i]] = new McpTool(names[i], tools[i].Server, tools[i].Info.Name, declaration);
                    declarations.Add(declaration);
                }
                _tools = byName;
                _declarations = declarations;
            }
        }

        /// <summary>List a server's tools again after it said they changed.</summary>
        private void Refresh(McpClient client) => _ = Task.Run(async () =>
        {
            try
            {
                using var limit = new CancellationTokenSource(client.Config.StartupTimeout);
                IReadOnlyList<McpToolInfo> tools = await client.ListToolsAsync(limit.Token).ConfigureAwait(false);
                lock (_publishGate)
                {
                    var listed = new Dictionary<string, IReadOnlyList<McpToolInfo>>(_listed, StringComparer.Ordinal)
                    {
                        [client.Config.Name] = tools,
                    };
                    Publish(listed);
                }
            }
            catch (Exception ex) when (ex is McpException or OperationCanceledException or JsonException or ObjectDisposedException)
            {
                _logger?.LogWarning(LogEventIds.McpServerUnavailable,
                    "mcp.tools-refresh-failed name={Server} reason={Reason} - keeping its earlier tools", client.Config.Name, ex.Message);
            }
        });

        /// <summary>
        /// The model-visible names for (server, tool) pairs: <c>mcp__{server}__{tool}</c> with every
        /// character outside <c>[A-Za-z0-9_-]</c> replaced by <c>_</c>. A name over
        /// <see cref="MaxNameLength"/>, or one two pairs would share once sanitized, ends in a hash of
        /// the pair instead, so every name is unique and the same pair always gets the same name.
        /// </summary>
        internal static IReadOnlyList<string> ModelNames(IReadOnlyList<(string Server, string Tool)> pairs)
        {
            var bases = pairs.Select(pair => NamePrefix + Sanitize(pair.Server) + Delimiter + Sanitize(pair.Tool)).ToArray();
            var counts = bases.GroupBy(name => name, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(group => group.Key, group => group.Count(), StringComparer.OrdinalIgnoreCase);
            var names = new string[pairs.Count];
            var used = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < pairs.Count; i++)
            {
                string name = bases[i];
                if (name.Length > MaxNameLength || counts[name] > 1)
                {
                    string hash = Hash(pairs[i].Server + "\0" + pairs[i].Tool);
                    name = name[..Math.Min(name.Length, MaxNameLength - HashLength - 1)] + "_" + hash;
                }
                for (int attempt = 1; !used.Add(name); attempt++)
                    name = name[..Math.Min(name.Length, MaxNameLength - HashLength - 1)] + "_"
                        + Hash(pairs[i].Server + "\0" + pairs[i].Tool + "\0" + attempt.ToString(CultureInfo.InvariantCulture));
                names[i] = name;
            }
            return names;
        }

        internal static string Sanitize(string value)
        {
            var sb = new StringBuilder(value.Length);
            foreach (char c in value)
                sb.Append(char.IsAsciiLetterOrDigit(c) || c is '_' or '-' ? c : '_');
            return sb.Length == 0 ? "_" : sb.ToString();
        }

        private static string Hash(string value) =>
            Convert.ToHexString(SHA1.HashData(Encoding.UTF8.GetBytes(value)))[..HashLength].ToLowerInvariant();

        private static ToolFunction Declare(string name, string server, McpToolInfo info)
        {
            string description = string.IsNullOrWhiteSpace(info.Description)
                ? $"The '{info.Name}' tool of the '{server}' MCP server."
                : info.Description.Trim();
            string json = "{\"name\":" + JsonSerializer.Serialize(name)
                + ",\"description\":" + JsonSerializer.Serialize(description)
                + ",\"parameters\":" + info.InputSchemaJson + "}";
            ToolFunction declaration;
            try
            {
                declaration = ToolFunction.ParseList(json)[0];
            }
            catch (JsonException)
            {
                declaration = new ToolFunction { Name = name, Description = description };
            }
            // A schema with no properties still says the tool takes an object.
            declaration.ParametersSchemaJson ??= info.InputSchemaJson;
            return declaration;
        }

        /// <summary>Whether <paramref name="name"/> is one of the servers' tools.</summary>
        public bool Owns(string? name) => name != null && _tools.ContainsKey(name);

        /// <summary>
        /// Call the tool <paramref name="call"/> names on its server and turn the answer into a tool
        /// result: the text it returned, an image saved into <paramref name="workspace"/> (when there is
        /// one) and named, and the server's error as a failed call the model can read.
        /// </summary>
        public SkillToolResult Execute(ToolCall call, SessionWorkspace? workspace, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(call);
            if (!_tools.TryGetValue(call.Name ?? string.Empty, out McpTool? tool))
                return SkillToolResult.Failure($"'{call.Name}' is not a tool of any MCP server on this host.");
            McpClient client = _clients[tool.Server];
            string arguments = JsonSerializer.Serialize(call.Arguments ?? new Dictionary<string, object?>());
            var clock = Stopwatch.StartNew();
            try
            {
                JsonElement result = client.CallToolAsync(tool.Tool, arguments, cancellationToken)
                    .GetAwaiter().GetResult();
                (bool ok, string text) = FormatResult(result, tool, workspace);
                _logger?.LogInformation(LogEventIds.McpToolCalled,
                    "mcp.tool-called server={Server} tool={Tool} ok={Ok} ms={Elapsed} chars={Chars}",
                    tool.Server, tool.Tool, ok, clock.ElapsedMilliseconds, text.Length);
                return ok ? SkillToolResult.Success(text) : new SkillToolResult(false, "Error: " + text, null, null);
            }
            catch (Exception ex) when (ex is McpException or TimeoutException or JsonException or ObjectDisposedException)
            {
                _logger?.LogWarning(LogEventIds.McpToolCalled,
                    "mcp.tool-failed server={Server} tool={Tool} ms={Elapsed} reason={Reason}",
                    tool.Server, tool.Tool, clock.ElapsedMilliseconds, ex.Message);
                return SkillToolResult.Failure($"the '{tool.Server}' MCP server's {tool.Tool} call failed: {ex.Message}");
            }
        }

        /// <summary>
        /// The text a <c>CallToolResult</c> gives the model: its text items in order; an image or audio
        /// item as a note (with the file it was saved to); an embedded resource's text, or a note for a
        /// binary one; the structured content when there is no text at all.
        /// </summary>
        internal (bool Ok, string Text) FormatResult(JsonElement result, McpTool tool, SessionWorkspace? workspace)
        {
            bool isError = result.ValueKind == JsonValueKind.Object
                && result.TryGetProperty("isError", out JsonElement error) && error.ValueKind == JsonValueKind.True;
            var parts = new List<string>();
            if (result.ValueKind == JsonValueKind.Object
                && result.TryGetProperty("content", out JsonElement content) && content.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement item in content.EnumerateArray())
                {
                    string type = Str(item, "type") ?? string.Empty;
                    switch (type)
                    {
                        case "text":
                            parts.Add(Str(item, "text") ?? string.Empty);
                            break;
                        case "image":
                        case "audio":
                            parts.Add(SaveMedia(item, type, tool, workspace));
                            break;
                        case "resource":
                            if (item.TryGetProperty("resource", out JsonElement resource) && resource.ValueKind == JsonValueKind.Object)
                            {
                                string uri = Str(resource, "uri") ?? "(no uri)";
                                if (Str(resource, "text") is { } resourceText)
                                    parts.Add($"[resource {uri}]\n{resourceText}");
                                else
                                    parts.Add($"[binary resource {uri} ({Str(resource, "mimeType") ?? "unknown type"}); not shown]");
                            }
                            break;
                        case "resource_link":
                            parts.Add($"[link: {Str(item, "name") ?? Str(item, "uri") ?? "resource"} {Str(item, "uri")}]".TrimEnd());
                            break;
                        default:
                            parts.Add($"[{(type.Length == 0 ? "untyped" : type)} content; not shown]");
                            break;
                    }
                }
            }
            if (parts.Count == 0 && result.ValueKind == JsonValueKind.Object
                && result.TryGetProperty("structuredContent", out JsonElement structured))
                parts.Add(structured.GetRawText());
            string text = string.Join("\n", parts);
            if (text.Length == 0)
                text = isError ? "the tool reported an error with no message." : "(the tool returned no content)";
            return (!isError, text);
        }

        private string SaveMedia(JsonElement item, string type, McpTool tool, SessionWorkspace? workspace)
        {
            string mime = Str(item, "mimeType") ?? (type == "image" ? "image/png" : "audio/wav");
            string? data = Str(item, "data");
            byte[] bytes;
            try
            {
                bytes = data == null ? Array.Empty<byte>() : Convert.FromBase64String(data);
            }
            catch (FormatException)
            {
                return $"[{type} ({mime}) that was not valid base64; not shown]";
            }
            string size = bytes.Length >= 1024
                ? (bytes.Length / 1024.0).ToString("0.#", CultureInfo.InvariantCulture) + " KB"
                : bytes.Length.ToString(CultureInfo.InvariantCulture) + " bytes";
            if (workspace == null || bytes.Length == 0)
                return $"[{type} ({mime}, {size}); not shown]";
            // Its return says whether anything had to be rebuilt; a failure shows up as the write's own.
            workspace.TryEnsureDirectories();
            string extension = mime switch
            {
                "image/png" => ".png",
                "image/jpeg" => ".jpg",
                "image/gif" => ".gif",
                "image/webp" => ".webp",
                "audio/wav" or "audio/x-wav" => ".wav",
                "audio/mpeg" => ".mp3",
                _ => ".bin",
            };
            int n = Interlocked.Increment(ref _imageCounter);
            string relative = "mcp/" + Sanitize(tool.Server) + "-" + Sanitize(tool.Tool) + "-"
                + n.ToString(CultureInfo.InvariantCulture) + extension;
            try
            {
                string full = Path.Combine(workspace.WorkDirectory, relative.Replace('/', Path.DirectorySeparatorChar));
                Directory.CreateDirectory(Path.GetDirectoryName(full)!);
                File.WriteAllBytes(full, bytes);
                return $"[{type} ({mime}, {size}) saved as {relative}]";
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return $"[{type} ({mime}, {size}); could not be saved: {ex.Message}]";
            }
        }

        private static string? Str(JsonElement obj, string name) =>
            obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String
                ? value.GetString()
                : null;

        public async ValueTask DisposeAsync()
        {
            foreach (McpClient client in _clients.Values)
            {
                try
                {
                    await client.DisposeAsync().ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    _logger?.LogDebug(ex, "mcp.dispose-failed name={Server}", client.Config.Name);
                }
            }
        }
    }
}
