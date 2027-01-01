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
    /// One server the host knows: whether it answered, how many tools it offers, and why it did not
    /// (<paramref name="Error"/>) when it did not. <paramref name="Notice"/> is what the person at this
    /// machine still has to allow for a connected server to work.
    /// </summary>
    public sealed record McpServerStatus(string Name, bool Connected, int Tools, string? Error, string? ServerInfo,
        McpTransportKind Transport, McpAccessNotice? Notice = null);

    /// <summary>
    /// The tools of every MCP server the operator configured (<c>--mcp-config</c>), offered to the model
    /// beside the host's own and answered by calling the server. This is how a browser (Playwright MCP),
    /// an issue tracker or any other system an MCP server fronts becomes reachable, as in Codex, without a
    /// tool of its own in this host; the desktop is reached by a server of this program itself
    /// (<see cref="McpBuiltinServers"/>).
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

        // Replaced, never changed in place, under _publishGate: a reader sees one whole set.
        private volatile Dictionary<string, McpClient> _clients;
        private volatile Dictionary<string, string> _failures = new(StringComparer.Ordinal);
        private readonly ILogger? _logger;
        private volatile IReadOnlyDictionary<string, McpTool> _tools = new Dictionary<string, McpTool>(StringComparer.Ordinal);
        private volatile IReadOnlyList<ToolFunction> _declarations = Array.Empty<ToolFunction>();
        private int _imageCounter;

        // A view (Only) shares its parent's servers and offers the tools of some of them.
        private readonly McpToolHost? _parent;
        private readonly IReadOnlySet<string>? _only;

        private McpToolHost(IEnumerable<McpClient> clients, ILogger? logger)
        {
            _clients = clients.ToDictionary(client => client.Config.Name, StringComparer.Ordinal);
            _logger = logger;
        }

        private McpToolHost(McpToolHost parent, IReadOnlySet<string> only)
        {
            _parent = parent;
            _only = only;
            _clients = parent._clients;
            _logger = parent._logger;
        }

        /// <summary>A host with no servers yet, for one that adds them as they are chosen (<see cref="AddAsync"/>).</summary>
        public static McpToolHost CreateEmpty(ILogger? logger = null) => new(Array.Empty<McpClient>(), logger);

        /// <summary>The servers' tools by model name.</summary>
        public IReadOnlyDictionary<string, McpTool> Tools => _parent == null
            ? _tools
            : _parent.Tools.Where(pair => _only!.Contains(pair.Value.Server))
                .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);

        /// <summary>The declarations to offer the model, in a stable order (so the prompt prefix is stable too).</summary>
        public IReadOnlyList<ToolFunction> Declarations
        {
            get
            {
                if (_parent == null)
                    return _declarations;
                IReadOnlyDictionary<string, McpTool> tools = _parent.Tools;
                return _parent.Declarations
                    .Where(declaration => tools.TryGetValue(declaration.Name, out McpTool? tool) && _only!.Contains(tool.Server))
                    .ToList();
            }
        }

        /// <summary>Whether any server contributed a tool.</summary>
        public bool HasTools => Declarations.Count > 0;

        /// <summary>The names of the servers that answered, and how many tools each offers.</summary>
        public IReadOnlyDictionary<string, int> ToolCounts =>
            Tools.Values.GroupBy(tool => tool.Server, StringComparer.Ordinal)
                .ToDictionary(group => group.Key, group => group.Count(), StringComparer.Ordinal);

        /// <summary>Every server this host was given, in name order: connected or not, and why not.</summary>
        public IReadOnlyList<McpServerStatus> Servers
        {
            get
            {
                McpToolHost root = _parent ?? this;
                IReadOnlyDictionary<string, int> counts = root.ToolCounts;
                Dictionary<string, string> failures = root._failures;
                return root._clients.Values
                    .Where(client => _only == null || _only.Contains(client.Config.Name))
                    .OrderBy(client => client.Config.Name, StringComparer.Ordinal)
                    .Select(client => new McpServerStatus(client.Config.Name,
                        !failures.ContainsKey(client.Config.Name),
                        counts.TryGetValue(client.Config.Name, out int n) ? n : 0,
                        failures.TryGetValue(client.Config.Name, out string? error) ? error : null,
                        client.ServerInfo, client.Config.Transport, client.BuiltinServer?.Notice))
                    .ToList();
            }
        }

        /// <summary>Whether a server of this name has been added (connected or not).</summary>
        public bool Has(string server) => (_parent ?? this)._clients.ContainsKey(server);

        /// <summary>
        /// A host that offers only the tools of <paramref name="servers"/> (names it does not know are
        /// ignored) and answers only their calls. It shares this host's connections: disposing it closes
        /// nothing, and a server added to or removed from this host shows up in it at once.
        /// </summary>
        public McpToolHost Only(IEnumerable<string> servers)
        {
            ArgumentNullException.ThrowIfNull(servers);
            return new McpToolHost(_parent ?? this, new HashSet<string>(servers, StringComparer.Ordinal));
        }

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
            var listed = await Task.WhenAll(host._clients.Values.Select(client => host.ConnectAndListAsync(client, cancellationToken)))
                .ConfigureAwait(false);

            lock (host._publishGate)
            {
                host._failures = listed.Where(entry => entry.Error != null)
                    .ToDictionary(entry => entry.Client.Config.Name, entry => entry.Error!, StringComparer.Ordinal);
                host.Publish(listed.ToDictionary(entry => entry.Client.Config.Name, entry => entry.Tools, StringComparer.Ordinal));
            }
            return host;
        }

        /// <summary>
        /// Connect one more server and offer its tools, replacing (and closing) a server of the same name.
        /// A server that does not start is kept, with the reason, in <see cref="Servers"/> and offers no
        /// tools; the call fails only for the caller's own cancellation.
        /// </summary>
        public Task<McpServerStatus> AddAsync(McpServerConfig config, CancellationToken cancellationToken = default,
            HttpMessageHandler? httpHandler = null)
        {
            ArgumentNullException.ThrowIfNull(config);
            return AddAsync(new McpClient(config, _logger, httpHandler), cancellationToken);
        }

        /// <summary>
        /// Have the system ask the person for the permission a built-in server's
        /// <see cref="McpServerStatus.Notice"/> names. It may show the system's own dialog, so it is only
        /// for a person's click on the server's switch, never for a start, a saved setting or a tool call.
        /// </summary>
        public void RequestAccess(string server)
        {
            if ((_parent ?? this)._clients.TryGetValue(server, out McpClient? client))
                client.BuiltinServer?.RequestAccess();
        }

        internal async Task<McpServerStatus> AddAsync(McpClient client, CancellationToken cancellationToken)
        {
            if (_parent != null)
                throw new InvalidOperationException("Add a server to the host, not to a view of it.");
            McpServerConfig config = client.Config;
            lock (_publishGate)
            {
                ObjectDisposedException.ThrowIf(_closed, this);
                _adding.Add(client);
            }
            IReadOnlyList<McpToolInfo> tools;
            string? error;
            try
            {
                (_, tools, error) = await ConnectAndListAsync(client, cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                lock (_publishGate)
                    _adding.Remove(client);
            }
            McpClient? replaced;
            lock (_publishGate)
            {
                ObjectDisposedException.ThrowIf(_closed, this);   // (this host's end has closed the client, or is closing it)
                _clients.TryGetValue(config.Name, out replaced);
                _clients = new Dictionary<string, McpClient>(_clients, StringComparer.Ordinal) { [config.Name] = client };
                var failures = new Dictionary<string, string>(_failures, StringComparer.Ordinal);
                failures.Remove(config.Name);
                if (error != null)
                    failures[config.Name] = error;
                _failures = failures;
                Publish(new Dictionary<string, IReadOnlyList<McpToolInfo>>(_listed, StringComparer.Ordinal) { [config.Name] = tools });
            }
            if (replaced != null)
                await CloseAsync(replaced).ConfigureAwait(false);
            return Servers.First(status => status.Name == config.Name);
        }

        /// <summary>Stop offering a server's tools and close it. Returns whether there was one of that name.</summary>
        public async Task<bool> RemoveAsync(string server)
        {
            if (_parent != null)
                throw new InvalidOperationException("Remove a server from the host, not from a view of it.");
            McpClient? removed;
            lock (_publishGate)
            {
                if (!_clients.TryGetValue(server, out removed))
                    return false;
                var clients = new Dictionary<string, McpClient>(_clients, StringComparer.Ordinal);
                clients.Remove(server);
                _clients = clients;
                var failures = new Dictionary<string, string>(_failures, StringComparer.Ordinal);
                failures.Remove(server);
                _failures = failures;
                var listed = new Dictionary<string, IReadOnlyList<McpToolInfo>>(_listed, StringComparer.Ordinal);
                listed.Remove(server);
                Publish(listed);
            }
            _logger?.LogInformation(LogEventIds.McpServerConnected, "mcp.server-removed name={Server}", server);
            await CloseAsync(removed).ConfigureAwait(false);
            return true;
        }

        private async Task<(McpClient Client, IReadOnlyList<McpToolInfo> Tools, string? Error)> ConnectAndListAsync(
            McpClient client, CancellationToken cancellationToken)
        {
            try
            {
                await client.ConnectAsync(cancellationToken).ConfigureAwait(false);
                using var startup = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                startup.CancelAfter(client.Config.StartupTimeout);
                IReadOnlyList<McpToolInfo> tools = await client.ListToolsAsync(startup.Token).ConfigureAwait(false);
                client.ToolsChanged += () => Refresh(client);
                _logger?.LogInformation(LogEventIds.McpServerConnected,
                    "mcp.server-connected name={Server} server={ServerInfo} protocol={Protocol} tools={Tools}",
                    client.Config.Name, client.ServerInfo ?? "?", client.ProtocolVersion ?? "?", tools.Count);
                if (client.BuiltinServer?.Notice is { } notice)
                    _logger?.LogWarning(LogEventIds.McpServerUnavailable,
                        "mcp.server-needs-access name={Server} reason={Reason}", client.Config.Name, notice.Text);
                return (client, tools, null);
            }
            // Whatever goes wrong with one server costs only its tools; only the caller's own
            // cancellation stops the start.
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
            {
                string reason = ex is OperationCanceledException
                    ? $"listing its tools took longer than {McpConfig.Seconds(client.Config.StartupTimeout)} s"
                    : ex.Message;
                _logger?.LogWarning(LogEventIds.McpServerUnavailable,
                    "mcp.server-unavailable name={Server} reason={Reason} - its tools are not offered",
                    client.Config.Name, reason);
                return (client, Array.Empty<McpToolInfo>(), reason);
            }
        }

        private async Task CloseAsync(McpClient client)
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

        private readonly object _publishGate = new();
        private Dictionary<string, IReadOnlyList<McpToolInfo>> _listed = new(StringComparer.Ordinal);

        // Under _publishGate: the servers that still start, which nobody is offered yet but which end with this host, and whether it has ended.
        private readonly HashSet<McpClient> _adding = new();
        private bool _closed;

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
                    // A server removed or replaced since its notice keeps nothing of the old one.
                    if (!_clients.TryGetValue(client.Config.Name, out McpClient? current) || !ReferenceEquals(current, client))
                        return;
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
        public bool Owns(string? name) => name != null && Tools.ContainsKey(name);

        /// <summary>
        /// Call the tool <paramref name="call"/> names on its server and turn the answer into a tool
        /// result: the text it returned, an image saved into <paramref name="workspace"/> (when there is
        /// one) and named, and the server's error as a failed call the model can read.
        /// </summary>
        /// <param name="keepPicture">For a model that sees: takes the result's first picture and gives the file to
        /// show it from (<see cref="SkillToolContext.KeepPicture"/>).</param>
        /// <param name="conversation">The conversation that calls (<see cref="SkillToolContext.Conversation"/>).</param>
        public SkillToolResult Execute(ToolCall call, SessionWorkspace? workspace, CancellationToken cancellationToken,
            int maxChars = 0, Func<byte[], string?>? keepPicture = null, string conversation = "")
        {
            ArgumentNullException.ThrowIfNull(call);
            if (!Tools.TryGetValue(call.Name ?? string.Empty, out McpTool? tool))
                return SkillToolResult.Failure($"'{call.Name}' is not a tool of any MCP server on this host.");
            if (_parent != null)
                return _parent.Execute(call, workspace, cancellationToken, maxChars, keepPicture, conversation);
            if (!_clients.TryGetValue(tool.Server, out McpClient? client))
                return SkillToolResult.Failure($"the '{tool.Server}' MCP server was turned off.");
            string arguments = JsonSerializer.Serialize(call.Arguments ?? new Dictionary<string, object?>());
            var clock = Stopwatch.StartNew();
            try
            {
                JsonElement result = client.CallToolAsync(tool.Tool, arguments, cancellationToken, conversation)
                    .GetAwaiter().GetResult();
                (bool ok, string text, string? picture) = FormatResult(result, tool, workspace, keepPicture);
                int returned = text.Length;
                // One call's share of the window, as Codex bounds every tool output: the head and the
                // tail of a whole article or page, the middle marked as cut. What is left of the window
                // after several such calls is the caller's to fit (ToolResultContextBudget).
                text = SkillTextBudget.TruncateMiddle(text, maxChars);
                _logger?.LogInformation(LogEventIds.McpToolCalled,
                    "mcp.tool-called server={Server} tool={Tool} ok={Ok} ms={Elapsed} chars={Chars} kept={Kept} picture={Picture}",
                    tool.Server, tool.Tool, ok, clock.ElapsedMilliseconds, returned, text.Length, picture != null);
                return new SkillToolResult(ok, ok ? text : "Error: " + text, null, null) { Picture = picture };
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
        /// binary one; the structured content when there is no text at all. The first image that
        /// <paramref name="keepPicture"/> takes is the picture to show beside the text.
        /// </summary>
        internal (bool Ok, string Text, string? Picture) FormatResult(JsonElement result, McpTool tool, SessionWorkspace? workspace,
            Func<byte[], string?>? keepPicture = null)
        {
            string? picture = null;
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
                            parts.Add(SaveMedia(item, type, tool, workspace, keepPicture, ref picture));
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
            return (!isError, text, picture);
        }

        private string SaveMedia(JsonElement item, string type, McpTool tool, SessionWorkspace? workspace,
            Func<byte[], string?>? keepPicture, ref string? picture)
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
            bool shown = type == "image" && picture == null && bytes.Length > 0 && (picture = keepPicture?.Invoke(bytes)) != null;
            if (shown && workspace == null)
                return $"[{type} ({mime}, {size})]";
            if (workspace == null || bytes.Length == 0)
                // Said as what happened: the call worked and made an image. A bare "[image ...; not shown]"
                // read to Qwen4-35B-A3B (temperature 0, no system prompt) as if nothing had come back, and it
                // answered the user's request with a greeting.
                return $"[the tool succeeded and returned {Article(type)} {type} ({mime}, {size}); this request keeps no files, so it is not shown]";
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

        private static string Article(string word) => word.Length > 0 && "aeiou".Contains(word[0]) ? "an" : "a";

        private static string? Str(JsonElement obj, string name) =>
            obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String
                ? value.GetString()
                : null;

        /// <summary>
        /// Close every server, those that are still starting too; none can be added afterwards. A view (<see cref="Only"/>) closes
        /// nothing: its servers are its parent's.
        /// </summary>
        public async ValueTask DisposeAsync()
        {
            if (_parent != null)
                return;
            McpClient[] clients;
            lock (_publishGate)
            {
                _closed = true;
                clients = _clients.Values.Concat(_adding).ToArray();
                _clients = new Dictionary<string, McpClient>(StringComparer.Ordinal);
            }
            // All at once: each one has two seconds to leave by itself, and a host that is quitting does not have them for every server in turn.
            await Task.WhenAll(clients.Select(CloseAsync)).ConfigureAwait(false);
        }
    }
}
