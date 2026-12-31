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
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Runtime.Logging;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>What saving a server did: whether it started, and anything in its object this host does not read.</summary>
    /// <param name="Id">The server's name.</param>
    /// <param name="Status">Its state when saving started or restarted it; null when it was left off.</param>
    /// <param name="Warnings">Keys of its object this host does not read (Cline's <c>autoApprove</c>, say).</param>
    /// <param name="Error">Why it was not saved, or why it was saved but could not start.</param>
    public sealed record McpSaveResult(string Id, McpServerStatus? Status, IReadOnlyList<string> Warnings, string? Error);

    /// <summary>
    /// The MCP servers a host knows and the actions a UI offers on them: the built-in catalog, the servers the
    /// user added or edited (<see cref="McpUserServers"/>), and those of a <c>--mcp-config</c> file, each on or
    /// off in <see cref="Host"/>. The server's Web UI, the CLI's <c>/mcp</c> and TensorAgent's MCP sheet all go
    /// through it, so a server added in one behaves as it does in the others.
    ///
    /// <list type="bullet">
    /// <item>A <b>custom</b> server is one the user added: any local command or remote URL, saved in the store.</item>
    /// <item><b>Editing</b> a catalog server saves the user's copy under the same id; it replaces the catalog's
    /// object (its arguments, keys, tool filters) until it is <b>restored</b>.</item>
    /// <item><b>Deleting</b> a custom server forgets it; deleting a catalog server takes it off the list (and
    /// drops any edit), until it is restored.</item>
    /// <item>A <c>--mcp-config</c> file's servers can be turned on and off but are edited in that file.</item>
    /// </list>
    /// Saving a server checks its object as <c>--mcp-config</c> would and, when it is new or running, (re)starts
    /// it, so the answer says whether it works.
    /// </summary>
    public sealed class McpServerRegistry
    {
        private readonly Dictionary<string, McpServerConfig> _fixed;
        private readonly Func<string, string?> _environment;
        private readonly ILogger? _logger;
        private readonly bool _ownFolders;

        /// <param name="host">The servers that are on.</param>
        /// <param name="store">The user's servers; null for a host that offers the catalog only.</param>
        /// <param name="workspace">The directory file servers (filesystem, git) work in.</param>
        /// <param name="canStartProcesses">False on a device that cannot start local programs (a phone).</param>
        /// <param name="stateRoot">Where servers keep their data (<c>${state}</c>); default <see cref="McpCatalog.DefaultStateRoot"/>.</param>
        /// <param name="configFile">The servers of a <c>--mcp-config</c> file, which this registry does not edit.</param>
        /// <param name="ownFolders">A local server that names no <c>cwd</c> runs in its own directory (<c>${state}</c>). For an app,
        /// which nobody starts in a folder of their choice: a Mac app's directory is the app itself, and the pages that a browser's
        /// server wrote there broke the app's signature. Otherwise it runs in the directory the host was started in.</param>
        public McpServerRegistry(McpToolHost host, McpUserServers? store, string? workspace, bool canStartProcesses = true,
            string? stateRoot = null, McpConfig? configFile = null, Func<string, string?>? environment = null, ILogger? logger = null,
            bool ownFolders = false)
        {
            _ownFolders = ownFolders;
            Host = host ?? throw new ArgumentNullException(nameof(host));
            Store = store;
            Workspace = workspace;
            CanStartProcesses = canStartProcesses;
            StateRoot = stateRoot;
            _fixed = (configFile?.Servers ?? Array.Empty<McpServerConfig>())
                .GroupBy(server => server.Name, StringComparer.Ordinal)
                .ToDictionary(group => group.Key, group => group.Last(), StringComparer.Ordinal);
            _environment = environment ?? Environment.GetEnvironmentVariable;
            _logger = logger;
        }

        public McpToolHost Host { get; }

        public McpUserServers? Store { get; }

        public string? Workspace { get; }

        public bool CanStartProcesses { get; }

        public string? StateRoot { get; }

        /// <summary>
        /// Raised after a catalog or custom server was turned on or off (not a <c>--mcp-config</c> one), so the
        /// host can remember it: the server host records it in the store, TensorAgent in its settings.
        /// </summary>
        public event Action<string, bool>? Switched;

        /// <summary>Whether <paramref name="id"/> is a <c>--mcp-config</c> file's server.</summary>
        public bool IsConfigFileServer(string id) => _fixed.ContainsKey(id);

        // ------------------------------------------------------------------ definitions

        /// <summary>
        /// The server <paramref name="id"/> names, as it would start: the user's own or edited one, else the
        /// catalog's (unless the user removed it); null for an unknown id or a <c>--mcp-config</c> one.
        /// </summary>
        public McpCatalogEntry? Find(string id) => Resolve(id, Store);

        /// <summary>As <see cref="Find"/>, for a host that has no registry yet (the startup flags).</summary>
        public static McpCatalogEntry? Resolve(string id, McpUserServers? store)
        {
            if (string.IsNullOrWhiteSpace(id))
                return null;
            id = id.Trim();
            McpCatalogEntry? catalog = McpCatalog.Find(id);
            McpUserServer? saved = store?.Find(catalog?.Id ?? id);
            if (catalog != null)
            {
                if (saved != null)
                    return Entry(saved, catalog);
                return store?.RemovedCatalogServers.Contains(catalog.Id) == true ? null : catalog;
            }
            return saved == null ? null : Entry(saved, null);
        }

        /// <summary>Every server a user can turn on: the catalog's (as edited, without those removed), then the user's own.</summary>
        public IReadOnlyList<McpCatalogEntry> Definitions => All(Store);

        private static IReadOnlyList<McpCatalogEntry> All(McpUserServers? store)
        {
            var entries = new List<McpCatalogEntry>();
            foreach (McpCatalogEntry catalog in McpCatalog.Entries)
                if (Resolve(catalog.Id, store) is { } entry)
                    entries.Add(entry);
            foreach (McpUserServer saved in store?.Servers ?? Array.Empty<McpUserServer>())
                if (McpCatalog.Find(saved.Id) == null)
                    entries.Add(Entry(saved, null));
            return entries;
        }

        /// <summary>
        /// Split a <c>--mcp</c> value (<c>fetch,my-docs</c>) into servers: catalog ids and the user's own.
        /// </summary>
        /// <exception cref="ArgumentException">An id names no server; the message lists those that exist.</exception>
        public static IReadOnlyList<McpCatalogEntry> ParseSelection(string? value, McpUserServers? store)
        {
            var chosen = new List<McpCatalogEntry>();
            if (string.IsNullOrWhiteSpace(value))
                return chosen;
            foreach (string part in value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                // Named on the command line, a catalog server starts even if the user took it off their list.
                McpCatalogEntry entry = Resolve(part, store) ?? McpCatalog.Find(part) ?? throw new ArgumentException(
                    $"{McpCatalog.Flag}: '{part}' is not an MCP server of the catalog or of yours. Known: "
                    + string.Join(", ", All(store).Select(e => e.Id)) + ".");
                if (!chosen.Any(e => e.Id == entry.Id))
                    chosen.Add(entry);
            }
            return chosen;
        }

        /// <summary>A saved server as a catalog-style entry: an edit of <paramref name="catalog"/>, or a custom one.</summary>
        internal static McpCatalogEntry Entry(McpUserServer saved, McpCatalogEntry? catalog)
        {
            string? command = McpCatalog.StringOf(saved.ServerJson, "command");
            string runtime = McpCatalog.StringOf(saved.ServerJson, "builtin") != null
                ? "builtin"
                : command switch { null => "none", "npx" => "node", "uvx" => "uv", _ => "program" };
            bool remote = runtime == "none";
            bool usesWorkspace = saved.ServerJson.Contains(McpCatalog.WorkspacePlaceholder, StringComparison.Ordinal);
            if (catalog != null)
                return new McpCatalogEntry
                {
                    Id = catalog.Id,
                    Name = saved.Name ?? catalog.Name,
                    Description = saved.Description ?? catalog.Description,
                    Category = catalog.Category,
                    Maintainer = catalog.Maintainer,
                    License = catalog.License,
                    Homepage = catalog.Homepage,
                    Runtime = runtime,
                    Remote = remote,
                    UsesNetwork = catalog.UsesNetwork || remote,
                    UsesWorkspace = usesWorkspace,
                    Requires = catalog.Requires,
                    ArgsWhenRoot = catalog.ArgsWhenRoot,
                    ServerJson = saved.ServerJson,
                    Source = "catalog",
                    Customized = true,
                };
            return new McpCatalogEntry
            {
                Id = saved.Id,
                Name = saved.Name ?? saved.Id,
                Description = saved.Description ?? Summary(saved.ServerJson),
                Category = "custom",
                Runtime = runtime,
                Remote = remote,
                UsesNetwork = remote,
                UsesWorkspace = usesWorkspace,
                ServerJson = saved.ServerJson,
                Source = "custom",
            };
        }

        private static readonly System.Text.RegularExpressions.Regex PackageSpec = new(
            @"^(@[\w.-]+/[\w.-]+(@[\w.^~*-]+)?|[\w.-]+(@|==)[\w.^~*-]+)$", System.Text.RegularExpressions.RegexOptions.CultureInvariant);

        // What a list shows for a server the user gave no description: "npx some-server@1.2" or the remote
        // server's address. The list is shown to any browser, so neither a URL's query nor user part (where a
        // key can sit) nor any argument but the first plain one (a key can follow a flag) is repeated.
        private static string Summary(string serverJson)
        {
            try
            {
                using JsonDocument doc = JsonDocument.Parse(serverJson);
                JsonElement root = doc.RootElement;
                if (root.TryGetProperty("url", out JsonElement url) && url.ValueKind == JsonValueKind.String)
                    return Uri.TryCreate(url.GetString(), UriKind.Absolute, out Uri? uri)
                        ? $"{uri.Scheme}://{uri.Authority[(uri.Authority.IndexOf('@') + 1)..]}{uri.AbsolutePath}"
                        : "a remote server";
                if (root.TryGetProperty("builtin", out JsonElement builtin) && builtin.ValueKind == JsonValueKind.String)
                    return $"TensorSharp's own {builtin.GetString()} server";
                string command = root.TryGetProperty("command", out JsonElement c) && c.ValueKind == JsonValueKind.String
                    ? c.GetString()! : string.Empty;
                // Only an argument that names a package (some-server@1.2, @scope/server, some_server==1.2):
                // a plain word may be the value of a flag before it (--api-key VALUE).
                string? first = root.TryGetProperty("args", out JsonElement args) && args.ValueKind == JsonValueKind.Array
                    ? args.EnumerateArray().Where(a => a.ValueKind == JsonValueKind.String).Select(a => a.GetString()!)
                        .FirstOrDefault(a => PackageSpec.IsMatch(a))
                    : null;
                string text = first == null ? command : command + " " + first;
                return text.Length > 120 ? text[..117] + "..." : text;
            }
            catch (JsonException)
            {
                return string.Empty;
            }
        }

        // ------------------------------------------------------------------ the list a UI shows

        /// <summary>
        /// The list a UI shows: the catalog (as edited, without the removed ones), the user's own servers, then
        /// a <c>--mcp-config</c> file's, each with whether it is on, answered and can start here.
        /// </summary>
        public IReadOnlyList<McpListedServer> List()
        {
            var status = Host.Servers.ToDictionary(server => server.Name, StringComparer.Ordinal);
            var rows = new List<McpListedServer>();
            var listed = new HashSet<string>(StringComparer.Ordinal);
            foreach (McpCatalogEntry catalog in McpCatalog.Entries)
            {
                if (_fixed.ContainsKey(catalog.Id))
                    continue;
                // A removed catalog server that is still running stays listed, so it can be turned off.
                McpCatalogEntry? entry = Find(catalog.Id) ?? (status.ContainsKey(catalog.Id) ? catalog : null);
                if (entry == null)
                    continue;
                rows.Add(Row(entry, status));
                listed.Add(entry.Id);
            }
            foreach (McpUserServer saved in Store?.Servers ?? Array.Empty<McpUserServer>())
            {
                if (listed.Contains(saved.Id) || _fixed.ContainsKey(saved.Id) || McpCatalog.Find(saved.Id) != null)
                    continue;
                rows.Add(Row(Entry(saved, null), status));
                listed.Add(saved.Id);
            }
            foreach ((string name, McpServerConfig config) in _fixed.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            {
                status.TryGetValue(name, out McpServerStatus? running);
                rows.Add(ConfigRow(name, config.Transport, running));
                listed.Add(name);
            }
            // Anything else running (added to the host directly) is listed as it is.
            foreach (McpServerStatus other in status.Values.Where(s => !listed.Contains(s.Name)).OrderBy(s => s.Name, StringComparer.Ordinal))
                rows.Add(ConfigRow(other.Name, other.Transport, other));
            return rows;
        }

        /// <summary>The catalog servers the user removed from their list, which <see cref="RestoreAsync"/> puts back.</summary>
        public IReadOnlyList<McpCatalogEntry> Removed =>
            McpCatalog.Entries.Where(entry => Store?.RemovedCatalogServers.Contains(entry.Id) == true
                && Store.Find(entry.Id) == null && !_fixed.ContainsKey(entry.Id)).ToList();

        private McpListedServer Row(McpCatalogEntry entry, IReadOnlyDictionary<string, McpServerStatus> status)
        {
            status.TryGetValue(entry.Id, out McpServerStatus? running);
            return new McpListedServer(entry.Id, entry.Name, entry.Description, entry.Category, entry.Maintainer,
                entry.License, entry.Homepage, Catalog: entry.Source == "catalog", entry.Remote, entry.UsesNetwork,
                entry.UsesWorkspace, entry.Transport, Enabled: running != null,
                Connected: running?.Connected == true, running?.Tools ?? 0, running?.Error,
                McpCatalog.Unavailable(entry, _environment, CanStartProcesses, workspace: Workspace), entry.Requires,
                entry.Source, entry.Customized, Editable: Store != null && Store.LoadError == null, running?.Notice);
        }

        private static McpListedServer ConfigRow(string name, McpTransportKind transport, McpServerStatus? running) =>
            new(name, name, running?.ServerInfo ?? string.Empty, "custom", string.Empty, string.Empty, string.Empty,
                Catalog: false, Remote: transport == McpTransportKind.Http, UsesNetwork: false, UsesWorkspace: false,
                McpCatalog.TransportName(transport), Enabled: running != null,
                Connected: running?.Connected == true, running?.Tools ?? 0, running?.Error, Unavailable: null,
                Array.Empty<McpCatalogRequirement>(), Source: "config", Customized: false, Editable: false, running?.Notice);

        /// <summary>
        /// The server object a UI's editor starts from: the user's saved one, else the catalog's (with its
        /// <c>${workspace}</c>, <c>${state}</c> and <c>${env:NAME}</c> placeholders); null for a
        /// <c>--mcp-config</c> server or an unknown id.
        /// </summary>
        public string? EditableJson(string id)
        {
            if (_fixed.ContainsKey(id) || Find(id) is not { } entry)
                return null;
            using JsonDocument doc = JsonDocument.Parse(entry.ServerJson);
            return JsonSerializer.Serialize(doc.RootElement, new JsonSerializerOptions
            {
                WriteIndented = true,
                Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            });
        }

        // ------------------------------------------------------------------ actions

        /// <summary>
        /// Turn server <paramref name="id"/> on (connecting it) or off (closing it). Turning off works for any
        /// running server; turning on for any the registry knows, a <c>--mcp-config</c> one included.
        /// </summary>
        /// <exception cref="ArgumentException">An unknown id, or a server that cannot start here (the message says why).</exception>
        public async Task<McpServerStatus?> SwitchAsync(string id, bool on, CancellationToken cancellationToken = default)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(id);
            id = id.Trim();
            if (!on)
            {
                string name = Find(id)?.Id ?? id;
                await Host.RemoveAsync(name).ConfigureAwait(false);
                if (!_fixed.ContainsKey(name))
                    Switched?.Invoke(name, false);
                return null;
            }
            if (_fixed.TryGetValue(id, out McpServerConfig? fixedConfig))
                return await Host.AddAsync(fixedConfig, cancellationToken).ConfigureAwait(false);
            McpCatalogEntry entry = Find(id) ?? throw new ArgumentException(
                $"'{id}' is not an MCP server of this host. Known: {string.Join(", ", Definitions.Select(e => e.Id).Concat(_fixed.Keys))}.");
            if (McpCatalog.Unavailable(entry, _environment, CanStartProcesses, workspace: Workspace) is { } reason)
                throw new ArgumentException($"MCP server '{entry.Id}' cannot start: {reason}.");
            McpServerConfig config = McpCatalog.ToServerConfig(entry, Workspace, _environment, StateRoot, ownFolder: _ownFolders);
            McpServerStatus status = await Host.AddAsync(config, cancellationToken).ConfigureAwait(false);
            Switched?.Invoke(entry.Id, true);
            return status;
        }

        /// <summary>
        /// Check a server object as <c>--mcp-config</c> would, without starting it: a JSON object with a
        /// <c>command</c>, a <c>url</c> or a <c>builtin</c>, the right kinds of values, nothing <c>disabled</c>.
        /// Variables it names (<c>${env:TOKEN}</c>) need not be set yet: an unset one is reported when the
        /// server starts. Returns the keys this host does not read.
        /// </summary>
        /// <exception cref="ArgumentException">What is wrong, naming the key.</exception>
        public static IReadOnlyList<string> Check(string id, string serverJson)
        {
            if (!McpUserServers.IsValidId(id))
                throw new ArgumentException(
                    $"'{id}' is not a valid MCP server name: use letters, digits, '_', '.' or '-' (at most 48), starting with a letter or digit.");
            string body = Normalize(id, serverJson, out _, out _);
            string placeheld = body.Replace(McpCatalog.WorkspacePlaceholder, "/workspace", StringComparison.Ordinal)
                .Replace(McpCatalog.StatePlaceholder, "/state", StringComparison.Ordinal);
            McpConfig config = McpConfig.Parse("{\"mcpServers\":{" + JsonSerializer.Serialize(id) + ":" + placeheld + "}}",
                $"the server '{id}'", _ => "set");
            if (config.Servers.Count == 0)
                throw new ArgumentException($"The server '{id}' is \"disabled\": remove that key and use the switch to turn it off.");
            return config.IgnoredKeys;
        }

        // The object as it is saved: compact, without the name and description it may carry.
        private static string Normalize(string id, string serverJson, out string? name, out string? description)
        {
            JsonDocument doc;
            try
            {
                doc = JsonDocument.Parse(serverJson ?? string.Empty, new JsonDocumentOptions
                {
                    CommentHandling = JsonCommentHandling.Skip,
                    AllowTrailingCommas = true,
                });
            }
            catch (JsonException ex)
            {
                throw new ArgumentException($"The server '{id}' is not valid JSON: {ex.Message}");
            }
            using (doc)
            {
                if (doc.RootElement.ValueKind != JsonValueKind.Object)
                    throw new ArgumentException($"The server '{id}' must be a JSON object, such as {{\"command\": \"npx\", \"args\": [...]}} or {{\"url\": \"https://...\"}}.");
                McpUserServer parsed = McpUserServers.FromJson(id, doc.RootElement);
                name = parsed.Name;
                description = parsed.Description;
                return parsed.ServerJson;
            }
        }

        /// <summary>
        /// Save server <paramref name="id"/> (add one, or edit one: for a catalog id, the user's own copy) and,
        /// when it is new or running, start it so the answer says whether it works. A server that was saved but
        /// cannot start reports why in <see cref="McpSaveResult.Error"/>.
        /// </summary>
        /// <exception cref="ArgumentException">A bad id or object, a <c>--mcp-config</c> server, or a store that cannot be written.</exception>
        public async Task<McpSaveResult> SaveAsync(string id, string serverJson, string? name = null, string? description = null,
            CancellationToken cancellationToken = default)
        {
            if (Store == null)
                throw new ArgumentException("This host keeps no MCP servers of its own.");
            id = (id ?? string.Empty).Trim();
            McpCatalogEntry? catalog = McpCatalog.Find(id);
            if (catalog != null)
                id = catalog.Id;
            if (_fixed.ContainsKey(id))
                throw new ArgumentException($"The server '{id}' comes from the {McpConfig.Flag} file; edit it there.");
            IReadOnlyList<string> warnings = Check(id, serverJson);
            string body = Normalize(id, serverJson, out string? innerName, out string? innerDescription);
            bool existed = Find(id) != null || Store.Find(id) != null;
            name = Clean(name) ?? innerName;
            description = Clean(description) ?? innerDescription;
            // A catalog server saved as the catalog has it is not an edit: no copy is kept.
            if (catalog != null && name == null && description == null && SameJson(body, catalog.ServerJson))
                Store.Delete(id);
            else
                Store.Set(new McpUserServer(id, body, name, description));
            if (catalog != null && Store.RemovedCatalogServers.Contains(id))
                Store.SetRemoved(id, false);
            _logger?.LogInformation(LogEventIds.HostConfiguration, "mcp.server-saved name={Server} new={New}", id, !existed);

            if (!Host.Has(id) && existed)
                return new McpSaveResult(id, null, warnings, null);
            try
            {
                McpServerStatus? status = await SwitchAsync(id, true, cancellationToken).ConfigureAwait(false);
                return new McpSaveResult(id, status, warnings, status is { Connected: false } ? status.Error : null);
            }
            catch (ArgumentException ex)
            {
                return new McpSaveResult(id, null, warnings, ex.Message);
            }
        }

        private static string? Clean(string? text) => string.IsNullOrWhiteSpace(text) ? null : text.Trim();

        private static bool SameJson(string a, string b)
        {
            try
            {
                using JsonDocument x = JsonDocument.Parse(a);
                using JsonDocument y = JsonDocument.Parse(b, new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip });
                return JsonElement.DeepEquals(x.RootElement, y.RootElement);
            }
            catch (JsonException)
            {
                return false;
            }
        }

        /// <summary>
        /// Save every server of an <c>mcpServers</c> document (a Claude Desktop or Cursor configuration, say),
        /// as <see cref="SaveAsync"/> does one. A server that cannot be saved is reported and the others are kept.
        /// </summary>
        /// <exception cref="ArgumentException">The document is not JSON or has no <c>mcpServers</c> object.</exception>
        public async Task<IReadOnlyList<McpSaveResult>> ImportAsync(string json, CancellationToken cancellationToken = default)
        {
            var servers = new List<(string Id, string Json)>();
            try
            {
                using JsonDocument doc = JsonDocument.Parse(json ?? string.Empty, new JsonDocumentOptions
                {
                    CommentHandling = JsonCommentHandling.Skip,
                    AllowTrailingCommas = true,
                });
                if (doc.RootElement.ValueKind != JsonValueKind.Object
                    || !doc.RootElement.TryGetProperty("mcpServers", out JsonElement list) || list.ValueKind != JsonValueKind.Object)
                    throw new ArgumentException("Paste a document with an \"mcpServers\" object, as Claude Desktop, Cursor and MCP server READMEs show.");
                foreach (JsonProperty server in list.EnumerateObject())
                    servers.Add((server.Name, server.Value.GetRawText()));
            }
            catch (JsonException ex)
            {
                throw new ArgumentException("The document is not valid JSON: " + ex.Message);
            }
            if (servers.Count == 0)
                throw new ArgumentException("The \"mcpServers\" object lists no server.");
            var results = new List<McpSaveResult>();
            foreach ((string id, string body) in servers)
            {
                try
                {
                    results.Add(await SaveAsync(id, body, cancellationToken: cancellationToken).ConfigureAwait(false));
                }
                catch (ArgumentException ex)
                {
                    results.Add(new McpSaveResult(id, null, Array.Empty<string>(), ex.Message));
                }
            }
            return results;
        }

        /// <summary>
        /// Delete server <paramref name="id"/>: stop it, then forget a custom server, or take a catalog server off
        /// the list (dropping any edit) until <see cref="RestoreAsync"/>.
        /// </summary>
        /// <exception cref="ArgumentException">An unknown id, a <c>--mcp-config</c> server, or a store that cannot be written.</exception>
        public async Task DeleteAsync(string id)
        {
            if (Store == null)
                throw new ArgumentException("This host keeps no MCP servers of its own.");
            id = (id ?? string.Empty).Trim();
            McpCatalogEntry? catalog = McpCatalog.Find(id);
            if (catalog != null)
                id = catalog.Id;
            if (_fixed.ContainsKey(id))
                throw new ArgumentException($"The server '{id}' comes from the {McpConfig.Flag} file; remove it there.");
            if (catalog == null && Store.Find(id) == null)
                throw new ArgumentException($"There is no MCP server '{id}' to delete.");
            if (Host.Has(id))
                await SwitchAsync(id, false).ConfigureAwait(false);
            Store.Delete(id);
            if (catalog != null)
                Store.SetRemoved(id, true);
            _logger?.LogInformation(LogEventIds.HostConfiguration, "mcp.server-deleted name={Server} catalog={Catalog}", id, catalog != null);
        }

        /// <summary>
        /// Put catalog server <paramref name="id"/> back as the catalog has it: back on the list if it was
        /// removed, and without the user's edit. A running server restarts with the catalog's settings.
        /// </summary>
        /// <exception cref="ArgumentException">Not a catalog id, or a store that cannot be written.</exception>
        public async Task<McpServerStatus?> RestoreAsync(string id, CancellationToken cancellationToken = default)
        {
            if (Store == null)
                throw new ArgumentException("This host keeps no MCP servers of its own.");
            McpCatalogEntry catalog = McpCatalog.Find(id ?? string.Empty)
                ?? throw new ArgumentException($"'{id}' is not a catalog MCP server: only those can be restored.");
            bool running = Host.Has(catalog.Id);
            Store.Delete(catalog.Id);
            Store.SetRemoved(catalog.Id, false);
            _logger?.LogInformation(LogEventIds.HostConfiguration, "mcp.server-restored name={Server}", catalog.Id);
            return running ? await SwitchAsync(catalog.Id, true, cancellationToken).ConfigureAwait(false) : null;
        }

        /// <summary>
        /// Start the servers <paramref name="ids"/> names that are not on yet, all at once (the ones a host saved
        /// as on). One that is unknown or cannot start is logged and skipped.
        /// </summary>
        public async Task StartSavedAsync(IEnumerable<string> ids, CancellationToken cancellationToken = default)
        {
            var pending = ids.Where(id => !string.IsNullOrWhiteSpace(id) && !Host.Has(id)).Distinct(StringComparer.Ordinal).ToList();
            await Task.WhenAll(pending.Select(async id =>
            {
                try
                {
                    McpServerStatus? status = await SwitchAsync(id, true, cancellationToken).ConfigureAwait(false);
                    _logger?.LogInformation(LogEventIds.HostConfiguration, "mcp.server-restored-on name={Server} connected={Connected} tools={Tools}",
                        id, status?.Connected, status?.Tools);
                }
                catch (ArgumentException ex)
                {
                    _logger?.LogWarning(LogEventIds.McpServerUnavailable, "mcp.saved-server-skipped name={Server} reason={Reason}", id, ex.Message);
                }
            })).ConfigureAwait(false);
        }
    }
}
