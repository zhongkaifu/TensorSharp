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
using System.Text.RegularExpressions;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>A server the user saved: one they added, or a catalog server they edited (same id).</summary>
    /// <param name="Id">The name it is chosen by and its tools are named after (<c>mcp__{id}__tool</c>).</param>
    /// <param name="ServerJson">Its server object, in the <c>mcpServers</c> format (<c>command</c>/<c>args</c> or <c>url</c>).</param>
    /// <param name="Name">What a list shows; the id when null.</param>
    /// <param name="Description">What it does, for a person.</param>
    public sealed record McpUserServer(string Id, string ServerJson, string? Name = null, string? Description = null);

    /// <summary>
    /// The user's own MCP servers, kept in a JSON file: servers they added, catalog servers they edited,
    /// catalog servers they removed from their list, and (for the server host) which servers are on.
    ///
    /// <para>
    /// The file is the <c>mcpServers</c> document of <c>--mcp-config</c>, so a server's documented snippet,
    /// or a whole Claude Desktop or Cursor configuration, can be pasted into it; each server object may also
    /// carry <c>name</c> and <c>description</c>:
    /// </para>
    /// <code>
    /// {
    ///   "mcpServers": { "docs": { "url": "https://mcp.example.com/mcp", "name": "Team docs" } },
    ///   "removedCatalogServers": [ "grep-app" ],
    ///   "on": [ "fetch", "docs" ]
    /// }
    /// </code>
    /// <para>
    /// Every change is written at once (to a temporary file, then moved over the old one). A file that cannot
    /// be read is reported (<see cref="LoadError"/>) and never overwritten: the store then refuses changes
    /// until the file is fixed, rather than replacing what the user wrote.
    /// </para>
    /// </summary>
    public sealed class McpUserServers
    {
        /// <summary>The file's name: <c>~/.tensorsharp/mcp-servers.json</c> for the server and the CLI.</summary>
        public const string FileName = "mcp-servers.json";

        /// <summary>The keys a saved server object carries beside the <c>mcpServers</c> ones.</summary>
        internal static readonly string[] MetadataKeys = { "name", "description" };

        private static readonly Regex IdPattern = new("^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$", RegexOptions.CultureInvariant);

        private readonly object _gate = new();
        private List<McpUserServer> _servers = new();
        private SortedSet<string> _removed = new(StringComparer.Ordinal);
        private List<string> _on = new();

        private McpUserServers(string? path) => Path = path;

        /// <summary>The server's and the CLI's file: <c>~/.tensorsharp/mcp-servers.json</c>.</summary>
        public static string DefaultPath =>
            System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".tensorsharp", FileName);

        /// <summary>Where the store is kept; null for one that lives in memory only.</summary>
        public string? Path { get; }

        /// <summary>Why the file could not be read; null when it was read (or did not exist yet).</summary>
        public string? LoadError { get; private set; }

        /// <summary>The saved servers, in the order they were added.</summary>
        public IReadOnlyList<McpUserServer> Servers
        {
            get { lock (_gate) return _servers.ToList(); }
        }

        /// <summary>The catalog servers the user took off their list.</summary>
        public IReadOnlyCollection<string> RemovedCatalogServers
        {
            get { lock (_gate) return _removed.ToList(); }
        }

        /// <summary>The servers that were on when the host last changed them (the server host restores these).</summary>
        public IReadOnlyList<string> On
        {
            get { lock (_gate) return _on.ToList(); }
        }

        /// <summary>A store kept in memory only (tests, a host that saves nothing).</summary>
        public static McpUserServers InMemory() => new(null);

        /// <summary>
        /// Read the store at <paramref name="path"/>. A missing file is an empty store; an unreadable one is
        /// an empty store with <see cref="LoadError"/> set, which refuses changes so the file is kept.
        /// </summary>
        public static McpUserServers Load(string path)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(path);
            var store = new McpUserServers(System.IO.Path.GetFullPath(path));
            if (!File.Exists(store.Path))
                return store;
            try
            {
                store.Read(File.ReadAllText(store.Path!));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or ArgumentException
                or InvalidOperationException or KeyNotFoundException)
            {
                store._servers = new List<McpUserServer>();
                store._removed = new SortedSet<string>(StringComparer.Ordinal);
                store._on = new List<string>();
                store.LoadError = $"'{store.Path}' could not be read ({ex.Message}); fix or delete it to change your MCP servers";
            }
            return store;
        }

        private void Read(string text)
        {
            using JsonDocument doc = JsonDocument.Parse(text, new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true,
            });
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                throw new JsonException("it is not a JSON object");
            if (root.TryGetProperty("mcpServers", out JsonElement servers))
            {
                if (servers.ValueKind != JsonValueKind.Object)
                    throw new JsonException("\"mcpServers\" is not an object");
                foreach (JsonProperty server in servers.EnumerateObject())
                    _servers.Add(FromJson(server.Name, server.Value));
            }
            if (root.TryGetProperty("removedCatalogServers", out JsonElement removed) && removed.ValueKind == JsonValueKind.Array)
                foreach (JsonElement id in removed.EnumerateArray())
                    if (id.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(id.GetString()))
                        _removed.Add(id.GetString()!);
            if (root.TryGetProperty("on", out JsonElement on) && on.ValueKind == JsonValueKind.Array)
                foreach (JsonElement id in on.EnumerateArray())
                    if (id.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(id.GetString()) && !_on.Contains(id.GetString()!))
                        _on.Add(id.GetString()!);
        }

        /// <summary>A saved server from its object in the file: <c>name</c> and <c>description</c> taken out.</summary>
        internal static McpUserServer FromJson(string id, JsonElement server)
        {
            if (server.ValueKind != JsonValueKind.Object)
                throw new JsonException($"server '{id}' is not an object");
            string? name = null, description = null;
            using var stream = new MemoryStream();
            using (var writer = new Utf8JsonWriter(stream))
            {
                writer.WriteStartObject();
                foreach (JsonProperty property in server.EnumerateObject())
                {
                    if (property.Name == "name" && property.Value.ValueKind == JsonValueKind.String)
                        name = property.Value.GetString();
                    else if (property.Name == "description" && property.Value.ValueKind == JsonValueKind.String)
                        description = property.Value.GetString();
                    else
                        property.WriteTo(writer);
                }
                writer.WriteEndObject();
            }
            return new McpUserServer(id, Encoding.UTF8.GetString(stream.ToArray()),
                string.IsNullOrWhiteSpace(name) ? null : name.Trim(),
                string.IsNullOrWhiteSpace(description) ? null : description.Trim());
        }

        /// <summary>The saved server <paramref name="id"/>, or null.</summary>
        public McpUserServer? Find(string id)
        {
            lock (_gate)
                return _servers.FirstOrDefault(server => string.Equals(server.Id, id, StringComparison.Ordinal));
        }

        /// <summary>Whether <paramref name="id"/> is a valid server name: a letter or digit, then letters, digits, <c>_ . -</c>; at most 48.</summary>
        public static bool IsValidId(string? id) => id != null && IdPattern.IsMatch(id);

        /// <summary>Save (add or replace) a server. The caller checks its object first (<see cref="McpServerRegistry"/>).</summary>
        /// <exception cref="ArgumentException">The id is not valid, or the store cannot be written.</exception>
        public void Set(McpUserServer server)
        {
            ArgumentNullException.ThrowIfNull(server);
            if (!IsValidId(server.Id))
                throw new ArgumentException(
                    $"'{server.Id}' is not a valid MCP server name: use letters, digits, '_', '.' or '-' (at most 48), starting with a letter or digit.");
            Change(() =>
            {
                int at = _servers.FindIndex(saved => string.Equals(saved.Id, server.Id, StringComparison.Ordinal));
                if (at >= 0)
                    _servers[at] = server;
                else
                    _servers.Add(server);
            });
        }

        /// <summary>Forget a saved server. Returns whether there was one.</summary>
        public bool Delete(string id)
        {
            bool found = false;
            Change(() =>
            {
                found = _servers.RemoveAll(server => string.Equals(server.Id, id, StringComparison.Ordinal)) > 0;
                _on.Remove(id);
            });
            return found;
        }

        /// <summary>Take a catalog server off the user's list, or put it back.</summary>
        public void SetRemoved(string id, bool removed) =>
            Change(() =>
            {
                if (removed)
                {
                    _removed.Add(id);
                    _on.Remove(id);
                }
                else
                    _removed.Remove(id);
            });

        /// <summary>Record that a server is on or off.</summary>
        public void SetOn(string id, bool on) =>
            Change(() =>
            {
                if (!on)
                    _on.Remove(id);
                else if (!_on.Contains(id))
                    _on.Add(id);
            });

        private void Change(Action change)
        {
            lock (_gate)
            {
                if (LoadError != null)
                    throw new ArgumentException(LoadError);
                var servers = _servers.ToList();
                var removed = new SortedSet<string>(_removed, StringComparer.Ordinal);
                var on = _on.ToList();
                change();
                try
                {
                    Write();
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    _servers = servers;
                    _removed = removed;
                    _on = on;
                    throw new ArgumentException($"'{Path}' could not be written: {ex.Message}");
                }
            }
        }

        /// <summary>The store as its file holds it.</summary>
        public string ToJson()
        {
            lock (_gate)
            {
                using var stream = new MemoryStream();
                using (var writer = new Utf8JsonWriter(stream, new JsonWriterOptions
                {
                    Indented = true,
                    Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
                }))
                {
                    writer.WriteStartObject();
                    writer.WritePropertyName("mcpServers");
                    writer.WriteStartObject();
                    foreach (McpUserServer server in _servers)
                    {
                        writer.WritePropertyName(server.Id);
                        writer.WriteStartObject();
                        if (server.Name != null)
                            writer.WriteString("name", server.Name);
                        if (server.Description != null)
                            writer.WriteString("description", server.Description);
                        using JsonDocument body = JsonDocument.Parse(server.ServerJson);
                        foreach (JsonProperty property in body.RootElement.EnumerateObject())
                            if (!MetadataKeys.Contains(property.Name))
                                property.WriteTo(writer);
                        writer.WriteEndObject();
                    }
                    writer.WriteEndObject();
                    writer.WritePropertyName("removedCatalogServers");
                    writer.WriteStartArray();
                    foreach (string id in _removed)
                        writer.WriteStringValue(id);
                    writer.WriteEndArray();
                    writer.WritePropertyName("on");
                    writer.WriteStartArray();
                    foreach (string id in _on)
                        writer.WriteStringValue(id);
                    writer.WriteEndArray();
                    writer.WriteEndObject();
                }
                return Encoding.UTF8.GetString(stream.ToArray()) + "\n";
            }
        }

        private void Write()
        {
            if (Path == null)
                return;
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(Path)!);
            string temp = Path + "." + Guid.NewGuid().ToString("N")[..8] + ".tmp";
            File.WriteAllText(temp, ToJson());
            // Tokens may sit in a header: the file is the user's alone where the platform says so.
            if (!OperatingSystem.IsWindows())
            {
                try
                {
                    File.SetUnixFileMode(temp, UnixFileMode.UserRead | UnixFileMode.UserWrite);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or PlatformNotSupportedException)
                {
                }
            }
            File.Move(temp, Path, overwrite: true);
        }
    }
}
