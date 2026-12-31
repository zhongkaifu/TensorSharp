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
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>How the host reaches one MCP server.</summary>
    public enum McpTransportKind
    {
        /// <summary>A local process speaking JSON-RPC over its stdin and stdout.</summary>
        Stdio,

        /// <summary>A remote server over MCP's Streamable HTTP transport.</summary>
        Http,

        /// <summary>One of the servers that are part of this program (<see cref="McpBuiltinServers"/>).</summary>
        Builtin,
    }

    /// <summary>One <c>mcpServers</c> entry of an MCP configuration file.</summary>
    public sealed class McpServerConfig
    {
        /// <summary>Seconds a server has to start and answer <c>initialize</c> and <c>tools/list</c> (Codex's default).</summary>
        public const int DefaultStartupTimeoutSeconds = 30;

        /// <summary>Seconds one tool call may run before the host cancels it.</summary>
        public const int DefaultToolTimeoutSeconds = 300;

        /// <summary>The key in <c>mcpServers</c>: the server's name, and the middle part of its tools' names.</summary>
        public string Name { get; init; } = string.Empty;

        public McpTransportKind Transport { get; init; }

        /// <summary>The program a stdio server runs.</summary>
        public string? Command { get; init; }

        public IReadOnlyList<string> Args { get; init; } = Array.Empty<string>();

        /// <summary>Variables set for a stdio server, after the ones it inherits.</summary>
        public IReadOnlyDictionary<string, string> Env { get; init; } = new Dictionary<string, string>();

        /// <summary>
        /// Names of the host's own variables a stdio server inherits beyond <see cref="McpStdioConnection.InheritedVariables"/>
        /// (Codex's <c>env_vars</c>). A server gets none of the host's other variables, its API keys among them.
        /// </summary>
        public IReadOnlyList<string> EnvVars { get; init; } = Array.Empty<string>();

        /// <summary>The working directory of a stdio server; the host's own when null.</summary>
        public string? Cwd { get; init; }

        /// <summary>The endpoint of an HTTP server.</summary>
        public Uri? Url { get; init; }

        /// <summary>The name in <see cref="McpBuiltinServers"/> of a server that is part of this program.</summary>
        public string? Builtin { get; init; }

        /// <summary>Headers sent with every request to an HTTP server (an <c>Authorization</c> token, for one).</summary>
        public IReadOnlyDictionary<string, string> Headers { get; init; } = new Dictionary<string, string>();

        /// <summary>When set, only these tools of the server are offered.</summary>
        public IReadOnlySet<string>? EnabledTools { get; init; }

        /// <summary>Tools of the server that are never offered (applied after <see cref="EnabledTools"/>).</summary>
        public IReadOnlySet<string> DisabledTools { get; init; } = new HashSet<string>(StringComparer.Ordinal);

        public TimeSpan StartupTimeout { get; init; } = TimeSpan.FromSeconds(DefaultStartupTimeoutSeconds);

        public TimeSpan ToolTimeout { get; init; } = TimeSpan.FromSeconds(DefaultToolTimeoutSeconds);

        /// <summary>Whether the operator's filters let <paramref name="tool"/> through.</summary>
        public bool Allows(string tool) =>
            (EnabledTools == null || EnabledTools.Contains(tool)) && !DisabledTools.Contains(tool);
    }

    /// <summary>
    /// The MCP servers the operator configured: <c>--mcp-config &lt;file&gt;</c>, a JSON file in the
    /// <c>mcpServers</c> shape Claude Desktop, Cursor and most MCP server READMEs use, plus Codex's
    /// per-server options:
    /// <code>
    /// {
    ///   "mcpServers": {
    ///     "playwright": { "command": "npx", "args": ["@playwright/mcp@latest", "--headless"] },
    ///     "docs": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer ${env:DOCS_TOKEN}" },
    ///               "enabledTools": ["search"], "toolTimeoutSec": 60 }
    ///   }
    /// }
    /// </code>
    /// A mistake in the file is a startup error naming the server and the key, never a server
    /// quietly missing from the model's tools.
    /// </summary>
    public sealed class McpConfig
    {
        /// <summary>The server flag naming the file.</summary>
        public const string Flag = "--mcp-config";

        /// <summary>The environment variable read when the flag is absent.</summary>
        public const string EnvVar = "TS_MCP_CONFIG";

        private static readonly Regex EnvReference = new(@"\$\{env:(?<name>[A-Za-z_][A-Za-z0-9_]*)\}", RegexOptions.CultureInvariant);

        private static readonly HashSet<string> KnownKeys = new(StringComparer.Ordinal)
        {
            "type", "command", "args", "env", "envVars", "cwd", "url", "headers", "builtin",
            "enabledTools", "disabledTools", "startupTimeoutSec", "toolTimeoutSec", "disabled",
        };

        public IReadOnlyList<McpServerConfig> Servers { get; init; } = Array.Empty<McpServerConfig>();

        /// <summary>The full path of the file it was read from; null when it comes from none.</summary>
        public string? FilePath { get; init; }

        /// <summary>Keys the file has that this host does not read, as <c>server.key</c>; reported as warnings.</summary>
        public IReadOnlyList<string> IgnoredKeys { get; init; } = Array.Empty<string>();

        /// <summary>Read and check <paramref name="path"/>.</summary>
        /// <exception cref="ArgumentException">The file is missing or malformed; the message says where.</exception>
        public static McpConfig Load(string path, Func<string, string?>? environment = null)
        {
            if (string.IsNullOrWhiteSpace(path))
                throw new ArgumentException($"{Flag} needs a file path.");
            string full = Path.GetFullPath(path);
            if (!File.Exists(full))
                throw new ArgumentException($"{Flag}: '{full}' does not exist.");
            string text;
            try
            {
                text = File.ReadAllText(full);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                throw new ArgumentException($"{Flag}: '{full}' could not be read: {ex.Message}");
            }
            McpConfig config = Parse(text, full, environment);
            return new McpConfig { FilePath = full, Servers = config.Servers, IgnoredKeys = config.IgnoredKeys };
        }

        /// <summary>Parse a configuration document; <paramref name="source"/> names it in errors.</summary>
        public static McpConfig Parse(string json, string source, Func<string, string?>? environment = null)
        {
            environment ??= Environment.GetEnvironmentVariable;
            JsonDocument doc;
            try
            {
                doc = JsonDocument.Parse(json, new JsonDocumentOptions
                {
                    CommentHandling = JsonCommentHandling.Skip,
                    AllowTrailingCommas = true,
                });
            }
            catch (JsonException ex)
            {
                throw new ArgumentException($"{Flag}: '{source}' is not valid JSON: {ex.Message}");
            }

            using (doc)
            {
                if (doc.RootElement.ValueKind != JsonValueKind.Object
                    || !doc.RootElement.TryGetProperty("mcpServers", out JsonElement servers)
                    || servers.ValueKind != JsonValueKind.Object)
                    throw new ArgumentException($"{Flag}: '{source}' has no \"mcpServers\" object.");

                var list = new List<McpServerConfig>();
                var ignored = new List<string>();
                foreach (JsonProperty server in servers.EnumerateObject())
                {
                    McpServerConfig? parsed = ParseServer(server, source, environment, ignored);
                    if (parsed != null)
                        list.Add(parsed);
                }
                return new McpConfig { Servers = list, IgnoredKeys = ignored };
            }
        }

        private static McpServerConfig? ParseServer(
            JsonProperty server, string source, Func<string, string?> environment, List<string> ignored)
        {
            string name = server.Name;
            string where = $"{Flag}: server '{name}' in '{source}'";
            if (string.IsNullOrWhiteSpace(name))
                throw new ArgumentException($"{Flag}: '{source}' has a server with an empty name.");
            if (server.Value.ValueKind != JsonValueKind.Object)
                throw new ArgumentException($"{where} is not an object.");
            JsonElement entry = server.Value;

            foreach (JsonProperty key in entry.EnumerateObject())
                if (!KnownKeys.Contains(key.Name))
                    ignored.Add(name + "." + key.Name);

            if (ReadBool(entry, "disabled", where) == true)
                return null;

            string? command = ReadString(entry, "command", where);
            string? url = ReadString(entry, "url", where);
            string? builtin = ReadString(entry, "builtin", where);
            string? type = ReadString(entry, "type", where);
            McpTransportKind transport;
            switch (type)
            {
                case null:
                    if (command != null && url != null)
                        throw new ArgumentException($"{where} has both \"command\" and \"url\"; give one.");
                    if (builtin != null)
                    {
                        transport = McpTransportKind.Builtin;
                        break;
                    }
                    if (command == null && url == null)
                        throw new ArgumentException($"{where} has neither \"command\" (a local server) nor \"url\" (a remote one).");
                    transport = command != null ? McpTransportKind.Stdio : McpTransportKind.Http;
                    break;
                case "stdio":
                    transport = McpTransportKind.Stdio;
                    break;
                case "http":
                    transport = McpTransportKind.Http;
                    break;
                case "builtin":
                    transport = McpTransportKind.Builtin;
                    break;
                default:
                    throw new ArgumentException(
                        $"{where}: \"type\" is '{type}'; this host speaks \"stdio\" and \"http\" (Streamable HTTP).");
            }

            if (builtin != null && transport != McpTransportKind.Builtin)
                throw new ArgumentException($"{where} has \"builtin\" and also the \"type\" '{type}'; a built-in server is part of this program.");

            Uri? endpoint = null;
            if (transport == McpTransportKind.Builtin)
            {
                if (command != null || url != null)
                    throw new ArgumentException($"{where} is a built-in server and also has a \"{(command != null ? "command" : "url")}\".");
                if (builtin == null || !McpBuiltinServers.Names.Contains(builtin))
                    throw new ArgumentException($"{where}: \"builtin\" must name a server this program has: "
                        + string.Join(", ", McpBuiltinServers.Names) + ".");
            }
            else if (transport == McpTransportKind.Stdio)
            {
                if (string.IsNullOrWhiteSpace(command))
                    throw new ArgumentException($"{where} is a stdio server with no \"command\".");
                if (url != null)
                    throw new ArgumentException($"{where} is a stdio server and also has a \"url\".");
            }
            else
            {
                if (string.IsNullOrWhiteSpace(url))
                    throw new ArgumentException($"{where} is an HTTP server with no \"url\".");
                if (command != null)
                    throw new ArgumentException($"{where} is an HTTP server and also has a \"command\".");
                if (!Uri.TryCreate(Expand(url, environment, where), UriKind.Absolute, out endpoint)
                    || (endpoint.Scheme != Uri.UriSchemeHttp && endpoint.Scheme != Uri.UriSchemeHttps))
                    throw new ArgumentException($"{where}: \"url\" '{url}' is not an http or https URL.");
            }

            IReadOnlyList<string>? enabled = ReadStringList(entry, "enabledTools", where);
            int startup = ReadSeconds(entry, "startupTimeoutSec", where) ?? McpServerConfig.DefaultStartupTimeoutSeconds;
            int tool = ReadSeconds(entry, "toolTimeoutSec", where) ?? McpServerConfig.DefaultToolTimeoutSeconds;
            return new McpServerConfig
            {
                Name = name,
                Transport = transport,
                Command = command == null ? null : Expand(command, environment, where),
                Args = (ReadStringList(entry, "args", where) ?? Array.Empty<string>())
                    .Select(arg => Expand(arg, environment, where)).ToArray(),
                Env = ReadStringMap(entry, "env", where, environment),
                EnvVars = ReadStringList(entry, "envVars", where) ?? Array.Empty<string>(),
                Cwd = ReadString(entry, "cwd", where) is { } cwd ? Path.GetFullPath(Expand(cwd, environment, where)) : null,
                Url = endpoint,
                Builtin = builtin,
                Headers = ReadStringMap(entry, "headers", where, environment),
                EnabledTools = enabled == null ? null : new HashSet<string>(enabled, StringComparer.Ordinal),
                DisabledTools = new HashSet<string>(ReadStringList(entry, "disabledTools", where) ?? Array.Empty<string>(), StringComparer.Ordinal),
                StartupTimeout = TimeSpan.FromSeconds(startup),
                ToolTimeout = TimeSpan.FromSeconds(tool),
            };
        }

        /// <summary>
        /// Replace each <c>${env:NAME}</c> with that variable, so a token need not be written into the
        /// file. An unset variable is an error: an empty bearer token fails later and less clearly.
        /// </summary>
        internal static string Expand(string value, Func<string, string?> environment, string where) =>
            EnvReference.Replace(value, match =>
            {
                string variable = match.Groups["name"].Value;
                return environment(variable)
                    ?? throw new ArgumentException($"{where} refers to ${{env:{variable}}}, which is not set.");
            });

        private static string? ReadString(JsonElement entry, string key, string where)
        {
            if (!entry.TryGetProperty(key, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
                return null;
            if (value.ValueKind != JsonValueKind.String)
                throw new ArgumentException($"{where}: \"{key}\" must be a string.");
            return value.GetString();
        }

        private static bool? ReadBool(JsonElement entry, string key, string where)
        {
            if (!entry.TryGetProperty(key, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
                return null;
            return value.ValueKind switch
            {
                JsonValueKind.True => true,
                JsonValueKind.False => false,
                _ => throw new ArgumentException($"{where}: \"{key}\" must be true or false."),
            };
        }

        private static int? ReadSeconds(JsonElement entry, string key, string where)
        {
            if (!entry.TryGetProperty(key, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
                return null;
            if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int seconds) || seconds <= 0 || seconds > 86400)
                throw new ArgumentException($"{where}: \"{key}\" must be a whole number of seconds from 1 to 86400.");
            return seconds;
        }

        private static IReadOnlyList<string>? ReadStringList(JsonElement entry, string key, string where)
        {
            if (!entry.TryGetProperty(key, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
                return null;
            if (value.ValueKind != JsonValueKind.Array)
                throw new ArgumentException($"{where}: \"{key}\" must be an array of strings.");
            var list = new List<string>();
            foreach (JsonElement item in value.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.String)
                    throw new ArgumentException($"{where}: \"{key}\" must be an array of strings.");
                list.Add(item.GetString()!);
            }
            return list;
        }

        private static IReadOnlyDictionary<string, string> ReadStringMap(
            JsonElement entry, string key, string where, Func<string, string?> environment)
        {
            var map = new Dictionary<string, string>(StringComparer.Ordinal);
            if (!entry.TryGetProperty(key, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
                return map;
            if (value.ValueKind != JsonValueKind.Object)
                throw new ArgumentException($"{where}: \"{key}\" must be an object of strings.");
            foreach (JsonProperty item in value.EnumerateObject())
            {
                string text = item.Value.ValueKind switch
                {
                    JsonValueKind.String => item.Value.GetString()!,
                    JsonValueKind.Number => item.Value.GetRawText(),
                    JsonValueKind.True => "true",
                    JsonValueKind.False => "false",
                    _ => throw new ArgumentException($"{where}: \"{key}.{item.Name}\" must be a string."),
                };
                map[item.Name] = Expand(text, environment, where);
            }
            return map;
        }

        /// <summary>The configuration to use: the flag's file, else the variable's, else none.</summary>
        public static McpConfig? Resolve(string? flagValue, string? environmentValue, Func<string, string?>? environment = null)
        {
            if (flagValue != null)
                return Load(flagValue, environment);
            return string.IsNullOrWhiteSpace(environmentValue) ? null : Load(environmentValue, environment);
        }

        internal static string Seconds(TimeSpan span) =>
            span.TotalSeconds.ToString("0.#", CultureInfo.InvariantCulture);
    }
}
