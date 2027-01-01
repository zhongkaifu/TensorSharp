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
using System.Net.Http;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>A tool one MCP server lists: its own name, description and input schema.</summary>
    public sealed record McpToolInfo(string Name, string Description, string InputSchemaJson, bool ReadOnly);

    /// <summary>
    /// A client of one MCP server: the <c>initialize</c> handshake, <c>tools/list</c> (every page) and
    /// <c>tools/call</c>, over any transport. A server whose connection ended (a stdio process that
    /// exited, an HTTP session the server forgot) is connected again on the next call.
    /// </summary>
    public sealed class McpClient : IAsyncDisposable
    {
        /// <summary>The protocol revision this client asks for; the server may answer with an older one it speaks.</summary>
        public const string RequestedProtocolVersion = "2025-06-18";

        private readonly ILogger? _logger;
        private readonly HttpMessageHandler? _httpHandler;
        private readonly IMcpBuiltinServer? _builtin;
        private readonly SemaphoreSlim _connectGate = new(1, 1);
        /// <summary>Cancelled when this client is closed, so that closing does not wait for a server that is still starting.</summary>
        private readonly CancellationTokenSource _closing = new();
        private McpConnection? _connection;
        private bool _disposed;

        public McpClient(McpServerConfig config, ILogger? logger = null, HttpMessageHandler? httpHandler = null)
        {
            Config = config ?? throw new ArgumentNullException(nameof(config));
            _logger = logger;
            _httpHandler = httpHandler;
        }

        /// <summary>A client of <paramref name="server"/> itself rather than of the one <see cref="McpBuiltinServers"/> would create.</summary>
        internal McpClient(McpServerConfig config, IMcpBuiltinServer server, ILogger? logger = null) : this(config, logger) =>
            _builtin = server;

        public McpServerConfig Config { get; }

        /// <summary>The server's name and version from <c>initialize</c>, for the log.</summary>
        public string? ServerInfo { get; private set; }

        /// <summary>The protocol revision agreed in <c>initialize</c>.</summary>
        public string? ProtocolVersion { get; private set; }

        /// <summary>The built-in server this client is connected to; null for any other.</summary>
        internal IMcpBuiltinServer? BuiltinServer => (_connection as McpBuiltinConnection)?.Server;

        /// <summary>Raised when the server says its tool list changed.</summary>
        public event Action? ToolsChanged;

        /// <summary>Connect and finish the handshake, within the server's startup timeout.</summary>
        public async Task ConnectAsync(CancellationToken cancellationToken)
        {
            await _connectGate.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                await EnsureConnectedLockedAsync(cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                _connectGate.Release();
            }
        }

        private async Task<McpConnection> EnsureConnectedAsync(CancellationToken cancellationToken)
        {
            McpConnection? current = _connection;
            if (current is { IsAlive: true } && current is not McpHttpConnection { SessionExpired: true })
                return current;
            await _connectGate.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                return await EnsureConnectedLockedAsync(cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                _connectGate.Release();
            }
        }

        private async Task<McpConnection> EnsureConnectedLockedAsync(CancellationToken cancellationToken)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_connection is { IsAlive: true } live && live is not McpHttpConnection { SessionExpired: true })
                return live;
            if (_connection != null)
            {
                await _connection.DisposeAsync().ConfigureAwait(false);
                _connection = null;
            }

            McpConnection connection = Config.Transport switch
            {
                McpTransportKind.Stdio => McpStdioConnection.Start(Config, _logger),
                McpTransportKind.Builtin => new McpBuiltinConnection(Config.Name,
                    _builtin ?? McpBuiltinServers.Create(Config.Builtin!, _logger), _logger),
                _ => new McpHttpConnection(Config, _logger, _httpHandler),
            };
            try
            {
                using var startup = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
                startup.CancelAfter(Config.StartupTimeout);
                try
                {
                    await HandshakeAsync(connection, startup.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
                {
                    if (_closing.IsCancellationRequested)
                        throw new McpException("it was closed while it was starting.");
                    string tail = connection is McpStdioConnection stdio ? stdio.StderrTail() : string.Empty;
                    throw new McpException($"it did not finish starting within {McpConfig.Seconds(Config.StartupTimeout)} s"
                        + (tail.Length > 0 ? ". Its last stderr lines:\n" + tail : "."));
                }
            }
            catch
            {
                await connection.DisposeAsync().ConfigureAwait(false);
                throw;
            }
            connection.Notified += OnNotified;
            _connection = connection;
            return connection;
        }

        private async Task HandshakeAsync(McpConnection connection, CancellationToken cancellationToken)
        {
            var parameters = new JsonObject
            {
                ["protocolVersion"] = RequestedProtocolVersion,
                ["capabilities"] = new JsonObject(),
                ["clientInfo"] = new JsonObject
                {
                    ["name"] = "TensorSharp",
                    ["version"] = typeof(McpClient).Assembly.GetName().Version?.ToString() ?? "0",
                },
            };
            JsonElement result = await connection.RequestAsync("initialize", parameters, cancellationToken).ConfigureAwait(false);
            if (result.ValueKind != JsonValueKind.Object)
                throw new McpException("its initialize answer has no result.");
            ProtocolVersion = result.TryGetProperty("protocolVersion", out JsonElement version) && version.ValueKind == JsonValueKind.String
                ? version.GetString()
                : RequestedProtocolVersion;
            connection.ProtocolVersion = ProtocolVersion;
            if (result.TryGetProperty("serverInfo", out JsonElement info) && info.ValueKind == JsonValueKind.Object)
            {
                string name = info.TryGetProperty("name", out JsonElement n) && n.ValueKind == JsonValueKind.String ? n.GetString() ?? "" : "";
                string ver = info.TryGetProperty("version", out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" : "";
                ServerInfo = (name + " " + ver).Trim();
            }
            await connection.NotifyAsync("notifications/initialized", null, cancellationToken).ConfigureAwait(false);
        }

        private void OnNotified(string method, JsonElement parameters)
        {
            if (method == "notifications/tools/list_changed")
                ToolsChanged?.Invoke();
            else if (method == "notifications/message")
                _logger?.LogDebug("mcp.log server={Server} {Message}", Config.Name, parameters.ValueKind == JsonValueKind.Undefined ? "" : parameters.GetRawText());
        }

        /// <summary>Every tool the server lists, following <c>nextCursor</c>.</summary>
        public async Task<IReadOnlyList<McpToolInfo>> ListToolsAsync(CancellationToken cancellationToken)
        {
            McpConnection connection = await EnsureConnectedAsync(cancellationToken).ConfigureAwait(false);
            var tools = new List<McpToolInfo>();
            string? cursor = null;
            for (int page = 0; page < 100; page++)
            {
                JsonObject? parameters = cursor == null ? null : new JsonObject { ["cursor"] = cursor };
                JsonElement result = await connection.RequestAsync("tools/list", parameters, cancellationToken).ConfigureAwait(false);
                if (result.ValueKind == JsonValueKind.Object
                    && result.TryGetProperty("tools", out JsonElement list) && list.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement tool in list.EnumerateArray())
                    {
                        if (!tool.TryGetProperty("name", out JsonElement name) || name.ValueKind != JsonValueKind.String
                            || string.IsNullOrWhiteSpace(name.GetString()))
                            continue;
                        // The description, else the human-readable title (an empty description says nothing).
                        string description = tool.TryGetProperty("description", out JsonElement d) && d.ValueKind == JsonValueKind.String
                            && !string.IsNullOrWhiteSpace(d.GetString())
                            ? d.GetString()!
                            : tool.TryGetProperty("title", out JsonElement t) && t.ValueKind == JsonValueKind.String ? t.GetString() ?? string.Empty : string.Empty;
                        string schema = tool.TryGetProperty("inputSchema", out JsonElement s) && s.ValueKind == JsonValueKind.Object
                            ? s.GetRawText()
                            : "{\"type\":\"object\",\"properties\":{}}";
                        bool readOnly = tool.TryGetProperty("annotations", out JsonElement a) && a.ValueKind == JsonValueKind.Object
                            && a.TryGetProperty("readOnlyHint", out JsonElement r) && r.ValueKind == JsonValueKind.True;
                        tools.Add(new McpToolInfo(name.GetString()!, description, schema, readOnly));
                    }
                }
                cursor = result.ValueKind == JsonValueKind.Object
                    && result.TryGetProperty("nextCursor", out JsonElement next) && next.ValueKind == JsonValueKind.String
                    ? next.GetString()
                    : null;
                if (string.IsNullOrEmpty(cursor))
                    break;
            }
            return tools;
        }

        /// <summary>
        /// Call <paramref name="tool"/> with <paramref name="argumentsJson"/> (a JSON object) and return
        /// the <c>CallToolResult</c>. When the tool timeout passes first, the server is told to cancel
        /// the request and the call fails with <see cref="TimeoutException"/>.
        /// </summary>
        /// <param name="conversation">Which conversation calls. Only a server that is part of this program is told.</param>
        public async Task<JsonElement> CallToolAsync(string tool, string argumentsJson, CancellationToken cancellationToken, string conversation = "")
        {
            try
            {
                return await CallToolOnceAsync(tool, argumentsJson, conversation, cancellationToken).ConfigureAwait(false);
            }
            catch (McpException) when (_connection is McpHttpConnection { SessionExpired: true })
            {
                // The server forgot the session (a restart, an idle expiry): the spec's answer is a
                // new session, so connect again and send the call once more.
                return await CallToolOnceAsync(tool, argumentsJson, conversation, cancellationToken).ConfigureAwait(false);
            }
        }

        private async Task<JsonElement> CallToolOnceAsync(string tool, string argumentsJson, string conversation, CancellationToken cancellationToken)
        {
            JsonNode? arguments = JsonNode.Parse(string.IsNullOrWhiteSpace(argumentsJson) ? "{}" : argumentsJson);
            var parameters = new JsonObject { ["name"] = tool, ["arguments"] = arguments };
            McpConnection connection = await EnsureConnectedAsync(cancellationToken).ConfigureAwait(false);
            if (connection is McpBuiltinConnection)
                parameters["_meta"] = new JsonObject { [McpBuiltinConnection.Conversation] = conversation };
            using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            limit.CancelAfter(Config.ToolTimeout);
            long requestId = 0;
            try
            {
                return await connection.RequestAsync("tools/call", parameters, limit.Token, id => requestId = id).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                await CancelAsync(connection, requestId, "timed out").ConfigureAwait(false);
                throw new TimeoutException($"the call did not finish within {McpConfig.Seconds(Config.ToolTimeout)} s and was cancelled.");
            }
            catch (OperationCanceledException)
            {
                await CancelAsync(connection, requestId, "the request was cancelled").ConfigureAwait(false);
                throw;
            }
        }

        private async Task CancelAsync(McpConnection connection, long requestId, string reason)
        {
            try
            {
                using var quick = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                await connection.NotifyAsync("notifications/cancelled",
                    new JsonObject { ["requestId"] = requestId, ["reason"] = reason }, quick.Token).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is McpException or OperationCanceledException)
            {
                // The server will finish or drop it on its own.
            }
        }

        public async ValueTask DisposeAsync()
        {
            await _closing.CancelAsync().ConfigureAwait(false);
            await _connectGate.WaitAsync().ConfigureAwait(false);
            try
            {
                if (_disposed)
                    return;
                _disposed = true;
                if (_connection != null)
                    await _connection.DisposeAsync().ConfigureAwait(false);
                _connection = null;
            }
            finally
            {
                _connectGate.Release();
            }
        }
    }
}
