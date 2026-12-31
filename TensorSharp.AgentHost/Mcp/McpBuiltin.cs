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
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Computer;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>
    /// An MCP server that is part of this program instead of a program of its own. Its tools and their
    /// results have the JSON shapes of <c>tools/list</c> and <c>tools/call</c>.
    /// </summary>
    internal interface IMcpBuiltinServer : IDisposable
    {
        /// <summary>The name and version <c>initialize</c> reports.</summary>
        string Name { get; }

        string Version { get; }

        /// <summary>
        /// What the person at this machine has to allow before the server can do its work; null when there is
        /// nothing. Asked for each time, because the person may do it meanwhile.
        /// </summary>
        McpAccessNotice? Notice { get; }

        /// <summary>The <c>tools</c> of <c>tools/list</c>.</summary>
        JsonArray ListTools();

        /// <summary>Run a tool and return its <c>CallToolResult</c>. What the tool could not do is an <c>isError</c> result.</summary>
        /// <param name="conversation">Which conversation the call comes from, for what a server keeps for each of them.</param>
        Task<JsonObject> CallToolAsync(string tool, JsonElement arguments, string conversation, CancellationToken cancellationToken);

        /// <summary>Have the system ask the person for what <see cref="Notice"/> names. Only for a person's own click.</summary>
        void RequestAccess();
    }

    /// <summary>What the person at this machine still has to allow in the system's settings for a server to do its work.</summary>
    /// <param name="Text">All of it in English, as the model and the log get it.</param>
    /// <param name="Page">The page of the settings, by a name of ours, for an interface in other languages.</param>
    /// <param name="Program">The program the settings name.</param>
    public sealed record McpAccessNotice(string Text, string Page, string Program);

    /// <summary>The servers that are part of this program, by the name a configuration gives as <c>"builtin"</c>.</summary>
    public static class McpBuiltinServers
    {
        private static readonly Dictionary<string, (Func<ILogger?, IMcpBuiltinServer> Create, Func<string?> Unavailable)> Known =
            new(StringComparer.Ordinal)
            {
                [ComputerServer.ServerName] = (logger => new ComputerServer(logger), ComputerServer.Unavailable),
            };

        public static IReadOnlyCollection<string> Names => Known.Keys;

        /// <summary>Why this machine cannot run the server <paramref name="name"/>; null when it can.</summary>
        public static string? Unavailable(string name) => Known.TryGetValue(name, out var server) ? server.Unavailable() : null;

        internal static IMcpBuiltinServer Create(string name, ILogger? logger) => Known[name].Create(logger);
    }

    /// <summary>MCP's messages answered by an <see cref="IMcpBuiltinServer"/> in this process.</summary>
    internal sealed class McpBuiltinConnection : McpConnection
    {
        /// <summary>The key of a call's <c>_meta</c> that names its conversation.</summary>
        public const string Conversation = "conversation";

        private const int MethodNotFound = -32601;

        public McpBuiltinConnection(string serverName, IMcpBuiltinServer server, ILogger? logger)
            : base(serverName, logger) => Server = server;

        public IMcpBuiltinServer Server { get; }

        public override bool IsAlive => true;

        protected override async Task<JsonElement> SendRequestAsync(long id, string json, CancellationToken cancellationToken)
        {
            using JsonDocument request = JsonDocument.Parse(json);
            string method = request.RootElement.GetProperty("method").GetString()!;
            JsonElement parameters = request.RootElement.TryGetProperty("params", out JsonElement p) ? p : default;
            JsonObject result = method switch
            {
                "initialize" => new JsonObject
                {
                    ["protocolVersion"] = McpClient.RequestedProtocolVersion,
                    ["capabilities"] = new JsonObject { ["tools"] = new JsonObject() },
                    ["serverInfo"] = new JsonObject { ["name"] = Server.Name, ["version"] = Server.Version },
                },
                "ping" => new JsonObject(),
                "tools/list" => new JsonObject { ["tools"] = Server.ListTools() },
                "tools/call" => await Server.CallToolAsync(parameters.GetProperty("name").GetString()!,
                    parameters.GetProperty("arguments"), parameters.GetProperty("_meta").GetProperty(Conversation).GetString()!, cancellationToken).ConfigureAwait(false),
                _ => throw new McpException("Method not found: " + method, MethodNotFound),
            };
            return JsonSerializer.SerializeToElement(result);
        }

        // A cancelled call has its own token already; nothing else is notified.
        protected override Task SendNotificationAsync(string json, CancellationToken cancellationToken) => Task.CompletedTask;

        // It may wait a moment for a call to end.
        public override ValueTask DisposeAsync() => new(Task.Run(Server.Dispose));
    }
}
