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
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.Chat.Studio;
using TensorSharp.Runtime.Logging;
using TensorSharp.Server.Hosting;

namespace TensorSharp.Server.Endpoints;

/// <summary>
/// The Web UI's MCP list: every catalog server, on or off, and the servers of the host's configuration
/// file. Turning a server on starts a process (or reaches a remote service) with the host's own
/// permissions, so only a browser on this machine may do it: a loopback peer, a loopback Host, the
/// page's own origin and its marker header, as for Video Studio. Anyone else sees the list and the
/// <c>--mcp</c> line that turns a server on.
/// </summary>
public static class McpEndpoints
{
    /// <summary>The header a page sends with a change, so another site's form cannot make one.</summary>
    public const string MutationHeader = "X-TensorSharp-Mcp";

    public static IEndpointRouteBuilder MapMcpEndpoints(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapGet("/api/mcp", (HttpContext context, ServerHostingOptions options) =>
            Results.Json(new
            {
                canManage = MayManage(context),
                workspace = options.McpWorkspace,
                servers = McpCatalog.List(options.Mcp),
            }));

        endpoints.MapPost("/api/mcp/{id}", async (HttpContext context, ServerHostingOptions options, string id,
            ILoggerFactory loggers, CancellationToken cancellationToken) =>
        {
            if (!MayManage(context))
                return Results.Json(new
                {
                    error = $"Only a browser on this machine can turn MCP servers on or off. Start the host with {McpCatalog.Flag} {id} instead.",
                }, statusCode: StatusCodes.Status403Forbidden);
            if (!StudioHostBoundary.AllowsMutation(context.Request.Headers[MutationHeader].ToString(),
                    context.Request.Headers.Origin.ToString(), context.Request.Scheme, context.Request.Host.Value ?? string.Empty))
                return Results.Json(new { error = $"A change needs the {MutationHeader}: 1 header and this page's origin." },
                    statusCode: StatusCodes.Status403Forbidden);
            if (options.Mcp is not { } host)
                return Results.Json(new { error = "This host runs no tools (an embedding server)." }, statusCode: StatusCodes.Status409Conflict);

            bool on;
            try
            {
                using JsonDocument body = await JsonDocument.ParseAsync(context.Request.Body, cancellationToken: cancellationToken);
                if (!body.RootElement.TryGetProperty("enabled", out JsonElement enabled)
                    || enabled.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                    return Results.Json(new { error = "Send {\"enabled\": true} or {\"enabled\": false}." }, statusCode: StatusCodes.Status400BadRequest);
                on = enabled.GetBoolean();
            }
            catch (JsonException ex)
            {
                return Results.Json(new { error = "The body is not JSON: " + ex.Message }, statusCode: StatusCodes.Status400BadRequest);
            }

            ILogger logger = loggers.CreateLogger("TensorSharp.Mcp");
            try
            {
                await McpCatalog.SwitchAsync(host, id, on, options.McpWorkspace, cancellationToken: cancellationToken);
            }
            catch (ArgumentException ex)
            {
                return Results.Json(new { error = ex.Message }, statusCode: StatusCodes.Status400BadRequest);
            }
            logger.LogInformation(LogEventIds.HostConfiguration, "mcp.switched name={Server} on={On} by=web-ui", id, on);
            McpListedServer? row = McpCatalog.List(host).FirstOrDefault(server => server.Id == id);
            return Results.Json(new { server = row });
        }).DisableRequestTimeout();

        return endpoints;
    }

    private static bool MayManage(HttpContext context) =>
        StudioHostBoundary.AllowsServerConnection(context.Connection.RemoteIpAddress, context.Request.Host.Host);
}
