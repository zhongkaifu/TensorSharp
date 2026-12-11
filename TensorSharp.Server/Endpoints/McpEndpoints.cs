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
/// The Web UI's MCP list and its management: every catalog server, the user's own servers
/// (<c>~/.tensorsharp/mcp-servers.json</c>) and the <c>--mcp-config</c> file's, with a switch for each, and
/// adding, editing, deleting and restoring servers. A server runs a program (or reaches a remote service)
/// with the host's own permissions, so only a browser on this machine may change anything: a loopback peer,
/// a loopback Host, the page's own origin and its marker header, as for Video Studio. Anyone else sees the
/// list (without the servers' settings, which can hold tokens) and the <c>--mcp</c> line that turns one on.
///
/// <list type="table">
/// <item><term>GET /api/mcp</term><description>the list, the removed catalog servers, whether this browser may manage them</description></item>
/// <item><term>POST /api/mcp/{id}</term><description><c>{"enabled": true|false}</c>: turn a server on or off</description></item>
/// <item><term>GET /api/mcp/servers/{id}</term><description>a server's settings, for the editor</description></item>
/// <item><term>PUT /api/mcp/servers/{id}</term><description><c>{"server": {...}, "name", "description"}</c>: add or edit a server</description></item>
/// <item><term>DELETE /api/mcp/servers/{id}</term><description>delete a custom server, or take a catalog server off the list</description></item>
/// <item><term>POST /api/mcp/servers/{id}/restore</term><description>put a catalog server back as the catalog has it</description></item>
/// <item><term>POST /api/mcp/servers</term><description><c>{"mcpServers": {...}}</c>: add every server of a pasted configuration</description></item>
/// </list>
/// </summary>
public static class McpEndpoints
{
    /// <summary>The header a page sends with a change, so another site's form cannot make one.</summary>
    public const string MutationHeader = "X-TensorSharp-Mcp";

    public static IEndpointRouteBuilder MapMcpEndpoints(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapGet("/api/mcp", (HttpContext context, ServerHostingOptions options) =>
        {
            McpServerRegistry? registry = options.McpRegistry;
            bool manage = MayManage(context);
            return Results.Json(new
            {
                canManage = manage,
                workspace = options.McpWorkspace,
                servers = registry?.List() ?? McpCatalog.List(options.Mcp),
                removed = (registry?.Removed ?? Array.Empty<McpCatalogEntry>())
                    .Select(entry => new { id = entry.Id, name = entry.Name, description = entry.Description }),
                storePath = manage ? registry?.Store?.Path : null,
                storeError = registry?.Store?.LoadError,
            });
        });

        endpoints.MapPost("/api/mcp/{id}", async (HttpContext context, ServerHostingOptions options, string id,
            ILoggerFactory loggers, CancellationToken cancellationToken) =>
        {
            if (Refuse(context, id) is { } refused)
                return refused;
            if (options.McpRegistry is not { } registry)
                return NoTools();

            bool on;
            try
            {
                using JsonDocument body = await JsonDocument.ParseAsync(context.Request.Body, cancellationToken: cancellationToken);
                if (!body.RootElement.TryGetProperty("enabled", out JsonElement enabled)
                    || enabled.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                    return Error("Send {\"enabled\": true} or {\"enabled\": false}.", StatusCodes.Status400BadRequest);
                on = enabled.GetBoolean();
            }
            catch (JsonException ex)
            {
                return Error("The body is not JSON: " + ex.Message, StatusCodes.Status400BadRequest);
            }

            try
            {
                await registry.SwitchAsync(id, on, cancellationToken);
            }
            catch (ArgumentException ex)
            {
                return Error(ex.Message, StatusCodes.Status400BadRequest);
            }
            loggers.CreateLogger("TensorSharp.Mcp").LogInformation(LogEventIds.HostConfiguration,
                "mcp.switched name={Server} on={On} by=web-ui", id, on);
            return Results.Json(new { server = Row(registry, id) });
        }).DisableRequestTimeout();

        endpoints.MapGet("/api/mcp/servers/{id}", (HttpContext context, ServerHostingOptions options, string id) =>
        {
            // Settings can hold a token: the same guard as a change, so no other site's page can read them.
            if (Refuse(context, null) is { } refused)
                return refused;
            if (options.McpRegistry is not { } registry)
                return NoTools();
            if (registry.EditableJson(id) is not { } json || registry.Find(id) is not { } entry)
                return Error(registry.IsConfigFileServer(id)
                    ? $"The server '{id}' comes from the {McpConfig.Flag} file; edit it there."
                    : $"There is no MCP server '{id}'.", StatusCodes.Status404NotFound);
            using JsonDocument server = JsonDocument.Parse(json);
            return Results.Json(new
            {
                id = entry.Id,
                name = entry.Name,
                description = entry.Description,
                source = entry.Source,
                customized = entry.Customized,
                server = server.RootElement.Clone(),
            });
        });

        endpoints.MapPut("/api/mcp/servers/{id}", async (HttpContext context, ServerHostingOptions options, string id,
            CancellationToken cancellationToken) =>
        {
            if (Refuse(context, id) is { } refused)
                return refused;
            if (options.McpRegistry is not { } registry)
                return NoTools();
            string serverJson;
            string? name, description;
            try
            {
                using JsonDocument body = await JsonDocument.ParseAsync(context.Request.Body, cancellationToken: cancellationToken);
                if (body.RootElement.ValueKind != JsonValueKind.Object
                    || !body.RootElement.TryGetProperty("server", out JsonElement server) || server.ValueKind != JsonValueKind.Object)
                    return Error("Send {\"server\": {\"command\": ..., \"args\": [...]} or {\"url\": ...}, \"name\": ..., \"description\": ...}.",
                        StatusCodes.Status400BadRequest);
                serverJson = server.GetRawText();
                name = Str(body.RootElement, "name");
                description = Str(body.RootElement, "description");
            }
            catch (JsonException ex)
            {
                return Error("The body is not JSON: " + ex.Message, StatusCodes.Status400BadRequest);
            }
            McpSaveResult saved;
            try
            {
                saved = await registry.SaveAsync(id, serverJson, name, description, cancellationToken);
            }
            catch (ArgumentException ex)
            {
                return Error(ex.Message, StatusCodes.Status400BadRequest);
            }
            return Results.Json(Saved(registry, saved));
        }).DisableRequestTimeout();

        endpoints.MapDelete("/api/mcp/servers/{id}", async (HttpContext context, ServerHostingOptions options, string id) =>
        {
            if (Refuse(context, id) is { } refused)
                return refused;
            if (options.McpRegistry is not { } registry)
                return NoTools();
            try
            {
                await registry.DeleteAsync(id);
            }
            catch (ArgumentException ex)
            {
                return Error(ex.Message, StatusCodes.Status400BadRequest);
            }
            return Results.Json(new { deleted = id });
        });

        endpoints.MapPost("/api/mcp/servers/{id}/restore", async (HttpContext context, ServerHostingOptions options, string id,
            CancellationToken cancellationToken) =>
        {
            if (Refuse(context, id) is { } refused)
                return refused;
            if (options.McpRegistry is not { } registry)
                return NoTools();
            try
            {
                await registry.RestoreAsync(id, cancellationToken);
            }
            catch (ArgumentException ex)
            {
                return Error(ex.Message, StatusCodes.Status400BadRequest);
            }
            return Results.Json(new { server = Row(registry, id) });
        }).DisableRequestTimeout();

        endpoints.MapPost("/api/mcp/servers", async (HttpContext context, ServerHostingOptions options,
            CancellationToken cancellationToken) =>
        {
            if (Refuse(context, null) is { } refused)
                return refused;
            if (options.McpRegistry is not { } registry)
                return NoTools();
            string text;
            using (var reader = new System.IO.StreamReader(context.Request.Body))
                text = await reader.ReadToEndAsync(cancellationToken);
            IReadOnlyList<McpSaveResult> results;
            try
            {
                results = await registry.ImportAsync(text, cancellationToken);
            }
            catch (ArgumentException ex)
            {
                return Error(ex.Message, StatusCodes.Status400BadRequest);
            }
            return Results.Json(new { results = results.Select(result => Saved(registry, result)) });
        }).DisableRequestTimeout();

        return endpoints;
    }

    // A change needs a browser on this machine and this page's own origin and header.
    private static IResult? Refuse(HttpContext context, string? id)
    {
        if (!MayManage(context))
            return Error("Only a browser on this machine can change MCP servers."
                + (id != null ? $" Start the host with {McpCatalog.Flag} {id} instead." : string.Empty), StatusCodes.Status403Forbidden);
        if (!StudioHostBoundary.AllowsMutation(context.Request.Headers[MutationHeader].ToString(),
                context.Request.Headers.Origin.ToString(), context.Request.Scheme, context.Request.Host.Value ?? string.Empty))
            return Error($"A change needs the {MutationHeader}: 1 header and this page's origin.", StatusCodes.Status403Forbidden);
        return null;
    }

    private static object Saved(McpServerRegistry registry, McpSaveResult saved) => new
    {
        id = saved.Id,
        server = Row(registry, saved.Id),
        warnings = saved.Warnings,
        error = saved.Error,
    };

    private static McpListedServer? Row(McpServerRegistry registry, string id) =>
        registry.List().FirstOrDefault(server => string.Equals(server.Id, id, StringComparison.OrdinalIgnoreCase));

    private static IResult NoTools() => Error("This host runs no tools (an embedding server).", StatusCodes.Status409Conflict);

    private static IResult Error(string message, int status) => Results.Json(new { error = message }, statusCode: status);

    private static string? Str(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    private static bool MayManage(HttpContext context) =>
        StudioHostBoundary.AllowsServerConnection(context.Connection.RemoteIpAddress, context.Request.Host.Host);
}
