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
using System.Security.Cryptography;
using System.Text;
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
/// with the host's own permissions, so only the user's browser on this machine may change anything: a loopback
/// peer, a loopback Host, the page's own origin, and in the header the code of this start. The code is what
/// tells the user from the agent, whose browser and shell run on this machine too. The host prints it in its
/// terminal and it is nowhere else: no file, log, variable or answer holds it. Anyone else sees the list
/// (without the servers' settings, which can hold tokens) and how to change it.
///
/// <list type="table">
/// <item><term>GET /api/mcp</term><description>the list, the removed catalog servers, whether this browser may manage them (<c>canManage</c>) or only lacks the code (<c>needsCode</c>)</description></item>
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
    /// <summary>The header with the code of this start (<see cref="NewChangeCode"/>), which a change needs.</summary>
    public const string MutationHeader = "X-TensorSharp-Mcp";

    /// <summary>A code for one start of a host. Whoever has it can run any program with the host's rights.</summary>
    public static string NewChangeCode() => Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(24));

    /// <summary>
    /// What the host prints in its terminal, and must not log: how the user gets to change MCP servers. Null where it
    /// listens on no address of this machine alone, as then no change is taken anyway.
    /// </summary>
    /// <remarks>The code is in the link's fragment, which a browser keeps to itself: no request, so no log, has it.</remarks>
    public static string? DescribeAccess(IEnumerable<string> addresses, string changeCode, bool webUi)
    {
        foreach (string address in addresses)
        {
            BindingAddress bound = BindingAddress.Parse(address);
            string host = bound.Host is "0.0.0.0" or "[::]" or "*" or "+" ? "127.0.0.1" : bound.Host;
            if (!StudioHostBoundary.AllowsServerConnection(System.Net.IPAddress.Loopback, host))
                continue;
            return webUi
                ? "To change MCP servers in the Web UI, open this link in your own browser (it holds until the server stops; do not share it):\n"
                    + $"  {bound.Scheme}://{host}:{bound.Port}/#mcp={changeCode}"
                : $"To change MCP servers, send this header (it holds until the server stops; do not share it):\n  {MutationHeader}: {changeCode}";
        }
        return null;
    }

    /// <param name="changeCode">What a change must bring in <see cref="MutationHeader"/>: a <see cref="NewChangeCode"/>,
    /// which the host gives to its user and to nobody else.</param>
    public static IEndpointRouteBuilder MapMcpEndpoints(this IEndpointRouteBuilder endpoints, string changeCode)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(changeCode);
        endpoints.MapGet("/api/mcp", (HttpContext context, ServerHostingOptions options) =>
        {
            McpServerRegistry? registry = options.McpRegistry;
            bool local = IsLocal(context);
            bool manage = local && HasCode(context, changeCode);
            return Results.Json(new
            {
                canManage = manage,
                needsCode = local && !manage,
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
            if (Refuse(context, changeCode, id) is { } refused)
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
            // Settings can hold a token: the same guard as a change.
            if (Refuse(context, changeCode, null) is { } refused)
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
            if (Refuse(context, changeCode, id) is { } refused)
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
            if (Refuse(context, changeCode, id) is { } refused)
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
            if (Refuse(context, changeCode, id) is { } refused)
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
            if (Refuse(context, changeCode, null) is { } refused)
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

    // A change needs a browser on this machine, this page's own origin and the code.
    private static IResult? Refuse(HttpContext context, string changeCode, string? id)
    {
        if (!IsLocal(context))
            return Error("Only a browser on this machine can change MCP servers."
                + (id != null ? $" Start the host with {McpCatalog.Flag} {id} instead." : string.Empty), StatusCodes.Status403Forbidden);
        if (!StudioHostBoundary.AllowsOrigin(context.Request.Headers.Origin.ToString(), context.Request.Host.Value ?? string.Empty, context.Request.Scheme))
            return Error("A change is taken only from this host's own page.", StatusCodes.Status403Forbidden);
        if (!HasCode(context, changeCode))
            return Error("To change MCP servers, open the link that the server printed in its terminal when it started "
                + $"(it carries the code for the {MutationHeader} header).", StatusCodes.Status403Forbidden);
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

    private static bool IsLocal(HttpContext context) =>
        StudioHostBoundary.AllowsServerConnection(context.Connection.RemoteIpAddress, context.Request.Host.Host);

    private static bool HasCode(HttpContext context, string changeCode) =>
        CryptographicOperations.FixedTimeEquals(
            Encoding.UTF8.GetBytes(context.Request.Headers[MutationHeader].ToString()), Encoding.UTF8.GetBytes(changeCode));
}
