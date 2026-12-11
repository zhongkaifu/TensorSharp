// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.


using System.Text.Json;
using TensorAgent.Core.Localization;
using TensorSharp.AgentHost.Mcp;

namespace TensorAgent.Core.Hosting;

public static partial class WebUiRoutes
{
    /// <summary>
    /// The page's MCP sheet: every catalog server and every server the user added, what is on, a switch for
    /// each, and adding, editing, deleting and restoring servers. Turning one on starts it before the answer
    /// comes back, so the sheet shows whether it answered and how many tools it gave; the choice is saved
    /// (<see cref="Settings.AppSettings.McpServers"/>) and restored at the next launch, and the user's own
    /// servers are kept in <c>mcp-servers.json</c> in the data folder.
    /// </summary>
    public static void MapMcp(this LoopbackServer server, AgentAppHost host)
    {
        ArgumentNullException.ThrowIfNull(server);
        ArgumentNullException.ThrowIfNull(host);

        server.MapGet("/api/agent/mcp", (_, _) => Ok(DescribeMcp(host)));

        // Registered before /api/agent/mcp/{id}: the first route that matches answers.
        server.MapPost("/api/agent/mcp/servers", async (request, ct) =>
        {
            string text = await request.ReadTextAsync(ct);
            try
            {
                IReadOnlyList<McpSaveResult> results = await host.ImportMcpAsync(text, ct);
                return LoopbackResponse.Json(new { results = results.Select(r => new { id = r.Id, warnings = r.Warnings, error = r.Error }), mcp = DescribeMcp(host) });
            }
            catch (ArgumentException ex)
            {
                return LoopbackResponse.Json(new { error = ex.Message }, 400);
            }
        });

        server.MapGet("/api/agent/mcp/servers/{id}", (request, _) =>
        {
            string id = request.RouteValues["id"];
            if (host.McpRegistry.EditableJson(id) is not { } json || host.McpRegistry.Find(id) is not { } entry)
                return Task.FromResult<LoopbackResponse?>(LoopbackResponse.Json(new { error = Loc.T("host.mcp.notFound", ("id", id)) }, 404));
            using JsonDocument doc = JsonDocument.Parse(json);
            return Task.FromResult<LoopbackResponse?>(LoopbackResponse.Json(new
            {
                id = entry.Id,
                name = entry.Name,
                description = entry.Description,
                source = entry.Source,
                customized = entry.Customized,
                server = doc.RootElement.Clone(),
            }));
        });

        server.Map("PUT", "/api/agent/mcp/servers/{id}", async (request, ct) =>
        {
            string id = request.RouteValues["id"];
            JsonElement body = await request.ReadJsonAsync(ct);
            if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("server", out JsonElement serverObject)
                || serverObject.ValueKind != JsonValueKind.Object)
                return LoopbackResponse.Json(new { error = Loc.T("host.mcp.badServer") }, 400);
            try
            {
                McpSaveResult saved = await host.SaveMcpAsync(id, serverObject.GetRawText(),
                    McpText(body, "name"), McpText(body, "description"), ct);
                return LoopbackResponse.Json(new { id = saved.Id, warnings = saved.Warnings, error = saved.Error, mcp = DescribeMcp(host) });
            }
            catch (ArgumentException ex)
            {
                return LoopbackResponse.Json(new { error = ex.Message }, 400);
            }
        });

        server.MapDelete("/api/agent/mcp/servers/{id}", async (request, _) =>
        {
            try
            {
                await host.DeleteMcpAsync(request.RouteValues["id"]);
                return LoopbackResponse.Json(DescribeMcp(host));
            }
            catch (ArgumentException ex)
            {
                return LoopbackResponse.Json(new { error = ex.Message }, 400);
            }
        });

        server.MapPost("/api/agent/mcp/servers/{id}/restore", async (request, ct) =>
        {
            try
            {
                await host.RestoreMcpAsync(request.RouteValues["id"], ct);
                return LoopbackResponse.Json(DescribeMcp(host));
            }
            catch (ArgumentException ex)
            {
                return LoopbackResponse.Json(new { error = ex.Message }, 400);
            }
        });

        server.MapPost("/api/agent/mcp/{id}", async (request, ct) =>
        {
            string id = request.RouteValues["id"];
            if (host.McpRegistry.Find(id) is null && !host.Mcp.Has(id))
                return LoopbackResponse.Json(new { error = Loc.T("host.mcp.notFound", ("id", id)) }, 404);
            JsonElement body = await request.ReadJsonAsync(ct);
            if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("enabled", out JsonElement enabled)
                || enabled.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                return LoopbackResponse.Json(new { error = Loc.T("host.mcp.badBody") }, 400);
            try
            {
                await host.SwitchMcpAsync(id, enabled.GetBoolean(), ct);
            }
            catch (ArgumentException ex)
            {
                return LoopbackResponse.Json(new { error = ex.Message }, 400);
            }
            return LoopbackResponse.Json(DescribeMcp(host));
        });
    }

    private static readonly JsonSerializerOptions McpRowJson = new(JsonSerializerDefaults.Web);

    /// <summary>
    /// The rows as the page reads them, <c>id</c>, <c>name</c>, <c>enabled</c>, ...: the loopback server writes
    /// its payloads with .NET's general (PascalCase) names, so the list records reached the page as <c>Id</c>,
    /// <c>Name</c>, and every row showed no name and switched the server <c>undefined</c>, which does not exist.
    /// </summary>
    internal static JsonElement McpRows(IEnumerable<McpListedServer> rows) =>
        JsonSerializer.SerializeToElement(rows, McpRowJson);

    private static string? McpText(JsonElement body, string name) =>
        body.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    /// <summary>
    /// The MCP sheet's state: the catalog and the user's servers, each with whether it is on and answered,
    /// and the catalog servers the user removed.
    /// </summary>
    internal static object DescribeMcp(AgentAppHost host) => new
    {
        canStartLocal = host.CanStartMcpServers,
        workspace = host.McpWorkspace,
        servers = McpRows(host.McpRegistry.List()),
        removed = host.McpRegistry.Removed.Select(entry => new { id = entry.Id, name = entry.Name, description = entry.Description }),
        storePath = host.McpServers.Path,
        storeError = host.McpServers.LoadError,
    };
}
